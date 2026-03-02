#!/usr/bin/env python3
# mypy: ignore-errors
"""Convert a DSPy log containing one-line JSON-ish blobs into Markdown.

Requirements:
- Output is Markdown.
- All original (non-JSON) log content is preserved verbatim (placed in a fenced code block).
- One-line JSON / Python-literal blobs are replaced by a human-readable Markdown rendering.
  (In this log: the huge `Full LM History:` line.)

Parsing strategy for a JSON-ish one-liner:
1) json.loads
2) ast.literal_eval
3) restricted eval with stub constructors for wrapper types (e.g. ModelResponse(...)).

Usage:
  python3 dspy_log_to_md.py <input.log.txt> -o <output.md>
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert DSPy log to Markdown with prettified JSON blobs")
    p.add_argument("input", help="Path to input log")
    p.add_argument("-o", "--output", default=None, help="Output markdown path")
    p.add_argument(
        "--min-line-len",
        type=int,
        default=200,
        help="Only attempt to parse JSON-ish lines longer than this (default: 200)",
    )
    return p.parse_args()


_JSONISH_START = ("{", "[")
_JSONISH_END = ("}", "]")


def _looks_like_jsonish_oneliner(line: str, min_len: int) -> bool:
    s = line.strip()
    if len(s) < min_len:
        return False
    if not s.startswith(_JSONISH_START) or not s.endswith(_JSONISH_END):
        return False
    return True


def _stub_ctor(name: str):
    def _f(*args, **kwargs):
        d: Dict[str, Any] = {"__type__": name}
        if args:
            d["__args__"] = list(args)
        d.update(kwargs)
        return d

    return _f


def _eval_with_stubs(expr: str) -> Any:
    caps = set(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\(", expr))
    g: Dict[str, Any] = {"__builtins__": {}}
    for n in caps:
        g[n] = _stub_ctor(n)
    return eval(expr, g, {})


def _parse_jsonish(expr: str) -> Any:
    try:
        return json.loads(expr)
    except Exception:
        pass

    try:
        return ast.literal_eval(expr)
    except Exception:
        pass

    return _eval_with_stubs(expr)


def _md_escape_inline(s: str) -> str:
    # Minimal inline escaping to avoid accidental formatting in headings/bullets.
    return s.replace("\\", "\\\\").replace("`", "\\`")


def _as_md_section(title: str, body: str) -> str:
    title = title.strip()
    body = body.strip("\n")
    return f"\n\n### {title}\n\n{body}\n"


def _render_rule_or_role_content(obj: Any) -> Optional[str]:
    # Render structures like {"rule"|"role": "...", "content": "..."} (or lists of them)
    items: List[Dict[str, Any]] = []

    def has_fields(x: Any) -> bool:
        return isinstance(x, dict) and ("rule" in x or "role" in x) and "content" in x

    if has_fields(obj):
        items = [obj]  # type: ignore[list-item]
    elif isinstance(obj, list) and obj and all(has_fields(x) for x in obj):
        items = obj  # type: ignore[assignment]

    if not items:
        return None

    out: List[str] = ["## Rendered JSON block\n"]
    for i, it in enumerate(items, 1):
        label = str(it.get("rule") or it.get("role") or "(no role)")
        content = str(it.get("content") or "")
        out.append(f"### Item #{i}: {_md_escape_inline(label)}\n\n")
        # Content should be treated as markdown, so output as-is.
        out.append(content.rstrip("\n") + "\n\n")
    return "".join(out).rstrip("\n")


def _render_lm_history(obj: Any) -> Optional[str]:
    # Expected shape: list[ {timestamp, model, messages:[{role,content},...], outputs:{...}, ...}, ...]
    if not isinstance(obj, list) or not obj:
        return None
    if not all(isinstance(e, dict) for e in obj):
        return None
    if not all("messages" in e for e in obj):
        return None

    out: List[str] = ["## Rendered JSON block: Full LM History\n"]

    for i, e in enumerate(obj, 1):
        ts = e.get("timestamp")
        model = e.get("model")
        out.append(f"### LM call #{i}\n\n")
        meta: List[str] = []
        if ts:
            meta.append(f"- Timestamp: `{_md_escape_inline(str(ts))}`")
        if model:
            meta.append(f"- Model: `{_md_escape_inline(str(model))}`")
        if meta:
            out.append("\n".join(meta) + "\n\n")

        msgs = e.get("messages")
        if isinstance(msgs, list) and msgs:
            out.append("#### Messages\n\n")
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "(no role)")
                content = str(m.get("content") or "")
                out.append(f"##### {role.upper()}\n\n")
                # Content should render as markdown; keep as-is.
                out.append(content.rstrip("\n") + "\n\n")

        outputs = e.get("outputs")
        if outputs is not None:
            out.append("#### Outputs (pretty JSON)\n\n")
            out.append("```json\n" + json.dumps(outputs, ensure_ascii=False, indent=2, default=str) + "\n```\n\n")

    return "".join(out).rstrip("\n")


def _render_jsonish_as_markdown(obj: Any) -> str:
    # Prefer special renderers; fall back to pretty JSON.
    special = _render_rule_or_role_content(obj) or _render_lm_history(obj)
    if special:
        return special
    return "## Rendered JSON block\n\n```json\n" + json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n```" + "\n"

def main() -> int:
    a = _parse_args()
    in_path = Path(a.input)
    out_path = Path(a.output) if a.output else in_path.with_suffix(in_path.suffix + ".md")

    raw_lines = in_path.read_text(encoding="utf-8", errors="replace").splitlines(True)

    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"# Log: {in_path.name}\n\n")
        f.write("## Raw log (verbatim) with rendered JSON blocks\n\n")

        in_code = False

        def open_code():
            nonlocal in_code
            if not in_code:
                f.write("```text\n")
                in_code = True

        def close_code():
            nonlocal in_code
            if in_code:
                f.write("```\n")
                in_code = False

        open_code()
        for line in raw_lines:
            if _looks_like_jsonish_oneliner(line, min_len=a.min_line_len):
                s = line.strip()
                try:
                    obj = _parse_jsonish(s)
                    close_code()
                    f.write(_render_jsonish_as_markdown(obj) + "\n")
                    open_code()
                except Exception:
                    # If parsing fails, keep original line untouched.
                    f.write(line)
            else:
                f.write(line)

        close_code()

    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
