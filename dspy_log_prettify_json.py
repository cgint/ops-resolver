#!/usr/bin/env python3
# mypy: ignore-errors
"""Prettify one-line JSON-ish blocks inside a DSPy log.

- Keeps all original log content/lines as-is.
- Only transforms lines that are *entire-line* JSON / Python-literal blobs (single line).
  Example in this log: the huge `Full LM History:` line.

It attempts to parse:
- strict JSON via json.loads
- Python literals via ast.literal_eval
- a restricted eval with stub constructors for wrapper types (e.g. ModelResponse(...)).

Usage:
  python3 dspy_log_prettify_json.py <input.log.txt> -o <output.pretty.log.txt>
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prettify JSON-ish one-liners inside a DSPy log")
    p.add_argument("input", help="Path to input log file")
    p.add_argument(
        "-o",
        "--output",
        help="Output file path (default: <input>.pretty.log.txt)",
        default=None,
    )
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
    # heuristic: avoid matching shell snippets etc.
    return True


def _stub_ctor(name: str):
    def _f(*args, **kwargs):
        d: Dict[str, Any] = {"__type__": name}
        if args:
            d["__args__"] = list(args)
        if kwargs:
            d.update(kwargs)
        return d

    return _f


def _eval_with_stubs(expr: str) -> Any:
    # Detect capitalized callables like ModelResponse(...), Message(...)
    caps = set(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\(", expr))
    g: Dict[str, Any] = {"__builtins__": {}}
    for n in caps:
        g[n] = _stub_ctor(n)
    return eval(expr, g, {})


def _parse_jsonish(expr: str) -> Any:
    # 1) Strict JSON
    try:
        return json.loads(expr)
    except Exception:
        pass

    # 2) Python literal
    try:
        return ast.literal_eval(expr)
    except Exception:
        pass

    # 3) Restricted eval with stubs
    return _eval_with_stubs(expr)


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _indent_block(text: str, prefix: str = "  ") -> str:
    lines = text.splitlines() or [""]
    return "\n".join(prefix + line for line in lines)


def _render_lm_history(obj: Any) -> str | None:
    # Specialized rendering for the LM history shape:
    # list[ {timestamp, model, messages:[{role,content},...], outputs:{...}, ...}, ...]
    if not isinstance(obj, list) or not obj:
        return None
    if not all(isinstance(e, dict) for e in obj):
        return None
    if not all("messages" in e for e in obj):
        return None

    out: List[str] = []
    out.append("[LM History rendered]\n")
    for i, e in enumerate(obj, 1):
        ts = e.get("timestamp")
        model = e.get("model")
        out.append(f"--- LM call #{i} ---\n")
        if ts:
            out.append(f"timestamp: {ts}\n")
        if model:
            out.append(f"model: {model}\n")

        msgs = e.get("messages")
        if isinstance(msgs, list) and msgs:
            out.append("messages:\n")
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = (m.get("role") or "(no role)").upper()
                content = m.get("content") or ""
                out.append(f"- {role}:\n")
                out.append(_indent_block(content, prefix="    ") + "\n")

        outputs = e.get("outputs")
        if outputs is not None:
            out.append("outputs:\n")
            out.append(_indent_block(_json_dumps(outputs), prefix="  ") + "\n")

        # Keep full raw entry (minus huge strings) accessible as pretty JSON.
        out.append("raw_entry:\n")
        out.append(_indent_block(_json_dumps(e), prefix="  ") + "\n")

    return "".join(out).rstrip("\n")


def _render_jsonish(obj: Any) -> str:
    # Prefer LM history rendering when it matches; else pretty JSON.
    lm = _render_lm_history(obj)
    if lm is not None:
        return lm
    return _json_dumps(obj)


def main() -> int:
    a = _parse_args()
    in_path = Path(a.input)
    out_path = Path(a.output) if a.output else in_path.with_suffix(in_path.suffix + ".pretty.log.txt")

    lines = in_path.read_text(encoding="utf-8", errors="replace").splitlines(True)

    with out_path.open("w", encoding="utf-8") as f:
        for line in lines:
            if _looks_like_jsonish_oneliner(line, min_len=a.min_line_len):
                s = line.strip()
                try:
                    obj = _parse_jsonish(s)
                    rendered = _render_jsonish(obj)
                    f.write(rendered + "\n")
                except Exception:
                    # If parsing fails, keep original line untouched.
                    f.write(line)
            else:
                f.write(line)

    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
