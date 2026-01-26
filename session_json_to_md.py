#!/usr/bin/env python3
"""Convert a Copilot/Gemini session JSON into human-friendly Markdown.

Focus: the interaction between user messages, gemini messages, and tool calls/results.

Usage:
  python3 session_json_to_md.py @session.json > session.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert session JSON to Markdown")
    p.add_argument("input", help="Path to session JSON (optionally prefixed with '@')")
    p.add_argument(
        "--include-thoughts",
        action="store_true",
        help="Include gemini 'thoughts' field (if present)",
    )
    p.add_argument(
        "--max-output-chars",
        type=int,
        default=4000,
        help="Max characters of tool output to include (default: 4000)",
    )
    p.add_argument(
        "--max-output-lines",
        type=int,
        default=200,
        help="Max lines of tool output to include (default: 200)",
    )
    return p.parse_args()


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _iso(ts: Optional[str]) -> str:
    return ts or "(no timestamp)"


def _md_escape(text: str) -> str:
    # Keep it simple: escape a few common Markdown special chars.
    return text.replace("\\", "\\\\").replace("`", "\\`")


def _code_block(text: str, lang: str = "") -> str:
    text = text.rstrip("\n")
    return f"```{lang}\n{text}\n```\n"


def _truncate_text(text: str, max_chars: int, max_lines: int) -> Tuple[str, bool, Dict[str, int]]:
    original_chars = len(text)
    original_lines = text.count("\n") + (1 if text else 0)

    lines = text.splitlines()
    truncated_lines = lines[: max_lines] if max_lines >= 0 else lines
    out = "\n".join(truncated_lines)

    truncated = False
    if len(lines) > max_lines >= 0:
        truncated = True

    if len(out) > max_chars >= 0:
        out = out[:max_chars]
        truncated = True

    stats = {"chars": original_chars, "lines": original_lines}
    return out, truncated, stats


def _pick_tool_result_text(tool_call: Dict[str, Any]) -> str:
    # Common shape observed:
    # toolCalls[].result[0].functionResponse.response.output
    result = tool_call.get("result")
    if not isinstance(result, list) or not result:
        return ""

    fr = result[0].get("functionResponse") if isinstance(result[0], dict) else None
    if not isinstance(fr, dict):
        return ""

    resp = fr.get("response")
    if isinstance(resp, dict):
        for k in ("output", "stdout", "stderr", "content", "text", "result"):
            v = resp.get(k)
            if isinstance(v, str) and v.strip() != "":
                return v
        # Fallback: JSON dump the response if it's small-ish.
        return json.dumps(resp, ensure_ascii=False, indent=2)

    if isinstance(resp, str):
        return resp

    return ""


def _render_message_header(ts: str, who: str) -> str:
    return f"### {_iso(ts)} — {who}\n\n"


def _render_tool_call(tc: Dict[str, Any], max_chars: int, max_lines: int) -> str:
    name = tc.get("name") or "(unknown_tool)"
    display = tc.get("displayName")
    status = tc.get("status")
    desc = tc.get("description")
    args = tc.get("args")

    out = [f"#### Tool call: `{_md_escape(str(name))}`\n\n"]
    if display and display != name:
        out.append(f"- Display name: {_md_escape(str(display))}\n")
    if desc:
        out.append(f"- Description: {_md_escape(str(desc))}\n")
    if status:
        out.append(f"- Status: `{_md_escape(str(status))}`\n")

    if isinstance(args, dict) and args:
        # Special-case 'command' to keep it prominent.
        if "command" in args and isinstance(args.get("command"), str):
            out.append("- Command:\n\n")
            out.append(_code_block(args["command"], lang="bash"))
        other_args = {k: v for k, v in args.items() if k != "command"}
        if other_args:
            out.append("- Args:\n\n")
            out.append(_code_block(json.dumps(other_args, ensure_ascii=False, indent=2), lang="json"))

    result_text = _pick_tool_result_text(tc)
    if result_text.strip() != "":
        truncated, was_truncated, stats = _truncate_text(result_text, max_chars=max_chars, max_lines=max_lines)
        out.append("- Result (excerpt):\n\n")
        out.append(_code_block(truncated, lang=""))
        if was_truncated:
            out.append(
                f"_Truncated (original: {stats['lines']} lines, {stats['chars']} chars; "
                f"showing up to {max_lines} lines / {max_chars} chars)._\n\n"
            )

    return "".join(out)


def _render_message(m: Dict[str, Any], include_thoughts: bool, max_chars: int, max_lines: int) -> str:
    t = m.get("type")
    ts = m.get("timestamp")
    content = m.get("content") or ""

    if t == "user":
        out = [_render_message_header(ts, "User")]
        out.append(_code_block(content, lang=""))
        return "".join(out)

    if t == "gemini":
        out = [_render_message_header(ts, "Gemini")]
        if content.strip():
            out.append(_code_block(content, lang=""))
        else:
            out.append("_(no message content)_\n\n")

        if include_thoughts and (m.get("thoughts") or "").strip():
            out.append("**Thoughts**\n\n")
            out.append(_code_block(str(m.get("thoughts")), lang=""))

        tcs = m.get("toolCalls")
        if isinstance(tcs, list) and tcs:
            out.append("**Tool use**\n\n")
            for tc in tcs:
                if isinstance(tc, dict):
                    out.append(_render_tool_call(tc, max_chars=max_chars, max_lines=max_lines))
        return "".join(out)

    # info / other
    out = [_render_message_header(ts, str(t or "Message"))]
    if content.strip():
        out.append(_code_block(content, lang=""))
    else:
        # show minimal structured info
        extra = {k: v for k, v in m.items() if k not in {"id", "timestamp", "type", "content"}}
        if extra:
            out.append(_code_block(json.dumps(extra, ensure_ascii=False, indent=2), lang="json"))
        else:
            out.append("_(no content)_\n\n")
    return "".join(out)


def main() -> int:
    a = _parse_args()
    in_path = a.input[1:] if a.input.startswith("@") else a.input

    d = _read_json(in_path)
    msgs = d.get("messages")
    if not isinstance(msgs, list):
        raise SystemExit("Invalid session JSON: expected top-level 'messages' array")

    # Ensure stable chronological output; preserve file order as tiebreak.
    indexed: List[Tuple[int, Dict[str, Any]]] = [(i, m) for i, m in enumerate(msgs) if isinstance(m, dict)]

    def sort_key(im: Tuple[int, Dict[str, Any]]):
        i, m = im
        ts = m.get("timestamp")
        return (ts or "", i)

    indexed.sort(key=sort_key)

    # Header
    print(f"# Session {d.get('sessionId', '(unknown)')}\n")
    print("## Metadata\n")
    meta = {
        "startTime": d.get("startTime"),
        "lastUpdated": d.get("lastUpdated"),
        "projectHash": d.get("projectHash"),
        "sourceFile": os.path.basename(in_path),
    }
    print(_code_block(json.dumps(meta, ensure_ascii=False, indent=2), lang="json"))

    print("## Timeline\n")
    for _, m in indexed:
        print(_render_message(m, include_thoughts=a.include_thoughts, max_chars=a.max_output_chars, max_lines=a.max_output_lines))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
