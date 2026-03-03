"""GitSearch tool.

This module provides a small wrapper around the internal GitSearch service:
  https://gitsearch.prod.devsupport.smec.services/?search=<query>

Notes / constraints:
- The service can be slow/heavy; callers should throttle.
- Response format is not guaranteed (typically HTML). We provide best-effort link extraction.
"""

from __future__ import annotations

import json
import re
import ssl
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GitSearchResult:
    query: str
    url: str
    status: int | None
    content_type: str | None
    links: list[str]
    snippet: str
    truncated: bool
    elapsed_s: float

    def to_json(self) -> str:
        return json.dumps(
            {
                "query": self.query,
                "url": self.url,
                "status": self.status,
                "content_type": self.content_type,
                "links": self.links,
                "snippet": self.snippet,
                "truncated": self.truncated,
                "elapsed_s": self.elapsed_s,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=False,
        )


def _extract_links(html: str) -> list[str]:
    # Best-effort extraction of hrefs.
    # Keep simple and dependency-free.
    hrefs = re.findall(r"href=\"([^\"]+)\"", html, flags=re.IGNORECASE)
    # Normalize and keep unique while preserving order.
    out: list[str] = []
    seen: set[str] = set()
    for h in hrefs:
        h = h.strip()
        if not h or h.startswith("#"):
            continue
        if h in seen:
            continue
        seen.add(h)
        out.append(h)
    return out


def _polite_throttle(*, state_file: Path, min_interval_s: int) -> None:
    """Enforce a minimum interval between gitsearch calls.

    This prevents accidental hammering by the agent. It's intentionally global
    (per machine) and lightweight.
    """

    if min_interval_s <= 0:
        return

    now = time.time()
    try:
        last = float(state_file.read_text().strip())
    except Exception:
        last = 0.0

    delta = now - last
    if delta < min_interval_s:
        time.sleep(min_interval_s - delta)

    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(str(time.time()))
    except Exception:
        # If we can't persist, we still continue.
        pass


def gitsearch_query(
    *,
    query: str,
    base_url: str = "https://gitsearch.prod.devsupport.smec.services/",
    timeout_s: int = 240,
    insecure_tls: bool = False,
    max_bytes: int = 200_000,
    max_links: int = 30,
    min_interval_s: int = 20,
    throttle_state_file: str = "/tmp/ops-resolver-gitsearch-last-call.txt",
) -> GitSearchResult:
    """Query the internal GitSearch service.

    Returns a structured result with a snippet and extracted links.

    Parameters
    - insecure_tls: if True, disable TLS verification (only for internal use).
    - max_bytes: cap the downloaded response body.
    - min_interval_s: enforce a sleep between consecutive calls (politeness).
    """

    if not query.strip():
        raise ValueError("query must be non-empty")

    _polite_throttle(state_file=Path(throttle_state_file), min_interval_s=min_interval_s)

    q = urllib.parse.quote(query)
    url = base_url.rstrip("/") + "/?search=" + q

    ctx: ssl.SSLContext | None = None
    if insecure_tls:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(url, headers={"User-Agent": "ops-resolver-gitsearch-skill/1.0"})

    start = time.time()
    status: int | None = None
    content_type: str | None = None
    raw = b""
    truncated = False

    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as r:
            status = getattr(r, "status", None)
            content_type = r.headers.get("content-type")

            # Read up to max_bytes (service responses can be big)
            while True:
                chunk = r.read(min(64 * 1024, max_bytes - len(raw)))
                if not chunk:
                    break
                raw += chunk
                if len(raw) >= max_bytes:
                    truncated = True
                    break
    except Exception as exc:
        elapsed = time.time() - start
        # Surface failure as a JSON-ish result instead of raising, so the skill can still show context.
        return GitSearchResult(
            query=query,
            url=url,
            status=status,
            content_type=content_type,
            links=[],
            snippet=f"ERROR: {type(exc).__name__}: {exc}",
            truncated=False,
            elapsed_s=elapsed,
        )

    elapsed = time.time() - start

    text = raw.decode("utf-8", errors="replace")
    links = _extract_links(text)

    # Prefer links that look like GitLab file/repo hits.
    preferred: list[str] = []
    other: list[str] = []
    for link in links:
        if "gitlab" in link or "/-/blob/" in link or "/-/tree/" in link or "/-/search" in link:
            preferred.append(link)
        else:
            other.append(link)

    merged = preferred + other

    return GitSearchResult(
        query=query,
        url=url,
        status=status,
        content_type=content_type,
        links=merged[:max_links],
        snippet=text[:2000],
        truncated=truncated,
        elapsed_s=elapsed,
    )


def gitsearch_query_json(**kwargs: Any) -> str:
    return gitsearch_query(**kwargs).to_json()
