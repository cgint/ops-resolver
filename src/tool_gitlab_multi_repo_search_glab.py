"""GitLab multi-repo code search via glab.

This tool mimics the behavior of the legacy PHP tool:
  Workspace-java8/devsupport-solution/workspace-tools/src/gitsearch/gitsearch.php

Key idea:
- discover groups and projects through GitLab API
- run project search (scope=blobs) across many projects
- cap concurrency to avoid hammering GitLab

Implementation choice:
- Use `glab api ...` as the transport/auth layer.
  This keeps token/host handling in glab and avoids hardcoding credentials.

Output:
- Structured JSON (better for agent usage than HTML)

NOTE:
- This can still be heavy on GitLab. Keep concurrency low.
"""

from __future__ import annotations

import json
import random
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Iterable

import dspy  # type: ignore[import-untyped]


_DEFAULT_PRIO_GROUP_MATCHERS: list[str] = [
    "smec*",
    "whoop",
    "adengine*",
    "platform*",
    "billing",
    "client*",
    "inventory*",
    "retailhub",
    "dagster*",
    "data*",
    "is",
    "shopping",
    "shared*",
    "solutions",
    "pricingengine",
    "products",
    "looker*",
    "google-pmax",
    "orchestrator",
    "devops",
    "devsupport",
    "Goals and Budget",
    "google-ads-*",
    "ads-performance-*",
    "util-libraries",
    "extension-libraries",
    "ms-ads-performance-data",
]


@dataclass(frozen=True)
class SearchHit:
    project_id: int
    project_path_with_namespace: str | None
    project_web_url: str | None
    filename: str | None
    ref: str | None
    startline: int | None
    data: str | None
    blob_url: str | None


@dataclass(frozen=True)
class SearchError:
    project_id: int
    project_path_with_namespace: str | None
    message: str
    is_rate_limited: bool = False


@dataclass(frozen=True)
class GitLabMultiRepoSearchResult:
    query: str
    selected_group_ids: list[int]
    selected_group_matchers: list[str]
    projects_total: int
    projects_searched: int
    projects_with_hits: int
    hits_total: int
    hits: list[SearchHit]
    errors: list[SearchError]
    elapsed_s: float

    def to_json(self) -> str:
        return json.dumps(
            {
                "query": self.query,
                "selected_group_ids": self.selected_group_ids,
                "selected_group_matchers": self.selected_group_matchers,
                "projects_total": self.projects_total,
                "projects_searched": self.projects_searched,
                "projects_with_hits": self.projects_with_hits,
                "hits_total": self.hits_total,
                "hits": [
                    {
                        "project_id": h.project_id,
                        "project_path_with_namespace": h.project_path_with_namespace,
                        "project_web_url": h.project_web_url,
                        "filename": h.filename,
                        "ref": h.ref,
                        "startline": h.startline,
                        "data": h.data,
                        "blob_url": h.blob_url,
                    }
                    for h in self.hits
                ],
                "errors": [
                    {
                        "project_id": e.project_id,
                        "project_path_with_namespace": e.project_path_with_namespace,
                        "message": e.message,
                        "is_rate_limited": e.is_rate_limited,
                    }
                    for e in self.errors
                ],
                "elapsed_s": self.elapsed_s,
            },
            ensure_ascii=False,
            indent=2,
        )


def _is_rate_limit_text(text: str) -> bool:
    t = text.lower()
    return "429" in t or "too many requests" in t or "rate" in t and "limit" in t


def _run_glab(args: list[str], *, timeout_s: int) -> subprocess.CompletedProcess[str]:
    # We want *text* output for JSON parsing.
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def _parse_glab_json_maybe_paginated(stdout: str) -> Any:
    """Parse `glab api` JSON.

    Important: `glab api --paginate` may output *multiple JSON documents*.
    Depending on glab version/config, these can be:
    - one JSON value per line, or
    - JSON values concatenated with no delimiter besides whitespace.

    Strategy:
    1) Try to parse as a single JSON value.
    2) If that fails, repeatedly `raw_decode` JSON values from the string.
       If all values are lists, merge them.
    """

    s = (stdout or "").strip()
    if not s:
        return None

    try:
        return json.loads(s)
    except Exception:
        pass

    decoder = json.JSONDecoder()
    idx = 0
    values: list[Any] = []

    while idx < len(s):
        # skip whitespace
        while idx < len(s) and s[idx].isspace():
            idx += 1
        if idx >= len(s):
            break

        try:
            val, next_idx = decoder.raw_decode(s, idx)
        except Exception:
            return {"_raw": s}

        values.append(val)
        idx = next_idx

    if not values:
        return None

    if all(isinstance(v, list) for v in values):
        merged: list[Any] = []
        for v in values:
            merged.extend(v)
        return merged

    return values


def _glab_api_json(
    endpoint: str,
    *,
    paginate: bool,
    timeout_s: int,
) -> Any:
    args = ["glab", "api"]
    if paginate:
        args.append("--paginate")
    args.append(endpoint)

    proc = _run_glab(args, timeout_s=timeout_s)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip() or f"glab api failed: {endpoint}"
        raise RuntimeError(msg)

    return _parse_glab_json_maybe_paginated(proc.stdout)


def _match_group_name(name: str, matchers: Iterable[str]) -> bool:
    # Match like the PHP version (prefix match when pattern ends with '*'),
    # but support general glob patterns as well.
    n = (name or "").strip()
    n_low = n.lower()
    for m in matchers:
        mm = (m or "").strip()
        if not mm:
            continue
        # Case-insensitive matching for convenience.
        if fnmatchcase(n_low, mm.lower()):
            return True
    return False


def _blob_url(project_web_url: str | None, *, ref: str | None, filename: str | None, startline: int | None) -> str | None:
    if not project_web_url or not ref or not filename:
        return None

    # GitLab search results usually provide a snippet starting slightly above the first match.
    # The legacy PHP tool links to startline+2; we keep the same behavior to be comparable.
    line = None
    if isinstance(startline, int):
        line = startline + 2

    base = project_web_url.rstrip("/")
    url = f"{base}/-/blob/{ref}/{filename}"
    if line is not None:
        url += f"#L{line}"
    return url


def gitlab_multi_repo_search_glab(
    *,
    query: str,
    group_ids: list[int] | None = None,
    group_name_matchers: list[str] | None = None,
    include_archived: bool = False,
    include_subgroups: bool = True,
    per_project_limit: int = 20,
    max_projects: int = 300,
    concurrency: int = 4,
    timeout_s: int = 40,
    max_retries: int = 3,
    base_backoff_s: float = 2.0,
) -> GitLabMultiRepoSearchResult:
    """Search for `query` across many repos by orchestrating `glab api` calls."""

    q = (query or "").strip()
    if not q:
        raise ValueError("query must be non-empty")

    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")

    selected_group_ids: list[int] = list(group_ids or [])

    matchers: list[str]
    if group_name_matchers is not None and len(group_name_matchers) > 0:
        matchers = list(group_name_matchers)
    elif not selected_group_ids:
        matchers = list(_DEFAULT_PRIO_GROUP_MATCHERS)
    else:
        matchers = []

    start = time.time()

    # 1) Discover groups if needed
    if not selected_group_ids:
        groups = _glab_api_json(
            "groups?archived=false&per_page=100",
            paginate=True,
            timeout_s=timeout_s,
        )
        groups = groups or []
        if not isinstance(groups, list):
            raise RuntimeError(f"Unexpected groups response type: {type(groups)}")

        selected_group_ids = [int(g["id"]) for g in groups if _match_group_name(str(g.get("name") or ""), matchers)]

    # 2) List projects for groups
    projects: list[dict[str, Any]] = []
    archived_str = "true" if include_archived else "false"
    include_subgroups_str = "true" if include_subgroups else "false"

    for gid in selected_group_ids:
        endpoint = (
            f"groups/{gid}/projects?archived={archived_str}"
            f"&include_subgroups={include_subgroups_str}"
            f"&per_page=100"
        )
        prjs = _glab_api_json(endpoint, paginate=True, timeout_s=timeout_s) or []
        if not isinstance(prjs, list):
            raise RuntimeError(f"Unexpected projects response for group {gid}: {type(prjs)}")
        projects.extend(prjs)

    # De-duplicate by project id
    by_id: dict[int, dict[str, Any]] = {}
    for p in projects:
        pid_raw = p.get("id")
        if pid_raw is None:
            continue
        try:
            pid = int(pid_raw)
        except Exception:
            continue
        by_id[pid] = p

    project_list = list(by_id.values())

    if max_projects > 0 and len(project_list) > max_projects:
        raise RuntimeError(
            f"Refusing to search {len(project_list)} projects (max_projects={max_projects}). "
            "Narrow the group selection or increase --max-projects."
        )

    # 3) Search each project (bounded concurrency)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _search_one(project: dict[str, Any]) -> tuple[int, list[SearchHit], SearchError | None]:
        pid_raw = project.get("id")
        if pid_raw is None:
            return 0, [], SearchError(project_id=0, project_path_with_namespace=None, message="Project id missing")
        pid = int(pid_raw)
        ppath = project.get("path_with_namespace")
        pweb = project.get("web_url")

        encoded = urllib.parse.quote(q, safe="")
        endpoint = f"projects/{pid}/search?scope=blobs&search={encoded}"

        attempt = 0
        while True:
            attempt += 1
            proc = _run_glab(["glab", "api", endpoint], timeout_s=timeout_s)
            if proc.returncode == 0:
                payload = _parse_glab_json_maybe_paginated(proc.stdout) or []
                if not isinstance(payload, list):
                    # Sometimes errors come back as objects; treat as error
                    msg = f"Unexpected search response for project {pid}: {payload}"
                    return pid, [], SearchError(project_id=pid, project_path_with_namespace=ppath, message=msg)

                hits: list[SearchHit] = []
                for item in payload[: max(0, int(per_project_limit))]:
                    if not isinstance(item, dict):
                        continue
                    filename = item.get("filename") or item.get("path")
                    ref = item.get("ref")
                    startline = item.get("startline")
                    try:
                        startline_i = int(startline) if startline is not None else None
                    except Exception:
                        startline_i = None
                    data = item.get("data")
                    hits.append(
                        SearchHit(
                            project_id=pid,
                            project_path_with_namespace=str(ppath) if ppath is not None else None,
                            project_web_url=str(pweb) if pweb is not None else None,
                            filename=str(filename) if filename is not None else None,
                            ref=str(ref) if ref is not None else None,
                            startline=startline_i,
                            data=str(data) if data is not None else None,
                            blob_url=_blob_url(
                                str(pweb) if pweb is not None else None,
                                ref=str(ref) if ref is not None else None,
                                filename=str(filename) if filename is not None else None,
                                startline=startline_i,
                            ),
                        )
                    )

                return pid, hits, None

            # error
            err_text = (proc.stderr or proc.stdout or "").strip()
            rate_limited = _is_rate_limit_text(err_text)

            if rate_limited and attempt <= max_retries:
                # bounded exponential backoff with jitter
                sleep_s = base_backoff_s * (2 ** (attempt - 1))
                sleep_s *= 1.0 + random.random() * 0.2
                time.sleep(sleep_s)
                continue

            msg = err_text or f"glab api failed for project {pid}"
            return pid, [], SearchError(
                project_id=pid,
                project_path_with_namespace=str(ppath) if ppath is not None else None,
                message=msg,
                is_rate_limited=rate_limited,
            )

    hits_all: list[SearchHit] = []
    errors: list[SearchError] = []
    projects_with_hits: set[int] = set()

    with ThreadPoolExecutor(max_workers=int(concurrency)) as ex:
        futs = [ex.submit(_search_one, p) for p in project_list]
        for fut in as_completed(futs):
            _pid, hits, err = fut.result()
            if err is not None:
                errors.append(err)
            if hits:
                projects_with_hits.add(int(_pid))
                hits_all.extend(hits)

    elapsed = time.time() - start

    return GitLabMultiRepoSearchResult(
        query=q,
        selected_group_ids=[int(x) for x in selected_group_ids],
        selected_group_matchers=list(matchers),
        projects_total=len(project_list),
        projects_searched=len(project_list),
        projects_with_hits=len(projects_with_hits),
        hits_total=len(hits_all),
        hits=hits_all,
        errors=errors,
        elapsed_s=elapsed,
    )


def gitlab_multi_repo_search_glab_json(**kwargs: Any) -> str:
    return gitlab_multi_repo_search_glab(**kwargs).to_json()


def get_gitlab_multi_repo_search_tool() -> dspy.Tool:  # type: ignore[no-any-unimported]
    """Expose as a DSPy tool (not wired by default)."""

    return dspy.Tool(
        lambda query: gitlab_multi_repo_search_glab_json(query=query),
        desc=(
            "Search for a code/text string across many GitLab repositories. "
            "This tool orchestrates `glab api` calls and returns JSON with hits. "
            "Keep queries specific and avoid broad group selection."
        ),
    )
