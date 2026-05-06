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
from concurrent.futures import ThreadPoolExecutor, as_completed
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


@dataclass(frozen=True)
class ProjectRef:
    id: int
    path_with_namespace: str | None
    web_url: str | None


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


def _blob_url(
    project_web_url: str | None,
    *,
    ref: str | None,
    filename: str | None,
    startline: int | None,
) -> str | None:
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


def _normalize_query(query: str) -> str:
    q = (query or "").strip()
    if not q:
        raise ValueError("query must be non-empty")
    return q


def _validate_concurrency(concurrency: int) -> None:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")


def _resolve_group_matchers(
    *,
    selected_group_ids: list[int],
    group_name_matchers: list[str] | None,
) -> list[str]:
    if group_name_matchers is not None and len(group_name_matchers) > 0:
        return list(group_name_matchers)
    if not selected_group_ids:
        return list(_DEFAULT_PRIO_GROUP_MATCHERS)
    return []


def _discover_group_ids(*, selected_group_ids: list[int], matchers: list[str], timeout_s: int) -> list[int]:
    if selected_group_ids:
        return list(selected_group_ids)

    groups = _glab_api_json(
        "groups?archived=false&per_page=100",
        paginate=True,
        timeout_s=timeout_s,
    )
    groups = groups or []
    if not isinstance(groups, list):
        raise RuntimeError(f"Unexpected groups response type: {type(groups)}")

    return [int(g["id"]) for g in groups if _match_group_name(str(g.get("name") or ""), matchers)]


def _list_projects_for_groups(
    group_ids: list[int],
    *,
    include_archived: bool,
    include_subgroups: bool,
    timeout_s: int,
) -> list[dict[str, Any]]:
    projects: list[dict[str, Any]] = []
    archived_str = "true" if include_archived else "false"
    include_subgroups_str = "true" if include_subgroups else "false"

    for gid in group_ids:
        endpoint = (
            f"groups/{gid}/projects?archived={archived_str}"
            f"&include_subgroups={include_subgroups_str}"
            f"&per_page=100"
        )
        prjs = _glab_api_json(endpoint, paginate=True, timeout_s=timeout_s) or []
        if not isinstance(prjs, list):
            raise RuntimeError(f"Unexpected projects response for group {gid}: {type(prjs)}")
        projects.extend(prjs)

    return projects


def _dedupe_projects(projects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[int, dict[str, Any]] = {}
    for project in projects:
        pid_raw = project.get("id")
        if pid_raw is None:
            continue
        try:
            pid = int(pid_raw)
        except Exception:
            continue
        by_id[pid] = project
    return list(by_id.values())


def _enforce_max_projects(project_list: list[dict[str, Any]], *, max_projects: int) -> None:
    if max_projects > 0 and len(project_list) > max_projects:
        raise RuntimeError(
            f"Refusing to search {len(project_list)} projects (max_projects={max_projects}). "
            "Narrow the group selection or increase --max-projects."
        )


def _project_ref(project: dict[str, Any]) -> ProjectRef | None:
    pid_raw = project.get("id")
    if pid_raw is None:
        return None

    try:
        pid = int(pid_raw)
    except Exception:
        return None

    ppath = project.get("path_with_namespace")
    pweb = project.get("web_url")
    return ProjectRef(
        id=pid,
        path_with_namespace=str(ppath) if ppath is not None else None,
        web_url=str(pweb) if pweb is not None else None,
    )


def _search_endpoint(*, project_id: int, query: str) -> str:
    encoded = urllib.parse.quote(query, safe="")
    return f"projects/{project_id}/search?scope=blobs&search={encoded}"


def _compute_backoff_sleep_s(*, base_backoff_s: float, attempt: int) -> float:
    sleep_s = base_backoff_s * (2 ** (attempt - 1))
    return sleep_s * (1.0 + random.random() * 0.2)


def _run_glab_search_with_retries(
    endpoint: str,
    *,
    timeout_s: int,
    max_retries: int,
    base_backoff_s: float,
) -> subprocess.CompletedProcess[str]:
    attempt = 0
    while True:
        attempt += 1
        proc = _run_glab(["glab", "api", endpoint], timeout_s=timeout_s)
        if proc.returncode == 0:
            return proc

        err_text = (proc.stderr or proc.stdout or "").strip()
        if not _is_rate_limit_text(err_text) or attempt > max_retries:
            return proc

        time.sleep(_compute_backoff_sleep_s(base_backoff_s=base_backoff_s, attempt=attempt))


def _payload_to_hits(
    payload: Any,
    *,
    project: ProjectRef,
    per_project_limit: int,
) -> list[SearchHit]:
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
                project_id=project.id,
                project_path_with_namespace=project.path_with_namespace,
                project_web_url=project.web_url,
                filename=str(filename) if filename is not None else None,
                ref=str(ref) if ref is not None else None,
                startline=startline_i,
                data=str(data) if data is not None else None,
                blob_url=_blob_url(
                    project.web_url,
                    ref=str(ref) if ref is not None else None,
                    filename=str(filename) if filename is not None else None,
                    startline=startline_i,
                ),
            )
        )
    return hits


def _search_project(
    project: dict[str, Any],
    *,
    query: str,
    per_project_limit: int,
    timeout_s: int,
    max_retries: int,
    base_backoff_s: float,
) -> tuple[int, list[SearchHit], SearchError | None]:
    project_ref = _project_ref(project)
    if project_ref is None:
        return 0, [], SearchError(project_id=0, project_path_with_namespace=None, message="Project id missing")

    endpoint = _search_endpoint(project_id=project_ref.id, query=query)
    proc = _run_glab_search_with_retries(
        endpoint,
        timeout_s=timeout_s,
        max_retries=max_retries,
        base_backoff_s=base_backoff_s,
    )

    if proc.returncode != 0:
        err_text = (proc.stderr or proc.stdout or "").strip()
        rate_limited = _is_rate_limit_text(err_text)
        msg = err_text or f"glab api failed for project {project_ref.id}"
        return project_ref.id, [], SearchError(
            project_id=project_ref.id,
            project_path_with_namespace=project_ref.path_with_namespace,
            message=msg,
            is_rate_limited=rate_limited,
        )

    payload = _parse_glab_json_maybe_paginated(proc.stdout) or []
    if not isinstance(payload, list):
        msg = f"Unexpected search response for project {project_ref.id}: {payload}"
        return project_ref.id, [], SearchError(
            project_id=project_ref.id,
            project_path_with_namespace=project_ref.path_with_namespace,
            message=msg,
        )

    return project_ref.id, _payload_to_hits(
        payload,
        project=project_ref,
        per_project_limit=per_project_limit,
    ), None


def _search_projects(
    project_list: list[dict[str, Any]],
    *,
    query: str,
    per_project_limit: int,
    concurrency: int,
    timeout_s: int,
    max_retries: int,
    base_backoff_s: float,
) -> tuple[list[SearchHit], list[SearchError], set[int]]:
    hits_all: list[SearchHit] = []
    errors: list[SearchError] = []
    projects_with_hits: set[int] = set()

    with ThreadPoolExecutor(max_workers=int(concurrency)) as ex:
        futures = [
            ex.submit(
                _search_project,
                project,
                query=query,
                per_project_limit=per_project_limit,
                timeout_s=timeout_s,
                max_retries=max_retries,
                base_backoff_s=base_backoff_s,
            )
            for project in project_list
        ]
        for fut in as_completed(futures):
            project_id, hits, err = fut.result()
            if err is not None:
                errors.append(err)
            if hits:
                projects_with_hits.add(int(project_id))
                hits_all.extend(hits)

    return hits_all, errors, projects_with_hits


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

    q = _normalize_query(query)
    _validate_concurrency(concurrency)

    selected_group_ids = list(group_ids or [])
    matchers = _resolve_group_matchers(
        selected_group_ids=selected_group_ids,
        group_name_matchers=group_name_matchers,
    )

    start = time.time()

    selected_group_ids = _discover_group_ids(
        selected_group_ids=selected_group_ids,
        matchers=matchers,
        timeout_s=timeout_s,
    )
    projects = _list_projects_for_groups(
        selected_group_ids,
        include_archived=include_archived,
        include_subgroups=include_subgroups,
        timeout_s=timeout_s,
    )
    project_list = _dedupe_projects(projects)
    _enforce_max_projects(project_list, max_projects=max_projects)

    hits_all, errors, projects_with_hits = _search_projects(
        project_list,
        query=q,
        per_project_limit=per_project_limit,
        concurrency=concurrency,
        timeout_s=timeout_s,
        max_retries=max_retries,
        base_backoff_s=base_backoff_s,
    )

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
