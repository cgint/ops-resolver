from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable


_API_BASE = "https://clouderrorreporting.googleapis.com/v1beta1"


class GcpErrorReportingError(RuntimeError):
    pass


@dataclass(frozen=True)
class ServiceFilter:
    service: str | None = None
    version: str | None = None
    resource_type: str | None = None


def _project_name(*, project_id: str, location: str | None = None) -> str:
    if location:
        return f"projects/{project_id}/locations/{location}"
    return f"projects/{project_id}"


def _get_access_token() -> str:
    """Return an access token from the local gcloud installation.

    We intentionally use `gcloud auth print-access-token` instead of ADC.
    This matches the interactive operator workflow and avoids adding auth deps.
    """

    try:
        proc = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise GcpErrorReportingError("gcloud not found in PATH") from exc
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        raise GcpErrorReportingError(f"gcloud auth print-access-token failed: {stderr}") from exc

    token = (proc.stdout or "").strip()
    if not token:
        raise GcpErrorReportingError("gcloud returned empty access token")
    return token


def _http_get_json(*, url: str, token: str, timeout_s: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8")
            if not body.strip():
                return {}
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        # Best-effort: include response body to make debugging easier.
        try:
            detail = exc.read().decode("utf-8")
        except Exception:  # noqa: BLE001
            detail = ""
        msg = f"HTTP {exc.code} for {url}"
        if detail.strip():
            msg += f": {detail.strip()}"
        raise GcpErrorReportingError(msg) from exc
    except urllib.error.URLError as exc:
        raise GcpErrorReportingError(f"Request failed for {url}: {exc}") from exc


def _encode_query(params: dict[str, Any]) -> str:
    cleaned: dict[str, Any] = {}
    for k, v in params.items():
        if v is None:
            continue
        cleaned[k] = v
    return urllib.parse.urlencode(cleaned, doseq=True)


def list_group_stats(
    *,
    project_id: str,
    period: str = "PERIOD_1_DAY",
    page_size: int = 20,
    order: str = "COUNT_DESC",
    page_token: str | None = None,
    group_ids: Iterable[str] | None = None,
    service_filter: ServiceFilter | None = None,
    location: str | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Call Error Reporting API: projects.groupStats.list.

    Docs:
      https://cloud.google.com/error-reporting/reference/rest/v1beta1/projects.groupStats/list

    Returns the raw JSON response.
    """

    token = _get_access_token()
    project_name = _project_name(project_id=project_id, location=location)

    params: dict[str, Any] = {
        "timeRange.period": period,
        "order": order,
        "pageSize": int(page_size),
        "pageToken": page_token,
    }

    if group_ids:
        params["groupId"] = list(group_ids)

    if service_filter:
        if service_filter.service:
            params["serviceFilter.service"] = service_filter.service
        if service_filter.version:
            params["serviceFilter.version"] = service_filter.version
        if service_filter.resource_type:
            params["serviceFilter.resourceType"] = service_filter.resource_type

    url = f"{_API_BASE}/{project_name}/groupStats?{_encode_query(params)}"
    return _http_get_json(url=url, token=token, timeout_s=timeout_s)


def list_events(
    *,
    project_id: str,
    group_id: str,
    period: str = "PERIOD_1_DAY",
    page_size: int = 20,
    page_token: str | None = None,
    service_filter: ServiceFilter | None = None,
    location: str | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Call Error Reporting API: projects.events.list.

    Docs:
      https://cloud.google.com/error-reporting/reference/rest/v1beta1/projects.events/list

    Returns the raw JSON response.
    """

    token = _get_access_token()
    project_name = _project_name(project_id=project_id, location=location)

    params: dict[str, Any] = {
        "groupId": group_id,
        "timeRange.period": period,
        "pageSize": int(page_size),
        "pageToken": page_token,
    }

    if service_filter:
        if service_filter.service:
            params["serviceFilter.service"] = service_filter.service
        if service_filter.version:
            params["serviceFilter.version"] = service_filter.version
        if service_filter.resource_type:
            params["serviceFilter.resourceType"] = service_filter.resource_type

    url = f"{_API_BASE}/{project_name}/events?{_encode_query(params)}"
    return _http_get_json(url=url, token=token, timeout_s=timeout_s)


def _first_line(s: str | None) -> str:
    if not s:
        return ""
    return s.split("\n", 1)[0].strip()


def summarize_markdown_with_raw(
    *,
    project_id: str,
    count_period: str = "PERIOD_30_DAYS",
    events_period: str = "PERIOD_1_DAY",
    top_n: int = 10,
    events_per_group: int = 3,
    service_filter: ServiceFilter | None = None,
    location: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Create a console-friendly markdown summary and return raw API responses.

    Returns:
      (markdown, raw_bundle)

    raw_bundle contains the raw REST responses that back the rendered summary:
      - group_stats: response from projects.groupStats.list
      - events_by_group: mapping groupId -> response from projects.events.list

    This allows callers (e.g. pi_skill_bridge) to persist raw payloads to disk by default,
    without requiring the operator/agent to bypass the bridge.
    """

    resp = list_group_stats(
        project_id=project_id,
        period=count_period,
        page_size=max(20, int(top_n)),
        order="COUNT_DESC",
        service_filter=service_filter,
        location=location,
    )

    stats = resp.get("errorGroupStats") or []

    def _count(item: dict[str, Any]) -> int:
        try:
            return int(item.get("count") or 0)
        except Exception:  # noqa: BLE001
            return 0

    stats = sorted(stats, key=_count, reverse=True)[: int(top_n)]

    lines: list[str] = []
    lines.append(f"## Error Reporting — `{project_id}`")
    lines.append("")
    lines.append(f"Counts: `{count_period}` via `projects.groupStats.list`")
    lines.append(f"Sample events: `{events_period}` via `projects.events.list`")
    lines.append("")

    lines.append("### Top groups")
    lines.append("| groupId | status | count | firstSeen | lastSeen | services | representative (first line) |")
    lines.append("|---|---:|---:|---|---|---|---|")

    for s in stats:
        g = s.get("group") or {}
        gid = g.get("groupId") or "-"
        status = g.get("resolutionStatus") or "-"
        count = s.get("count") or "0"
        first = s.get("firstSeenTime") or "-"
        last = s.get("lastSeenTime") or "-"

        affected = s.get("affectedServices") or []
        svcs = sorted({a.get("service") for a in affected if isinstance(a, dict) and a.get("service")})
        svcs_str = ", ".join(svcs) if svcs else "-"

        rep = s.get("representative") or {}
        msg = _first_line(rep.get("message"))
        msg = msg.replace("|", "\\|")

        lines.append(
            f"| `{gid}` | {status} | {count} | {first} | {last} | {svcs_str} | {msg[:160]} |"
        )

    lines.append("")
    lines.append(f"### Sample events (top {len(stats)} groups)")

    events_by_group: dict[str, Any] = {}

    for s in stats:
        g = s.get("group") or {}
        gid = g.get("groupId")
        if not gid:
            continue

        rep = s.get("representative") or {}
        lines.append("")
        lines.append(f"#### `{gid}` — {_first_line(rep.get('message'))[:220]}")

        ev_resp = list_events(
            project_id=project_id,
            group_id=str(gid),
            period=events_period,
            page_size=int(events_per_group),
            service_filter=service_filter,
            location=location,
        )
        events_by_group[str(gid)] = ev_resp

        ev = ev_resp.get("errorEvents") or []

        if not ev:
            lines.append(f"(no events returned for `{events_period}`)")
            continue

        for e in ev:
            if not isinstance(e, dict):
                continue
            sc = e.get("serviceContext") or {}
            et = e.get("eventTime") or "-"
            svc = sc.get("service") if isinstance(sc, dict) else None
            rt = sc.get("resourceType") if isinstance(sc, dict) else None
            msg = _first_line(e.get("message"))
            lines.append(f"- {et} service={svc} resourceType={rt} :: {msg[:220]}")

    lines.append("")

    raw_bundle: dict[str, Any] = {
        "project_id": project_id,
        "count_period": count_period,
        "events_period": events_period,
        "top_n": int(top_n),
        "events_per_group": int(events_per_group),
        "group_stats": resp,
        "events_by_group": events_by_group,
    }

    return "\n".join(lines), raw_bundle


def summarize_markdown(
    *,
    project_id: str,
    count_period: str = "PERIOD_30_DAYS",
    events_period: str = "PERIOD_1_DAY",
    top_n: int = 10,
    events_per_group: int = 3,
    service_filter: ServiceFilter | None = None,
    location: str | None = None,
) -> str:
    """Create a console-friendly markdown summary.

    This is meant to look similar to the Error Reporting UI: top groups + sample events.
    """

    md, _raw = summarize_markdown_with_raw(
        project_id=project_id,
        count_period=count_period,
        events_period=events_period,
        top_n=top_n,
        events_per_group=events_per_group,
        service_filter=service_filter,
        location=location,
    )
    return md
