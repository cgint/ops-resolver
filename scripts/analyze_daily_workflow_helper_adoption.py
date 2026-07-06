#!/usr/bin/env python3
"""Reproducible daily-workflow-helper adoption analysis from Kubernetes pod logs.

Purpose
- Persist raw evidence from Kubernetes pod logs.
- Reduce noise from static assets, socket polling, probes, and root page refreshes.
- Produce a reproducible summary for windows like 24h or 30d.

Important limitation
- This reads `kubectl logs` from matching pods (and `--previous` when available).
- It does not read nginx logs or Cloud Logging.
- Requested windows like 30d may not be fully available if pod/container logs no longer exist.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import html
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

HTTP_RE = re.compile(
    r'"(?P<method>GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+'
    r'(?P<path>[^\s]+)\s+HTTP/1\.1"\s+(?P<status>\d+)'
)
TS_RE = re.compile(r'^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
WS_USER_RE = re.compile(r'joined room user:(?P<user>[^\s]+)')
FEATURE_ROUTE_SCHEMA_VERSION = "v8"
EXPECTED_FEATURES = ["janecarl", "scva", "settings", "recap"]
FEATURE_ROUTE_PREFIXES: dict[str, tuple[str, ...]] = {
    "janecarl": ("/api/janecarl", "/history/janecarl", "/janecarl"),
    "scva": ("/api/scva", "/scva"),
    "recap": ("/api/recap", "/recap"),
    "settings": ("/api/user/settings", "/settings"),
}


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--namespace", default="default")
    p.add_argument("--selector", default="app=daily-workflow-helper")
    p.add_argument("--window", default="24h", help="window, e.g. 24h, 7d, 30d")
    p.add_argument(
        "--output-dir",
        default=".agent-work/daily-workflow-helper-access",
        help="Base output directory",
    )
    p.add_argument("--pod", help="Optional single pod override")
    p.add_argument("--project-id", default="smec-devsupport-prod")
    p.add_argument("--cluster-name", default="smec-devsupport-prod")
    p.add_argument("--container-name", default="daily-workflow-helper")
    p.add_argument(
        "--source",
        choices=["auto", "pod", "cloud"],
        default="auto",
        help="Log source. auto uses cloud for long windows.",
    )
    p.add_argument(
        "--cloud-limit",
        type=int,
        default=100000,
        help="Max log entries to fetch from Cloud Logging",
    )
    p.add_argument(
        "--cache-max-age",
        default="1h",
        help="Reuse previously fetched raw data when newer than this age, e.g. 1h, 30m",
    )
    p.add_argument(
        "--use-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse recent fetched raw data when request parameters match",
    )
    p.add_argument(
        "--include-previous",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also attempt `kubectl logs --previous` for matching pods",
    )
    return p.parse_args()


def ensure_dirs(base: Path) -> dict[str, Path]:
    paths = {
        "base": base,
        "raw": base / "raw",
        "raw_http": base / "raw" / "http-access",
        "raw_cloud_days": base / "raw" / "cloud-days",
        "consolidated": base / "consolidated",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def list_pods(namespace: str, selector: str, pod_override: str | None) -> list[str]:
    if pod_override:
        return [pod_override]
    cp = run(["kubectl", "get", "pods", "-n", namespace, "-l", selector, "-o", "json"])
    data = json.loads(cp.stdout)
    pods = [item["metadata"]["name"] for item in data.get("items", [])]
    if not pods:
        raise SystemExit(f"No pods found for selector {selector!r} in namespace {namespace!r}")
    return sorted(pods)


def kubectl_since_value(window: str) -> str:
    m = re.fullmatch(r"(\d+)([smhd])", window)
    if not m:
        return window
    value = int(m.group(1))
    unit = m.group(2)
    if unit == "d":
        return f"{value * 24}h"
    return window


def choose_source(requested: str, window: str) -> str:
    if requested in {"pod", "cloud"}:
        return requested
    td = parse_window_to_timedelta(window)
    if td and td > dt.timedelta(days=2):
        return "cloud"
    return "pod"


def window_bounds(window: str) -> tuple[str, str]:
    td = parse_window_to_timedelta(window)
    if td is None:
        raise SystemExit(f"Unsupported window format: {window}")
    end = dt.datetime.now(dt.timezone.utc)
    start = end - td
    return start.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ")


def iter_day_ranges(start_iso: str, end_iso: str) -> list[tuple[str, str, str]]:
    start_dt = parse_iso_utc(start_iso)
    end_dt = parse_iso_utc(end_iso)
    day_start = dt.datetime(start_dt.year, start_dt.month, start_dt.day, tzinfo=dt.timezone.utc)
    out: list[tuple[str, str, str]] = []
    while day_start < end_dt:
        day_end = min(day_start + dt.timedelta(days=1), end_dt)
        seg_start = max(day_start, start_dt)
        seg_end = day_end
        out.append(
            (
                day_start.strftime("%Y-%m-%d"),
                seg_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                seg_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        )
        day_start += dt.timedelta(days=1)
    return out


def cloud_logging_filter(*, project_id: str, cluster_name: str, namespace: str, container_name: str, selector: str, start: str, end: str) -> str:
    label_key, _, label_value = selector.partition("=")
    selector_clause = ""
    if label_key and label_value:
        selector_clause = f' AND labels."k8s-pod/{label_key}"="{label_value}"'
    adoption_clause = " OR ".join([
        'textPayload:"joined room user:"',
        'textPayload:"request_initial_data"',
        'textPayload:"initial_data_requested"',
        'textPayload:"/api/scva"',
        'textPayload:"/scva"',
        'textPayload:"/api/janecarl"',
        'textPayload:"/history/janecarl"',
        'textPayload:"/janecarl"',
        'textPayload:"/api/recap"',
        'textPayload:"/recap"',
        'textPayload:"/api/user/settings"',
        'textPayload:"/settings"',
    ])
    return (
        'resource.type="k8s_container"'
        f' AND resource.labels.project_id="{project_id}"'
        f' AND resource.labels.cluster_name="{cluster_name}"'
        f' AND resource.labels.namespace_name="{namespace}"'
        f' AND resource.labels.container_name="{container_name}"'
        f'{selector_clause}'
        f' AND timestamp>="{start}"'
        f' AND timestamp<="{end}"'
        f' AND ({adoption_clause})'
    )


def _cloud_day_paths(raw_cloud_days: Path, day: str) -> tuple[Path, Path, Path]:
    day_dir = raw_cloud_days / day
    return day_dir / "entries.json", day_dir / "lines.txt", day_dir / "meta.json"


def _is_day_stale(day: str, meta: dict[str, Any] | None, *, cache_max_age: str) -> bool:
    if not meta or not meta.get("fetched_at"):
        return True
    day_dt = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    today = dt.datetime.now(dt.timezone.utc).date()
    if day_dt.date() < today:
        return False
    td = parse_window_to_timedelta(cache_max_age)
    if td is None:
        raise SystemExit(f"Unsupported cache age format: {cache_max_age}")
    age = dt.datetime.now(dt.timezone.utc) - parse_iso_utc(meta["fetched_at"])
    return age > td


def _load_day_cache(raw_cloud_days: Path, day: str, *, signature: dict[str, Any], cache_max_age: str, use_cache: bool) -> tuple[list[str] | None, dict[str, Any] | None]:
    entries_path, lines_path, meta_path = _cloud_day_paths(raw_cloud_days, day)
    if not use_cache or not lines_path.exists() or not meta_path.exists() or not entries_path.exists():
        return None, None
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return None, None
    if meta.get("request_signature") != signature:
        return None, meta
    if _is_day_stale(day, meta, cache_max_age=cache_max_age):
        return None, meta
    lines = [line for line in lines_path.read_text().splitlines() if line.strip()]
    return lines, meta


def _write_day_cache(raw_cloud_days: Path, day: str, *, entries: list[dict[str, Any]], lines: list[str], meta: dict[str, Any]) -> None:
    entries_path, lines_path, meta_path = _cloud_day_paths(raw_cloud_days, day)
    entries_path.parent.mkdir(parents=True, exist_ok=True)
    entries_path.write_text(json.dumps(entries, indent=2) + "\n")
    lines_path.write_text("\n".join(lines) + ("\n" if lines else ""))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def fetch_cloud_logs_day_by_day(*, raw_cloud_days: Path, project_id: str, cluster_name: str, namespace: str, container_name: str, selector: str, window: str, limit: int, cache_max_age: str, use_cache: bool, request_signature: dict[str, Any]) -> tuple[list[str], list[dict[str, str]], str]:
    start, end = window_bounds(window)
    day_ranges = iter_day_ranges(start, end)
    all_lines: list[str] = []
    sources: list[dict[str, str]] = []
    queries: list[str] = []
    per_day_limit = max(1000, limit // max(1, len(day_ranges)))

    for day, day_start, day_end in day_ranges:
        cached_lines, cached_meta = _load_day_cache(
            raw_cloud_days,
            day,
            signature=request_signature,
            cache_max_age=cache_max_age,
            use_cache=use_cache,
        )
        if cached_lines is not None:
            all_lines.extend(cached_lines)
            sources.append({"source": "cloud-day-cache", "line_count": str(len(cached_lines)), "detail": day})
            queries.append((cached_meta or {}).get("query", ""))
            continue

        query = cloud_logging_filter(
            project_id=project_id,
            cluster_name=cluster_name,
            namespace=namespace,
            container_name=container_name,
            selector=selector,
            start=day_start,
            end=day_end,
        )
        cmd = [
            "gcloud", "logging", "read", query,
            f"--project={project_id}",
            f"--limit={per_day_limit}",
            "--order=asc",
            "--format=json",
        ]
        cp = run(cmd, check=False)
        if cp.returncode != 0:
            err = (cp.stderr or cp.stdout).strip() or f"gcloud logging read failed for day {day}"
            raise SystemExit(err)
        entries = json.loads(cp.stdout or "[]")
        lines: list[str] = []
        for entry in entries:
            payload = entry.get("textPayload")
            if not payload:
                continue
            lines.append(f'{entry.get("timestamp", "").replace("T", " ").replace("Z", "") } {payload}'.strip())
        _write_day_cache(
            raw_cloud_days,
            day,
            entries=entries,
            lines=lines,
            meta={
                "day": day,
                "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
                "request_signature": request_signature,
                "query": query,
                "line_count": len(lines),
                "entry_count": len(entries),
                "day_start": day_start,
                "day_end": day_end,
                "per_day_limit": per_day_limit,
            },
        )
        all_lines.extend(lines)
        sources.append({"source": "cloud-day-fetch", "line_count": str(len(lines)), "detail": day})
        queries.append(query)

    query_bundle = "\n\n--- DAY QUERY ---\n\n".join(q for q in queries if q)
    return all_lines, sources, query_bundle


def fetch_logs(namespace: str, pod: str, window: str, previous: bool) -> tuple[str, str | None]:
    cmd = ["kubectl", "logs", pod, "-n", namespace, f"--since={kubectl_since_value(window)}"]
    if previous:
        cmd.append("--previous")
    cp = run(cmd, check=False)
    if cp.returncode != 0:
        err = (cp.stderr or cp.stdout).strip() or f"kubectl logs failed for pod {pod}"
        return "", err
    return cp.stdout, None


def parse_window_to_timedelta(window: str) -> dt.timedelta | None:
    m = re.fullmatch(r"(\d+)([smhd])", window)
    if not m:
        return None
    value = int(m.group(1))
    unit = m.group(2)
    factors = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    return dt.timedelta(seconds=value * factors[unit])


def parse_timestamp(line: str) -> dt.datetime | None:
    m = TS_RE.match(line)
    if not m:
        return None
    return dt.datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S")


def read_text_if_exists(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text()


def parse_iso_utc(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def load_cache_metadata(raw_dir: Path) -> dict[str, Any] | None:
    path = raw_dir / "fetch-metadata.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def cache_request_signature(*, source_mode: str, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source_mode": source_mode,
        "window": args.window,
        "namespace": args.namespace,
        "selector": args.selector,
        "pod": args.pod,
        "project_id": args.project_id,
        "cluster_name": args.cluster_name,
        "container_name": args.container_name,
        "cloud_limit": args.cloud_limit if source_mode == "cloud" else None,
        "include_previous": args.include_previous if source_mode == "pod" else None,
        "feature_route_schema_version": FEATURE_ROUTE_SCHEMA_VERSION,
    }


def maybe_load_cached_raw(*, out: dict[str, Path], signature: dict[str, Any], cache_max_age: str, use_cache: bool) -> tuple[list[str] | None, list[dict[str, str]] | None, str | None, dict[str, Any] | None]:
    if not use_cache:
        return None, None, None, None
    if signature.get("source_mode") == "cloud":
        # Cloud mode now uses day-by-day cache files instead of a coarse full-window cache.
        return None, None, None, load_cache_metadata(out["raw"])
    td = parse_window_to_timedelta(cache_max_age)
    if td is None:
        raise SystemExit(f"Unsupported cache age format: {cache_max_age}")
    metadata = load_cache_metadata(out["raw"])
    if not metadata:
        return None, None, None, None
    if metadata.get("request_signature") != signature:
        return None, None, None, metadata
    fetched_at = metadata.get("fetched_at")
    if not fetched_at:
        return None, None, None, metadata
    age = dt.datetime.now(dt.timezone.utc) - parse_iso_utc(fetched_at)
    if age > td:
        return None, None, None, metadata
    all_lines_text = read_text_if_exists(out["raw"] / "all-log-lines.txt")
    sources_path = out["raw"] / "log-sources.tsv"
    if all_lines_text is None or not sources_path.exists():
        return None, None, None, metadata
    rows: list[dict[str, str]] = []
    with sources_path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = [{k: (v or "") for k, v in row.items()} for row in reader]
    source_query = read_text_if_exists(out["raw"] / "cloud-logging-query.txt")
    lines = [line for line in all_lines_text.splitlines() if line.strip()]
    return lines, rows, source_query.strip() if source_query else None, metadata


def write_fetch_metadata(raw_dir: Path, metadata: dict[str, Any]) -> None:
    write_text(raw_dir / "fetch-metadata.json", json.dumps(metadata, indent=2) + "\n")


def strip_query(path: str) -> str:
    return path.split("?", 1)[0]


def classify_path(path: str) -> tuple[str, str]:
    base = strip_query(path)

    if base.startswith("/socket.io/"):
        return "infra", "socket_polling"
    if base.startswith("/static/"):
        if base.endswith(".js"):
            return "noise", "static_js"
        if base.endswith(".css"):
            return "noise", "static_css"
        if base.endswith((".woff", ".woff2", ".ttf", ".otf", ".eot")):
            return "noise", "static_font"
        if base.endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp", ".avif")):
            return "noise", "static_image"
        return "noise", "static_other"
    if base in {"/", "/health", "/ready", "/metrics"}:
        return "noise", "root_or_probe"
    if base in {"/authorize", "/oauth2callback"}:
        return "noise", "auth"

    for feature, prefixes in FEATURE_ROUTE_PREFIXES.items():
        if any(base.startswith(prefix) for prefix in prefixes):
            return "signal", feature

    return "other", "other"


def extract_http_rows(lines: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in lines:
        m = HTTP_RE.search(line)
        if not m:
            continue
        path = m.group("path")
        layer, feature = classify_path(path)
        rows.append(
            {
                "raw_line": line,
                "timestamp": parse_timestamp(line).isoformat(sep=" ") if parse_timestamp(line) else "",
                "method": m.group("method"),
                "path": path,
                "path_no_query": strip_query(path),
                "status": int(m.group("status")),
                "layer": layer,
                "feature": feature,
            }
        )
    return rows


def extract_ws_users(lines: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in lines:
        if "joined room user:" not in line:
            continue
        m = WS_USER_RE.search(line)
        if not m:
            continue
        rows.append(
            {
                "timestamp": parse_timestamp(line).isoformat(sep=" ") if parse_timestamp(line) else "",
                "user": m.group("user"),
                "raw_line": line,
            }
        )
    return rows


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    *,
    namespace: str,
    selector: str,
    window: str,
    requested_start: str,
    requested_end: str,
    pods: list[str],
    source_mode: str,
    source_query: str | None,
    all_lines: list[str],
    http_rows: list[dict[str, Any]],
    ws_rows: list[dict[str, str]],
) -> dict[str, Any]:
    timestamps = [ts for line in all_lines if (ts := parse_timestamp(line)) is not None]
    requested = parse_window_to_timedelta(window)
    coverage_start = min(timestamps).isoformat(sep=" ") if timestamps else None
    coverage_end = max(timestamps).isoformat(sep=" ") if timestamps else None
    actual = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else None
    coverage_warning = None
    if requested and actual and actual < requested * 0.9:
        coverage_warning = (
            f"Requested {window}, but observed timestamp coverage is only {actual}. "
            "Pod/container logs likely do not retain the full requested window."
        )
    elif requested and not actual:
        coverage_warning = "Could not determine timestamp coverage from log lines."

    feature_counts = collections.Counter()
    feature_routes: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    feature_daily: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    layer_counts = collections.Counter()
    path_counts = collections.Counter()
    daily_http_counts = collections.Counter()
    dashboard_ws_load_count = 0
    dashboard_ws_load_daily = collections.Counter()
    dashboard_ws_load_users = collections.Counter()
    for row in http_rows:
        layer_counts[row["layer"]] += 1
        path_counts[row["path_no_query"]] += 1
        day = row["timestamp"][:10] if row.get("timestamp") else "unknown"
        daily_http_counts[day] += 1
        if row["layer"] == "signal":
            feature_counts[row["feature"]] += 1
            feature_routes[row["feature"]][row["path_no_query"]] += 1
            feature_daily[row["feature"]][day] += 1

    for row in ws_rows:
        line = row.get("raw_line", "")
        if "request_initial_data" in line or "initial_data_requested" in line:
            dashboard_ws_load_count += 1
            day = row["timestamp"][:10] if row.get("timestamp") else "unknown"
            dashboard_ws_load_daily[day] += 1
            dashboard_ws_load_users[row.get("user") or "unknown"] += 1

    user_counts = collections.Counter(row["user"] for row in ws_rows)

    features: list[dict[str, Any]] = []
    for feature in sorted(EXPECTED_FEATURES, key=lambda name: (-feature_counts.get(name, 0), name)):
        top_routes = [
            {"path": path, "count": c}
            for path, c in feature_routes[feature].most_common(10)
        ]
        features.append(
            {
                "feature": feature,
                "meaningful_request_count": feature_counts.get(feature, 0),
                "top_routes": top_routes,
            }
        )

    requested_days = [day for day, _, _ in iter_day_ranges(requested_start, requested_end)]

    return {
        "metadata": {
            "namespace": namespace,
            "selector": selector,
            "requested_window": window,
            "requested_start": requested_start,
            "requested_end": requested_end,
            "requested_days": requested_days,
            "pods": pods,
            "log_line_count": len(all_lines),
            "coverage_start": coverage_start,
            "coverage_end": coverage_end,
            "coverage_warning": coverage_warning,
            "source": "kubernetes pod logs via kubectl logs" if source_mode == "pod" else "cloud logging via gcloud logging read (adoption-focused filter)",
            "source_mode": source_mode,
            "source_query": source_query,
            "aggregated_hosts": [
                "daily-workflow-helper.smec.app",
                "daily-workflow-helper.prod.devsupport.smec.services",
                "smexus.smec.app",
            ],
            "not_source": "nginx access logs",
        },
        "counts": {
            "http_request_lines": len(http_rows),
            "ws_connect_lines": len(ws_rows),
            "unique_ws_users": len(user_counts),
            "dashboard_ws_load_events": dashboard_ws_load_count,
            "layer_counts": dict(layer_counts),
        },
        "top_ws_users": [
            {"user": user, "session_count": count}
            for user, count in user_counts.most_common(25)
        ],
        "features": features,
        "top_paths": [
            {"path": path, "count": count}
            for path, count in path_counts.most_common(50)
        ],
        "daily_http_counts": [
            {"day": day, "count": daily_http_counts.get(day, 0)}
            for day in requested_days
        ],
        "daily_dashboard_ws_load_counts": [
            {"day": day, "count": dashboard_ws_load_daily.get(day, 0)}
            for day in requested_days
        ],
        "dashboard_ws_load_users": [
            {"user": user, "count": count}
            for user, count in dashboard_ws_load_users.most_common(25)
        ],
        "daily_feature_counts": {
            feature: [
                {"day": day, "count": feature_daily[feature].get(day, 0)}
                for day in requested_days
            ]
            for feature in EXPECTED_FEATURES
        },
    }


def summary_markdown(summary: dict[str, Any]) -> str:
    md = []
    meta = summary["metadata"]
    counts = summary["counts"]
    md.append("# daily-workflow-helper adoption summary\n")
    md.append("## Source\n")
    md.append(f"- source: {meta['source']}\n")
    md.append(f"- not source: {meta['not_source']}\n")
    md.append(f"- namespace: `{meta['namespace']}`\n")
    md.append(f"- selector: `{meta['selector']}`\n")
    md.append(f"- requested window: `{meta['requested_window']}`\n")
    md.append(f"- pods: {', '.join(f'`{p}`' for p in meta['pods'])}\n")
    md.append(f"- aggregated hosts: {', '.join(f'`{h}`' for h in meta.get('aggregated_hosts', []))}\n")
    if meta["coverage_start"] and meta["coverage_end"]:
        md.append(f"- observed coverage: `{meta['coverage_start']}` → `{meta['coverage_end']}`\n")
    if meta["coverage_warning"]:
        md.append(f"- warning: {meta['coverage_warning']}\n")

    md.append("\n## Noise vs signal\n")
    md.append(f"- http request lines: {counts['http_request_lines']}\n")
    md.append(f"- ws connect lines: {counts['ws_connect_lines']}\n")
    md.append(f"- unique ws users: {counts['unique_ws_users']}\n")
    for layer, value in sorted(counts["layer_counts"].items()):
        md.append(f"- {layer}: {value}\n")

    md.append("\n## Feature usage (noise-reduced meaningful requests)\n")
    if not summary["features"]:
        md.append("- no feature signal found in current log window\n")
    else:
        for feature in summary["features"]:
            md.append(f"### {feature['feature']}\n")
            md.append(f"- meaningful requests: {feature['meaningful_request_count']}\n")
            for route in feature["top_routes"][:5]:
                md.append(f"  - `{route['path']}`: {route['count']}\n")

    md.append("\n## Top websocket users\n")
    for item in summary["top_ws_users"][:10]:
        md.append(f"- `{item['user']}`: {item['session_count']}\n")

    md.append("\n## Caveat\n")
    md.append(
        "- Per-feature unique-user adoption is not derivable from the current log schema alone; "
        "the logs expose websocket users globally, but do not reliably attach each HTTP feature action to a user identity.\n"
    )
    return "".join(md)


def fmt_int(value: int) -> str:
    return f"{value:,}"


def format_day_label(day: str) -> str:
    try:
        dt_obj = dt.datetime.strptime(day, "%Y-%m-%d")
    except ValueError:
        return day
    dow = dt_obj.strftime("%a")[:2]
    return f"{day} ({dow})"


def bar(width_pct: float, label: str, value: str, *, tone: str = "blue") -> str:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    return (
        f'<div class="bar-row">'
        f'<div class="bar-meta"><span>{safe_label}</span><strong>{safe_value}</strong></div>'
        f'<div class="bar-track"><div class="bar-fill {tone}" style="width:{max(0.0, min(100.0, width_pct)):.2f}%"></div></div>'
        f'</div>'
    )


def generate_html_report(summary: dict[str, Any]) -> str:
    meta = summary["metadata"]
    counts = summary["counts"]
    layer_counts = counts.get("layer_counts", {})
    http_total = counts.get("http_request_lines", 0)
    ws_total = counts.get("ws_connect_lines", 0)
    unique_users = counts.get("unique_ws_users", 0)
    signal = layer_counts.get("signal", 0)
    noise = layer_counts.get("noise", 0)
    infra = layer_counts.get("infra", 0)
    other = layer_counts.get("other", 0)

    denom = max(http_total, 1)
    feature_max = max((f["meaningful_request_count"] for f in summary["features"]), default=1)
    user_max = max((u["session_count"] for u in summary["top_ws_users"]), default=1)

    warning_html = ""
    if meta.get("coverage_warning"):
        warning_html = (
            '<div class="warning">'
            '<div class="warning-icon">⚠</div>'
            f'<div><strong>Coverage warning.</strong> {html.escape(meta["coverage_warning"])}</div>'
            '</div>'
        )

    layer_bars = "".join([
        bar(100 * signal / denom, "signal", fmt_int(signal), tone="green"),
        bar(100 * noise / denom, "noise", fmt_int(noise), tone="amber"),
        bar(100 * infra / denom, "infra", fmt_int(infra), tone="violet"),
        bar(100 * other / denom, "other", fmt_int(other), tone="slate"),
    ])

    feature_cards = "".join(
        (
            '<div class="feature-card">'
            f'<div class="feature-head"><h3>{html.escape(feature["feature"])}</h3><span>{fmt_int(feature["meaningful_request_count"])} req</span></div>'
            f'{bar(100 * feature["meaningful_request_count"] / feature_max, "relative usage", fmt_int(feature["meaningful_request_count"]), tone="green")}'
            '<table class="mini-table"><thead><tr><th>Top route</th><th>Count</th></tr></thead><tbody>'
            + "".join(
                f'<tr><td><code>{html.escape(route["path"])}</code></td><td>{fmt_int(route["count"])}</td></tr>'
                for route in feature["top_routes"][:5]
            )
            + '</tbody></table></div>'
        )
        for feature in summary["features"]
    ) or '<div class="empty">No feature signal found in this log window.</div>'

    user_bars = "".join(
        bar(100 * item["session_count"] / user_max, item["user"], fmt_int(item["session_count"]), tone="blue")
        for item in summary["top_ws_users"][:10]
    ) or '<div class="empty">No websocket user data found.</div>'

    top_paths_rows = "".join(
        f'<tr><td><code>{html.escape(item["path"])}</code></td><td>{fmt_int(item["count"])}</td></tr>'
        for item in summary["top_paths"][:15]
    )

    daily_http = summary.get("daily_http_counts", [])
    daily_http_max = max(1, max((item["count"] for item in daily_http), default=0))
    daily_http_rows = "".join(
        f'<tr><td>{html.escape(format_day_label(item["day"]))}</td><td>{fmt_int(item["count"])}</td><td class="bar-cell"><div class="bar-track"><div class="bar-fill blue" style="width:{100 * item["count"] / daily_http_max:.2f}%"></div></div></td></tr>'
        for item in daily_http
    ) or '<tr><td colspan="3" class="empty">No daily call data found.</td></tr>'

    daily_feature_counts = summary.get("daily_feature_counts", {})
    feature_names = sorted(daily_feature_counts)
    all_days = summary.get("metadata", {}).get("requested_days", []) or sorted({item["day"] for rows in daily_feature_counts.values() for item in rows})
    feature_maps = {
        feature: {item["day"]: item["count"] for item in rows}
        for feature, rows in daily_feature_counts.items()
    }
    feature_matrix_max = max(
        1,
        max((item["count"] for rows in daily_feature_counts.values() for item in rows), default=0),
    )
    feature_day_header = "".join(f'<th>{html.escape(name)}</th>' for name in feature_names)
    feature_day_rows = "".join(
        '<tr>'
        f'<td>{html.escape(format_day_label(day))}</td>'
        + ''.join(
            (
                f'<td class="feature-bar-cell">'
                f'<div class="feature-bar-wrap">'
                f'<span class="feature-bar-value">{fmt_int(count)}</span>'
                f'<div class="bar-track feature-bar-track"><div class="bar-fill green" style="width:{100 * count / feature_matrix_max:.2f}%"></div></div>'
                f'</div>'
                f'</td>'
            )
            for feature in feature_names
            for count in [feature_maps.get(feature, {}).get(day, 0)]
        )
        + '</tr>'
        for day in all_days
    ) or '<tr><td colspan="99" class="empty">No per-feature daily data found.</td></tr>'

    observed = ""
    if meta.get("coverage_start") and meta.get("coverage_end"):
        observed = f'{html.escape(meta["coverage_start"])} → {html.escape(meta["coverage_end"])}'

    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>daily-workflow-helper adoption report</title>
  <style>
    :root {{
      --bg:#0b1020; --panel:#121933; --panel2:#0f1530; --text:#edf2ff; --muted:#a5b4d4;
      --border:#263158; --blue:#5ab0ff; --green:#4ade80; --amber:#f59e0b; --violet:#a78bfa; --slate:#94a3b8;
      --shadow:0 10px 30px rgba(0,0,0,.28);
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:linear-gradient(180deg,#0a1022,#111936); color:var(--text); }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:32px 24px 56px; }}
    .hero {{ display:flex; justify-content:space-between; gap:24px; align-items:flex-end; margin-bottom:22px; }}
    h1 {{ margin:0; font-size:32px; line-height:1.1; }}
    .sub {{ color:var(--muted); margin-top:8px; }}
    .pillbox {{ display:flex; gap:10px; flex-wrap:wrap; }}
    .pill {{ border:1px solid var(--border); background:rgba(255,255,255,.03); color:var(--muted); border-radius:999px; padding:8px 12px; font-size:13px; }}
    .warning {{ display:flex; gap:12px; align-items:flex-start; background:rgba(245,158,11,.12); border:1px solid rgba(245,158,11,.35); color:#fde7b2; padding:14px 16px; border-radius:14px; margin:18px 0 24px; }}
    .warning-icon {{ font-size:18px; line-height:1; }}
    .grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:16px; margin-bottom:24px; }}
    .card {{ background:linear-gradient(180deg,rgba(255,255,255,.03),rgba(255,255,255,.02)); border:1px solid var(--border); border-radius:18px; padding:18px; box-shadow:var(--shadow); }}
    .metric-label {{ color:var(--muted); font-size:13px; margin-bottom:8px; }}
    .metric-value {{ font-size:30px; font-weight:700; letter-spacing:-.02em; }}
    .metric-foot {{ color:var(--muted); font-size:12px; margin-top:6px; }}
    .section {{ display:grid; grid-template-columns:1.1fr .9fr; gap:16px; margin-bottom:16px; }}
    .section-single {{ margin-bottom:16px; }}
    h2 {{ margin:0 0 14px; font-size:18px; }}
    .bar-row {{ margin:0 0 14px; }}
    .bar-meta {{ display:flex; justify-content:space-between; gap:12px; margin-bottom:7px; font-size:14px; color:var(--muted); }}
    .bar-meta strong {{ color:var(--text); font-weight:600; }}
    .bar-track {{ height:12px; border-radius:999px; background:#1b2447; overflow:hidden; border:1px solid rgba(255,255,255,.04); }}
    .bar-fill {{ height:100%; border-radius:999px; }}
    .blue {{ background:linear-gradient(90deg,#3b82f6,#5ab0ff); }}
    .green {{ background:linear-gradient(90deg,#22c55e,#4ade80); }}
    .amber {{ background:linear-gradient(90deg,#f59e0b,#fbbf24); }}
    .violet {{ background:linear-gradient(90deg,#8b5cf6,#a78bfa); }}
    .slate {{ background:linear-gradient(90deg,#64748b,#94a3b8); }}
    .feature-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }}
    .feature-card {{ background:linear-gradient(180deg,#10172f,#0d1430); border:1px solid var(--border); border-radius:16px; padding:16px; }}
    .feature-head {{ display:flex; justify-content:space-between; align-items:baseline; gap:16px; margin-bottom:12px; }}
    .feature-head h3 {{ margin:0; text-transform:capitalize; font-size:17px; }}
    .feature-head span {{ color:var(--muted); font-size:13px; }}
    table {{ width:100%; border-collapse:collapse; }}
    .mini-table th, .mini-table td, .data-table th, .data-table td {{ padding:10px 10px; text-align:left; border-top:1px solid rgba(255,255,255,.06); vertical-align:top; }}
    .bar-cell {{ min-width:220px; }}
    .feature-bar-cell {{ min-width:150px; }}
    .feature-bar-wrap {{ display:flex; align-items:center; gap:8px; }}
    .feature-bar-value {{ min-width:32px; text-align:right; color:var(--muted); font-variant-numeric:tabular-nums; }}
    .feature-bar-track {{ min-width:90px; flex:1; }}
    .table-wrap {{ overflow:auto; }}
    th {{ color:var(--muted); font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }}
    td {{ font-size:14px; }}
    tr:hover td {{ background:rgba(255,255,255,.02); }}
    code {{ color:#d8e4ff; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; word-break:break-all; }}
    .footer-note {{ color:var(--muted); font-size:13px; line-height:1.5; }}
    .empty {{ color:var(--muted); padding:8px 0; }}
    @media (max-width: 980px) {{ .grid, .section, .feature-grid {{ grid-template-columns:1fr; }} .hero {{ flex-direction:column; align-items:flex-start; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div>
        <h1>daily-workflow-helper adoption</h1>
        <div class="sub">Noise-reduced view from workload logs, aggregated across all configured hosts.</div>
      </div>
      <div class="pillbox">
        <div class="pill">window: {html.escape(meta['requested_window'])}</div>
        <div class="pill">namespace: {html.escape(meta['namespace'])}</div>
        <div class="pill">pods: {len(meta['pods'])}</div>
        <div class="pill">hosts aggregated: {len(meta.get('aggregated_hosts', []))}</div>
      </div>
    </div>

    {warning_html}

    <div class="grid">
      <div class="card"><div class="metric-label">Unique websocket users</div><div class="metric-value">{fmt_int(unique_users)}</div><div class="metric-foot">global active users seen in logs</div></div>
      <div class="card"><div class="metric-label">Websocket connects</div><div class="metric-value">{fmt_int(ws_total)}</div><div class="metric-foot">session-ish activity proxy</div></div>
      <div class="card"><div class="metric-label">Meaningful feature requests</div><div class="metric-value">{fmt_int(signal)}</div><div class="metric-foot">after filtering noise / infra</div></div>
      <div class="card"><div class="metric-label">Observed coverage</div><div class="metric-value" style="font-size:18px">{html.escape(observed or 'unknown')}</div><div class="metric-foot">source: kubectl pod logs</div></div>
    </div>

    <div class="section">
      <div class="card">
        <h2>Noise vs signal</h2>
        {layer_bars}
      </div>
      <div class="card">
        <h2>Top websocket users</h2>
        {user_bars}
      </div>
    </div>

    <div class="section-single card">
      <h2>Feature usage</h2>
      <div class="feature-grid">
        {feature_cards}
      </div>
    </div>

    <div class="section-single card">
      <h2>Daily call statistics</h2>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Day</th><th>HTTP calls</th><th>Relative volume</th></tr></thead>
          <tbody>{daily_http_rows}</tbody>
        </table>
      </div>
    </div>

    <div class="section-single card">
      <h2>Per-feature calls per day</h2>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Day</th>{feature_day_header}</tr></thead>
          <tbody>{feature_day_rows}</tbody>
        </table>
      </div>
    </div>

    <div class="section-single card">
      <h2>Top raw paths</h2>
      <table class="data-table">
        <thead><tr><th>Path</th><th>Count</th></tr></thead>
        <tbody>{top_paths_rows}</tbody>
      </table>
    </div>

    <div class="section-single card footer-note">
      <strong>Caveat.</strong>
      Per-feature unique-user adoption is not derivable from the current log schema alone.
      The current HTML report is route-based for feature activity and websocket-based for global active users.
      It aggregates traffic reaching the same workload via <code>daily-workflow-helper.smec.app</code>, <code>daily-workflow-helper.prod.devsupport.smec.services</code>, and <code>smexus.smec.app</code>.
      The root path <code>/</code> is intentionally excluded because it is dominated by probe/login landing traffic and would distort the counts.
      It does <em>not</em> prove which exact user used which exact feature.
    </div>
  </div>
</body>
</html>
'''


def main() -> int:
    args = parse_args()
    out = ensure_dirs(Path(args.output_dir))
    source_mode = choose_source(args.source, args.window)
    source_query: str | None = None
    requested_start, requested_end = window_bounds(args.window)
    request_signature = cache_request_signature(source_mode=source_mode, args=args)

    all_lines: list[str] = []
    sources: list[dict[str, str]] = []
    pods: list[str] = []
    cached_lines, cached_sources, cached_query, cache_meta = maybe_load_cached_raw(
        out=out,
        signature=request_signature,
        cache_max_age=args.cache_max_age,
        use_cache=args.use_cache,
    )
    cache_hit = cached_lines is not None and cached_sources is not None

    if cache_hit:
        all_lines = cached_lines or []
        sources = cached_sources or []
        source_query = cached_query
    elif source_mode == "cloud":
        all_lines, sources, source_query = fetch_cloud_logs_day_by_day(
            raw_cloud_days=out["raw_cloud_days"],
            project_id=args.project_id,
            cluster_name=args.cluster_name,
            namespace=args.namespace,
            container_name=args.container_name,
            selector=args.selector,
            window=args.window,
            limit=args.cloud_limit,
            cache_max_age=args.cache_max_age,
            use_cache=args.use_cache,
            request_signature=request_signature,
        )
    else:
        pods = list_pods(args.namespace, args.selector, args.pod)
        errors: list[str] = []
        for pod in pods:
            current, current_err = fetch_logs(args.namespace, pod, args.window, previous=False)
            if current:
                lines = [line for line in current.splitlines() if line.strip()]
                all_lines.extend(lines)
                sources.append({"source": "pod-current", "line_count": str(len(lines)), "detail": pod})
            elif current_err:
                errors.append(f"{pod} current: {current_err}")
            if args.include_previous:
                previous, previous_err = fetch_logs(args.namespace, pod, args.window, previous=True)
                if previous:
                    lines = [line for line in previous.splitlines() if line.strip()]
                    all_lines.extend(lines)
                    sources.append({"source": "pod-previous", "line_count": str(len(lines)), "detail": pod})
                elif previous_err:
                    errors.append(f"{pod} previous: {previous_err}")
        if not all_lines:
            detail = "\n".join(errors[:10]) if errors else "no kubectl log output returned"
            raise SystemExit(f"No log lines collected. Details:\n{detail}")

    # De-duplicate exact lines after stitching.
    all_lines = sorted(set(all_lines))

    http_rows = extract_http_rows(all_lines)
    ws_rows = extract_ws_users(all_lines)

    # Raw outputs
    write_text(out["raw"] / "all-log-lines.txt", "\n".join(all_lines) + "\n")
    write_tsv(out["raw"] / "log-sources.tsv", sources, ["source", "line_count", "detail"])
    if source_query:
        write_text(out["raw"] / "cloud-logging-query.txt", source_query + "\n")
    write_fetch_metadata(
        out["raw"],
        {
            "fetched_at": (cache_meta or {}).get("fetched_at") if cache_hit and cache_meta else dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "request_signature": request_signature,
            "cache_hit": cache_hit,
            "source_mode": source_mode,
        },
    )
    write_text(
        out["raw_http"] / "http-request-lines.txt",
        "\n".join(row["raw_line"] for row in http_rows) + ("\n" if http_rows else ""),
    )
    write_tsv(
        out["raw_http"] / "http-requests.tsv",
        [{k: v for k, v in row.items() if k != "raw_line"} for row in http_rows],
        ["timestamp", "method", "path", "path_no_query", "status", "layer", "feature"],
    )
    write_text(
        out["raw"] / "ws-connect-lines.txt",
        "\n".join(row["raw_line"] for row in ws_rows) + ("\n" if ws_rows else ""),
    )
    write_tsv(
        out["raw"] / "ws-users.tsv",
        [{k: v for k, v in row.items() if k != "raw_line"} for row in ws_rows],
        ["timestamp", "user"],
    )

    # Consolidated outputs
    path_counts = collections.Counter(row["path_no_query"] for row in http_rows)
    path_rows = [
        {"count": count, "path": path}
        for path, count in path_counts.most_common()
    ]
    write_tsv(out["consolidated"] / "http-path-summary.tsv", path_rows, ["count", "path"])

    bucket_counts = collections.Counter(row["feature"] if row["layer"] == "noise" else row["layer"] + ":" + row["feature"] for row in http_rows)
    bucket_rows = [
        {"count": count, "bucket": bucket}
        for bucket, count in bucket_counts.most_common()
    ]
    write_tsv(out["consolidated"] / "http-bucket-summary.tsv", bucket_rows, ["count", "bucket"])

    summary = build_summary(
        namespace=args.namespace,
        selector=args.selector,
        window=args.window,
        requested_start=requested_start,
        requested_end=requested_end,
        pods=pods,
        source_mode=source_mode,
        source_query=source_query,
        all_lines=all_lines,
        http_rows=http_rows,
        ws_rows=ws_rows,
    )
    write_text(out["consolidated"] / "adoption-summary.json", json.dumps(summary, indent=2) + "\n")
    write_text(out["consolidated"] / "summary.md", summary_markdown(summary))
    write_text(out["consolidated"] / "report.html", generate_html_report(summary))

    print(f"Wrote outputs under {args.output_dir}")
    if cache_hit:
        print("Reused recent cached raw data", file=sys.stderr)
    if summary["metadata"].get("coverage_warning"):
        print(f"WARNING: {summary['metadata']['coverage_warning']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
