"""CLI bridge to expose ops-resolver Python tools to pi-coding-agent skills.

Pi skills are documentation/instructions + optional helper scripts.
This bridge is the single execution entry point that calls the existing tool
functions (the same ones used by the ops-resolver ReAct loop).

Run via uv for correct deps:
  uv run python src/pi_skill_bridge.py --help
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_gcloud_log_agent_filter import gcloud_logging_read_command
from tool_gcp_error_reporting import ServiceFilter as ErrorReportingServiceFilter
from tool_gcp_error_reporting import list_events as gcp_error_reporting_list_events
from tool_gcp_error_reporting import list_group_stats as gcp_error_reporting_list_group_stats
from tool_gcp_error_reporting import summarize_markdown as gcp_error_reporting_summarize_markdown
from tool_gcp_error_reporting import summarize_markdown_with_raw as gcp_error_reporting_summarize_markdown_with_raw
from tool_gitsearch import gitsearch_query_json
from tool_gitlab_multi_repo_search_glab import gitlab_multi_repo_search_glab_json
from tool_opsgenie import (
    opsgenie_fetch_alerts,
    opsgenie_fetch_alerts_tool,
    opsgenie_fetch_single_alert_tool,
    opsgenie_update_alert_tool,
)
from tool_shell import kubectl_shell


_BUNDLE_BASE_DIRNAME = "pi-skill-bridge"


def _safe_slug(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in (s or "")).strip("-") or "cmd"


def _bundle_base_dir() -> Path:
    return Path(tempfile.gettempdir()) / _BUNDLE_BASE_DIRNAME


def _make_bundle_dir(*, cmd_label: str) -> Path:
    base = _bundle_base_dir()
    base.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    prefix = f"{ts}-{_safe_slug(cmd_label)}-"
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))


def _write_text_0600(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except Exception:
        # Best-effort (e.g. Windows / some FS semantics). Not critical.
        pass


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)


def _maybe_json_loads(text: str) -> Any | None:
    try:
        return json.loads(text)
    except Exception:
        return None


def _save_raw_bundle_best_effort(
    *,
    cmd_label: str,
    argv_list: list[str],
    stdout_text: str,
    stdout_suffix: str,
    raw_obj: Any | None,
) -> None:
    """Persist the command output + raw API payload to a temp bundle directory.

    Default-on behavior: intended to keep stdout stable (JSON/markdown), while still giving the
    agent/operator a reliable path to inspect the full raw payload without bypassing the bridge.

    - Writes to $TMPDIR/pi-skill-bridge/...
    - Emits the bundle path on stderr as: `pi-skill-bridge: raw_bundle=...`
    """

    try:
        bundle_dir = _make_bundle_dir(cmd_label=cmd_label)

        stdout_name = f"stdout.{stdout_suffix.lstrip('.')}"
        _write_text_0600(bundle_dir / stdout_name, stdout_text)

        raw = raw_obj
        if raw is None and stdout_suffix.lstrip(".") == "json":
            raw = _maybe_json_loads(stdout_text)

        if raw is not None:
            _write_text_0600(bundle_dir / "raw.json", _json_dumps(raw))

        meta = {
            "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "cwd": os.getcwd(),
            "cmd_label": cmd_label,
            "argv": argv_list,
            "stdout_file": stdout_name,
            "has_raw": raw is not None,
        }
        _write_text_0600(bundle_dir / "meta.json", _json_dumps(meta))

        print(f"pi-skill-bridge: raw_bundle={bundle_dir}", file=sys.stderr)

    except Exception as exc:  # noqa: BLE001
        # Never fail the command due to debug persistence.
        print(f"pi-skill-bridge: warning: failed to persist raw bundle: {exc}", file=sys.stderr)


def _normalize_opsgenie_alert(alert: dict[str, Any]) -> dict[str, Any]:
    details = alert.get("details") or {}
    if not isinstance(details, dict):
        details = {"value": details}

    # Keep the schema stable and small; preserve the most useful fields for downstream processing.
    return {
        "id": alert.get("id"),
        "tiny_id": alert.get("tiny_id"),
        "message": alert.get("message"),
        "status": alert.get("status"),
        "priority": alert.get("priority"),
        "owner": alert.get("owner"),
        "acknowledged": alert.get("acknowledged"),
        "created_at": alert.get("created_at"),
        "created_at_string": alert.get("created_at_string"),
        "last_occurred_at": alert.get("last_occurred_at"),
        "last_occurred_at_string": alert.get("last_occurred_at_string"),
        "updated_at": alert.get("updated_at"),
        "updated_at_string": alert.get("updated_at_string"),
        "tags": alert.get("tags") or [],
        "source": alert.get("source"),
        "entity": alert.get("entity"),
        "analysis_note": details.get("analysis_note") or details.get("analysis"),
        "details": details,
        "notes": alert.get("notes") or [],
    }


def opsgenie_list_alerts(*, max_alerts: int = 10, open_only: bool = False, pretty: bool = False) -> list[dict[str, Any]]:
    """List OpsGenie alerts as Python objects.

    Python-native API (no shelling out, no JSON parsing). Suitable for repo-internal callers.
    """

    alerts = opsgenie_fetch_alerts(max_alerts=int(max_alerts))

    if open_only:
        alerts = [a for a in alerts if str(a.get("status", "")).lower() == "open"]

    if pretty:
        alerts = [_normalize_opsgenie_alert(a) for a in alerts]

    return alerts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi-skill-bridge",
        description=(
            "Bridge CLI that exposes ops-resolver tools (k8s, gcp logs, opsgenie) "
            "for use from pi-coding-agent skills."
        ),
    )

    sub = parser.add_subparsers(dest="cmd")

    # k8s
    p_k8s = sub.add_parser("k8s", help="Run allowlisted kubectl commands via tool_shell.kubectl_shell")
    p_k8s.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help=(
            "Command to run. Examples: kubectl get pods -A | kubectl logs <pod> -n <ns>. "
            "You can pass it as a single quoted string or as multiple args."
        ),
    )

    # gcp logs
    p_logs = sub.add_parser("gcp-logs", help="Fetch & AI-filter Google Cloud logs")
    p_logs.add_argument("--project-id", required=True)
    p_logs.add_argument("--query", required=True)
    p_logs.add_argument("--start", required=True, help='ISO time, e.g. "2026-01-01T00:00:00Z"')
    p_logs.add_argument("--end", required=True, help='ISO time, e.g. "2026-01-01T01:00:00Z"')
    p_logs.add_argument("--goal", required=True, help="What to look for in the logs")

    # gcp error reporting
    p_er = sub.add_parser(
        "gcp-error-reporting",
        help=(
            "Fetch Google Cloud Error Reporting groups/events via REST API (authenticated via gcloud access token). "
            "This matches the Errors UI (Error Reporting), not Cloud Logging."
        ),
    )
    er_sub = p_er.add_subparsers(dest="error_reporting_cmd")

    p_er_groups = er_sub.add_parser("groups", help="List error group stats (projects.groupStats.list)")
    p_er_groups.add_argument("--project-id", required=True)
    p_er_groups.add_argument("--period", default="PERIOD_1_DAY")
    p_er_groups.add_argument("--page-size", type=int, default=20)
    p_er_groups.add_argument("--page-token")
    p_er_groups.add_argument("--order", default="COUNT_DESC")
    p_er_groups.add_argument("--group-id", action="append", default=[], help="Filter to one or more groupIds")
    p_er_groups.add_argument("--service")
    p_er_groups.add_argument("--version")
    p_er_groups.add_argument("--resource-type")
    p_er_groups.add_argument("--location", help="Optional. e.g. global, us-central1, or '-' wildcard")
    p_er_groups.add_argument("--timeout-s", type=int, default=30)
    p_er_groups.add_argument("--format", choices=["json", "markdown"], default="json")

    p_er_events = er_sub.add_parser("events", help="List events for a groupId (projects.events.list)")
    p_er_events.add_argument("--project-id", required=True)
    p_er_events.add_argument("--group-id", required=True)
    p_er_events.add_argument("--period", default="PERIOD_1_DAY")
    p_er_events.add_argument("--page-size", type=int, default=20)
    p_er_events.add_argument("--page-token")
    p_er_events.add_argument("--service")
    p_er_events.add_argument("--version")
    p_er_events.add_argument("--resource-type")
    p_er_events.add_argument("--location", help="Optional. e.g. global, us-central1, or '-' wildcard")
    p_er_events.add_argument("--timeout-s", type=int, default=30)
    p_er_events.add_argument("--format", choices=["json"], default="json")

    p_er_summary = er_sub.add_parser("summary", help="Markdown summary: top groups + sample events")
    p_er_summary.add_argument("--project-id", required=True)
    p_er_summary.add_argument("--count-period", default="PERIOD_30_DAYS")
    p_er_summary.add_argument("--events-period", default="PERIOD_1_DAY")
    p_er_summary.add_argument("--top-n", type=int, default=10)
    p_er_summary.add_argument("--events-per-group", type=int, default=3)
    p_er_summary.add_argument("--service")
    p_er_summary.add_argument("--version")
    p_er_summary.add_argument("--resource-type")
    p_er_summary.add_argument("--location", help="Optional. e.g. global, us-central1, or '-' wildcard")

    # opsgenie
    p_og = sub.add_parser("opsgenie", help="OpsGenie alert operations")
    og_sub = p_og.add_subparsers(dest="opsgenie_cmd")

    p_og_list = og_sub.add_parser(
        "list",
        help=(
            "List OpsGenie alerts (default: raw alert detail objects as returned by tool_opsgenie). "
            "Use --pretty for a normalized, stable JSON schema."
        ),
    )
    p_og_list.add_argument("--max-alerts", type=int, default=10)
    p_og_list.add_argument(
        "--open-only",
        action="store_true",
        help="Filter results to status=open (case-insensitive).",
    )
    p_og_list.add_argument(
        "--pretty",
        action="store_true",
        help="Output normalized JSON with selected key fields + notes/details for easier processing.",
    )

    p_og_get = og_sub.add_parser("get", help="Fetch a single alert")
    p_og_get.add_argument("--alert-id", required=True)

    p_og_note = og_sub.add_parser("note", help="Add analysis note + tag alert as analysed")
    p_og_note.add_argument("--alert-id", required=True)
    p_og_note.add_argument("--note", required=True)

    # gitsearch (internal GitLab-wide search)
    p_gs = sub.add_parser(
        "gitsearch",
        help="Search across GitLab repos via internal gitsearch service (slow/heavy; throttled by default)",
    )
    p_gs.add_argument("--query", required=True, help="Search string")
    p_gs.add_argument("--timeout-s", type=int, default=240, help="HTTP timeout (service can be slow)")
    p_gs.add_argument(
        "--max-links",
        type=int,
        default=30,
        help="Max number of extracted links to include in output",
    )
    p_gs.add_argument(
        "--max-bytes",
        type=int,
        default=200_000,
        help="Max bytes to download (responses can be large)",
    )
    p_gs.add_argument(
        "--min-interval-s",
        type=int,
        default=20,
        help="Throttle: minimum seconds between calls (avoid rate limits)",
    )
    p_gs.add_argument(
        "--insecure-tls",
        action="store_true",
        help="Disable TLS verification (internal only; use if corporate certs cause issues)",
    )

    # gitlab multi-repo search via glab
    p_gms = sub.add_parser(
        "gitlab-multi-search",
        help="Search code across many GitLab projects by orchestrating `glab api` calls (bounded concurrency)",
    )
    p_gms.add_argument("--query", required=True, help="Search string")
    p_gms.add_argument(
        "--group-id",
        action="append",
        type=int,
        default=[],
        help="GitLab group id to search in (repeatable). If omitted, uses default prio group name matchers.",
    )
    p_gms.add_argument(
        "--group-match",
        action="append",
        default=[],
        help="Group name glob to include (repeatable), e.g. 'devsupport*'. If provided, overrides default prio list.",
    )
    p_gms.add_argument("--concurrency", type=int, default=4)
    p_gms.add_argument("--max-projects", type=int, default=300)
    p_gms.add_argument("--per-project-limit", type=int, default=20)
    p_gms.add_argument("--timeout-s", type=int, default=40)
    p_gms.add_argument("--max-retries", type=int, default=3)
    p_gms.add_argument("--base-backoff-s", type=float, default=2.0)
    p_gms.add_argument(
        "--include-subgroups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include subgroup projects when listing group projects",
    )
    p_gms.add_argument(
        "--include-archived",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include archived projects (default: false)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    argv_list = list(argv) if argv is not None else sys.argv[1:]

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse uses SystemExit(2) on parse errors and SystemExit(0) for --help
        code = exc.code if isinstance(exc.code, int) else 2
        return int(code)

    if args.cmd is None:
        # No subcommand -> show help
        parser.print_help(sys.stderr)
        return 2

    try:
        if args.cmd == "k8s":
            parts = list(args.command or [])
            if not parts:
                print("Error: k8s requires a command", file=sys.stderr)
                return 2
            command = " ".join(parts).strip()
            out = kubectl_shell(command)
            _save_raw_bundle_best_effort(
                cmd_label="k8s",
                argv_list=argv_list,
                stdout_text=str(out),
                stdout_suffix="txt",
                raw_obj=None,
            )
            print(out)
            return 0

        if args.cmd == "gcp-logs":
            out = gcloud_logging_read_command(
                project_id=args.project_id,
                query=args.query,
                start_time=args.start,
                end_time=args.end,
                ai_analyse_for_goal=args.goal,
            )
            _save_raw_bundle_best_effort(
                cmd_label="gcp-logs",
                argv_list=argv_list,
                stdout_text=str(out),
                stdout_suffix="md",
                raw_obj=None,
            )
            print(out)
            return 0

        if args.cmd == "gcp-error-reporting":
            if args.error_reporting_cmd is None:
                parser.parse_args(["gcp-error-reporting", "--help"])
                return 2

            sf = ErrorReportingServiceFilter(
                service=getattr(args, "service", None),
                version=getattr(args, "version", None),
                resource_type=getattr(args, "resource_type", None),
            )
            # Avoid sending an empty filter object; keep behavior identical to "no filter".
            service_filter = sf if any([sf.service, sf.version, sf.resource_type]) else None

            if args.error_reporting_cmd == "groups":
                out = gcp_error_reporting_list_group_stats(
                    project_id=str(args.project_id),
                    period=str(args.period),
                    page_size=int(args.page_size),
                    order=str(args.order),
                    page_token=str(args.page_token) if getattr(args, "page_token", None) else None,
                    group_ids=[str(x) for x in (args.group_id or [])] or None,
                    service_filter=service_filter,
                    location=str(args.location) if getattr(args, "location", None) else None,
                    timeout_s=int(args.timeout_s),
                )

                if getattr(args, "format", "json") == "markdown":
                    # Simple markdown view: show top 20 groups in count-desc order.
                    # (For richer output use: summary)
                    stats = out.get("errorGroupStats") or []
                    # Best-effort sort by count
                    def _count(x: Any) -> int:
                        try:
                            return int((x or {}).get("count") or 0)
                        except Exception:
                            return 0

                    stats = sorted([s for s in stats if isinstance(s, dict)], key=_count, reverse=True)

                    lines: list[str] = []
                    lines.append(f"## Error Reporting groups — `{args.project_id}`")
                    lines.append(f"period={args.period} order={args.order} pageSize={args.page_size}")
                    lines.append("")
                    lines.append("| groupId | status | count | lastSeen | representative (first line) |")
                    lines.append("|---|---:|---:|---|---|")
                    for s in stats:
                        g = s.get("group") or {}
                        rep = s.get("representative") or {}
                        gid = g.get("groupId") or "-"
                        status = g.get("resolutionStatus") or "-"
                        cnt = s.get("count") or "0"
                        last = s.get("lastSeenTime") or "-"
                        msg = str(rep.get("message") or "").split("\n", 1)[0].replace("|", "\\|")
                        lines.append(f"| `{gid}` | {status} | {cnt} | {last} | {msg[:160]} |")
                    md = "\n".join(lines)
                    _save_raw_bundle_best_effort(
                        cmd_label="gcp-error-reporting-groups",
                        argv_list=argv_list,
                        stdout_text=md,
                        stdout_suffix="md",
                        raw_obj=out,
                    )
                    print(md)
                    return 0

                stdout_text = json.dumps(out, indent=2, sort_keys=True, default=str)
                _save_raw_bundle_best_effort(
                    cmd_label="gcp-error-reporting-groups",
                    argv_list=argv_list,
                    stdout_text=stdout_text,
                    stdout_suffix="json",
                    raw_obj=out,
                )
                print(stdout_text)
                return 0

            if args.error_reporting_cmd == "events":
                out = gcp_error_reporting_list_events(
                    project_id=str(args.project_id),
                    group_id=str(args.group_id),
                    period=str(args.period),
                    page_size=int(args.page_size),
                    page_token=str(args.page_token) if getattr(args, "page_token", None) else None,
                    service_filter=service_filter,
                    location=str(args.location) if getattr(args, "location", None) else None,
                    timeout_s=int(args.timeout_s),
                )
                stdout_text = json.dumps(out, indent=2, sort_keys=True, default=str)
                _save_raw_bundle_best_effort(
                    cmd_label="gcp-error-reporting-events",
                    argv_list=argv_list,
                    stdout_text=stdout_text,
                    stdout_suffix="json",
                    raw_obj=out,
                )
                print(stdout_text)
                return 0

            if args.error_reporting_cmd == "summary":
                md, raw = gcp_error_reporting_summarize_markdown_with_raw(
                    project_id=str(args.project_id),
                    count_period=str(args.count_period),
                    events_period=str(args.events_period),
                    top_n=int(args.top_n),
                    events_per_group=int(args.events_per_group),
                    service_filter=service_filter,
                    location=str(args.location) if getattr(args, "location", None) else None,
                )
                _save_raw_bundle_best_effort(
                    cmd_label="gcp-error-reporting-summary",
                    argv_list=argv_list,
                    stdout_text=md,
                    stdout_suffix="md",
                    raw_obj=raw,
                )
                print(md)
                return 0

            print(f"Error: unknown gcp-error-reporting subcommand: {args.error_reporting_cmd}", file=sys.stderr)
            return 2

        if args.cmd == "opsgenie":
            if args.opsgenie_cmd is None:
                # show opsgenie help
                parser.parse_args(["opsgenie", "--help"])
                return 2

            if args.opsgenie_cmd == "list":
                if not getattr(args, "open_only", False) and not getattr(args, "pretty", False):
                    out = opsgenie_fetch_alerts_tool(max_alerts=int(args.max_alerts))
                    raw = _maybe_json_loads(out)
                    stdout_suffix = "json" if raw is not None else "txt"
                    _save_raw_bundle_best_effort(
                        cmd_label="opsgenie-list",
                        argv_list=argv_list,
                        stdout_text=str(out),
                        stdout_suffix=stdout_suffix,
                        raw_obj=raw,
                    )
                    print(out)
                    return 0

                try:
                    raw_alerts = opsgenie_fetch_alerts(max_alerts=int(args.max_alerts))

                    alerts: list[dict[str, Any]] = raw_alerts

                    if bool(getattr(args, "open_only", False)):
                        alerts = [a for a in alerts if str(a.get("status", "")).lower() == "open"]

                    if bool(getattr(args, "pretty", False)):
                        alerts = [_normalize_opsgenie_alert(a) for a in alerts]

                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    _save_raw_bundle_best_effort(
                        cmd_label="opsgenie-list",
                        argv_list=argv_list,
                        stdout_text="",
                        stdout_suffix="txt",
                        raw_obj={"error": str(exc)},
                    )
                    return 1

                stdout_text = json.dumps(alerts, indent=2, sort_keys=True, default=str)
                _save_raw_bundle_best_effort(
                    cmd_label="opsgenie-list",
                    argv_list=argv_list,
                    stdout_text=stdout_text,
                    stdout_suffix="json",
                    raw_obj=raw_alerts,
                )
                print(stdout_text)
                return 0

            if args.opsgenie_cmd == "get":
                out = opsgenie_fetch_single_alert_tool(alert_id=str(args.alert_id))
                raw = _maybe_json_loads(out)
                stdout_suffix = "json" if raw is not None else "txt"
                _save_raw_bundle_best_effort(
                    cmd_label="opsgenie-get",
                    argv_list=argv_list,
                    stdout_text=str(out),
                    stdout_suffix=stdout_suffix,
                    raw_obj=raw,
                )
                print(out)
                return 0

            if args.opsgenie_cmd == "note":
                out = opsgenie_update_alert_tool(alert_id=str(args.alert_id), note=str(args.note))
                raw = _maybe_json_loads(out)
                stdout_suffix = "json" if raw is not None else "txt"
                _save_raw_bundle_best_effort(
                    cmd_label="opsgenie-note",
                    argv_list=argv_list,
                    stdout_text=str(out),
                    stdout_suffix=stdout_suffix,
                    raw_obj=raw,
                )
                print(out)
                return 0

            print(f"Error: unknown opsgenie subcommand: {args.opsgenie_cmd}", file=sys.stderr)
            return 2

        if args.cmd == "gitsearch":
            out = gitsearch_query_json(
                query=str(args.query),
                timeout_s=int(args.timeout_s),
                max_links=int(args.max_links),
                max_bytes=int(args.max_bytes),
                min_interval_s=int(args.min_interval_s),
                insecure_tls=bool(args.insecure_tls),
            )
            raw = _maybe_json_loads(out)
            stdout_suffix = "json" if raw is not None else "txt"
            _save_raw_bundle_best_effort(
                cmd_label="gitsearch",
                argv_list=argv_list,
                stdout_text=str(out),
                stdout_suffix=stdout_suffix,
                raw_obj=raw,
            )
            print(out)
            return 0

        if args.cmd == "gitlab-multi-search":
            group_ids = [int(x) for x in (args.group_id or [])]
            group_matchers = [str(x) for x in (args.group_match or [])]
            out = gitlab_multi_repo_search_glab_json(
                query=str(args.query),
                group_ids=group_ids or None,
                group_name_matchers=group_matchers or None,
                concurrency=int(args.concurrency),
                max_projects=int(args.max_projects),
                per_project_limit=int(args.per_project_limit),
                timeout_s=int(args.timeout_s),
                max_retries=int(args.max_retries),
                base_backoff_s=float(args.base_backoff_s),
                include_subgroups=bool(args.include_subgroups),
                include_archived=bool(args.include_archived),
            )
            raw = _maybe_json_loads(out)
            stdout_suffix = "json" if raw is not None else "txt"
            _save_raw_bundle_best_effort(
                cmd_label="gitlab-multi-search",
                argv_list=argv_list,
                stdout_text=str(out),
                stdout_suffix=stdout_suffix,
                raw_obj=raw,
            )
            print(out)
            return 0

        print(f"Error: unknown command: {args.cmd}", file=sys.stderr)
        return 2

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        cmd_label = "error"
        try:
            cmd = getattr(args, "cmd", None)
            if cmd:
                cmd_label = f"error-{cmd}"
        except Exception:
            pass
        _save_raw_bundle_best_effort(
            cmd_label=cmd_label,
            argv_list=argv_list,
            stdout_text="",
            stdout_suffix="txt",
            raw_obj={"error": str(exc)},
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
