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
import sys
from typing import Any

from tool_gcloud_log_agent_filter import gcloud_logging_read_command
from tool_gitsearch import gitsearch_query_json
from tool_gitlab_multi_repo_search_glab import gitlab_multi_repo_search_glab_json
from tool_opsgenie import (
    opsgenie_fetch_alerts,
    opsgenie_fetch_alerts_tool,
    opsgenie_fetch_single_alert_tool,
    opsgenie_update_alert_tool,
)
from tool_shell import kubectl_shell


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
            print(out)
            return 0

        if args.cmd == "opsgenie":
            if args.opsgenie_cmd is None:
                # show opsgenie help
                parser.parse_args(["opsgenie", "--help"])
                return 2

            if args.opsgenie_cmd == "list":
                if not getattr(args, "open_only", False) and not getattr(args, "pretty", False):
                    out = opsgenie_fetch_alerts_tool(max_alerts=int(args.max_alerts))
                    print(out)
                    return 0

                try:
                    alerts = opsgenie_list_alerts(
                        max_alerts=int(args.max_alerts),
                        open_only=bool(getattr(args, "open_only", False)),
                        pretty=bool(getattr(args, "pretty", False)),
                    )
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1

                print(json.dumps(alerts, indent=2, sort_keys=True, default=str))
                return 0

            if args.opsgenie_cmd == "get":
                out = opsgenie_fetch_single_alert_tool(alert_id=str(args.alert_id))
                print(out)
                return 0

            if args.opsgenie_cmd == "note":
                out = opsgenie_update_alert_tool(alert_id=str(args.alert_id), note=str(args.note))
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
            print(out)
            return 0

        print(f"Error: unknown command: {args.cmd}", file=sys.stderr)
        return 2

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
