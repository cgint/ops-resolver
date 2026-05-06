from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


# Ensure src/ is importable for unit tests even if tests/conftest.py isn't present in a clean checkout.
_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))


def test_bridge_k8s_disallowed_prefix_does_not_execute_subprocess(capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    # This command is not allowlisted by tool_shell.kubectl_shell and should be rejected
    code = pi_skill_bridge.main(["k8s", "echo hi"])
    out = capsys.readouterr().out

    assert code == 0
    assert "not allowed" in out.lower()


def test_bridge_routes_to_k8s_tool(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    called_cmd: str | None = None

    def _fake_kubectl_shell(command: str) -> str:
        nonlocal called_cmd
        called_cmd = command
        return "OK-K8S"

    monkeypatch.setattr(pi_skill_bridge, "kubectl_shell", _fake_kubectl_shell)

    code = pi_skill_bridge.main(["k8s", "kubectl get pods -A"])
    out = capsys.readouterr().out

    assert code == 0
    assert called_cmd == "kubectl get pods -A"
    assert out.strip() == "OK-K8S"


def test_bridge_routes_to_gcp_logs(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    seen: dict[str, str] = {}

    def _fake_gcloud_logging_read_command(*, project_id: str, query: str, start_time: str, end_time: str, ai_analyse_for_goal: str) -> str:
        seen["project_id"] = project_id
        seen["query"] = query
        seen["start_time"] = start_time
        seen["end_time"] = end_time
        seen["ai_analyse_for_goal"] = ai_analyse_for_goal
        return "OK-GCP"

    monkeypatch.setattr(pi_skill_bridge, "gcloud_logging_read_command", _fake_gcloud_logging_read_command)

    code = pi_skill_bridge.main(
        [
            "gcp-logs",
            "--project-id",
            "p1",
            "--query",
            "resource.type=k8s_container",
            "--start",
            "2026-01-01T00:00:00Z",
            "--end",
            "2026-01-01T01:00:00Z",
            "--goal",
            "find errors",
        ]
    )
    out = capsys.readouterr().out

    assert code == 0
    assert seen["project_id"] == "p1"
    assert seen["ai_analyse_for_goal"] == "find errors"
    assert out.strip() == "OK-GCP"


def test_bridge_routes_to_opsgenie(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    monkeypatch.setattr(pi_skill_bridge, "opsgenie_fetch_alerts_tool", lambda max_alerts=10: f"LIST-{max_alerts}")
    monkeypatch.setattr(pi_skill_bridge, "opsgenie_fetch_single_alert_tool", lambda alert_id: f"GET-{alert_id}")
    monkeypatch.setattr(pi_skill_bridge, "opsgenie_update_alert_tool", lambda alert_id, note=None: f"NOTE-{alert_id}-{note}")

    code = pi_skill_bridge.main(["opsgenie", "list", "--max-alerts", "7"])
    out = capsys.readouterr().out
    assert code == 0
    assert out.strip() == "LIST-7"

    code2 = pi_skill_bridge.main(["opsgenie", "get", "--alert-id", "a1"])
    out2 = capsys.readouterr().out
    assert code2 == 0
    assert out2.strip() == "GET-a1"

    code3 = pi_skill_bridge.main(["opsgenie", "note", "--alert-id", "a1", "--note", "hello"])
    out3 = capsys.readouterr().out
    assert code3 == 0
    assert out3.strip() == "NOTE-a1-hello"


def test_bridge_opsgenie_list_open_only_pretty(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    payload = [
        {
            "id": "a1",
            "tiny_id": "1",
            "message": "m1",
            "status": "open",
            "priority": "P2",
            "owner": "alice@example.com",
            "tags": ["prod"],
            "created_at": 123,
            "created_at_string": "2026-01-01T00:00:00Z",
            "last_occurred_at": 456,
            "last_occurred_at_string": "2026-01-01T01:00:00Z",
            "details": {"analysis_note": "rca"},
            "notes": [{"owner": "bob", "note": "n1", "created_at": "2026-01-01T02:00:00Z"}],
        },
        {"id": "a2", "status": "closed", "message": "m2"},
    ]

    monkeypatch.setattr(pi_skill_bridge, "opsgenie_fetch_alerts", lambda max_alerts=10: payload)

    code = pi_skill_bridge.main(["opsgenie", "list", "--max-alerts", "7", "--open-only", "--pretty"])
    out = capsys.readouterr().out

    assert code == 0
    data = json.loads(out)
    assert isinstance(data, list)
    assert [a["id"] for a in data] == ["a1"]
    assert data[0]["analysis_note"] == "rca"
    assert data[0]["owner"] == "alice@example.com"
    assert data[0]["status"] == "open"


def test_bridge_routes_to_gcp_error_reporting_groups(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    def _fake_list_group_stats(**kwargs: object) -> dict:
        assert kwargs["project_id"] == "p1"
        return {
            "errorGroupStats": [
                {
                    "group": {"groupId": "G1", "resolutionStatus": "OPEN"},
                    "count": "3",
                    "lastSeenTime": "2026-01-01T00:00:00Z",
                    "representative": {"message": "boom\nstack"},
                }
            ],
            "timeRangeBegin": "2026-01-01T00:00:00Z",
        }

    monkeypatch.setattr(pi_skill_bridge, "gcp_error_reporting_list_group_stats", _fake_list_group_stats)

    code = pi_skill_bridge.main(
        [
            "gcp-error-reporting",
            "groups",
            "--project-id",
            "p1",
        ]
    )
    out = capsys.readouterr().out

    assert code == 0
    assert "errorGroupStats" in out
    assert "G1" in out


def test_bridge_routes_to_gcp_error_reporting_summary(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    monkeypatch.setattr(
        pi_skill_bridge,
        "gcp_error_reporting_summarize_markdown_with_raw",
        lambda **kwargs: ("# MD\nG1", {"ok": True}),
    )

    code = pi_skill_bridge.main(
        [
            "gcp-error-reporting",
            "summary",
            "--project-id",
            "p1",
        ]
    )
    out = capsys.readouterr().out

    assert code == 0
    assert out.strip().startswith("# MD")
    assert "G1" in out


def test_bridge_routes_to_gitlab_multi_search(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import pi_skill_bridge

    from typing import Any

    seen: dict[str, Any] = {}

    def _fake_multi_search_json(**kwargs: object) -> str:
        seen.update(kwargs)
        return "{\"ok\": true}"

    monkeypatch.setattr(pi_skill_bridge, "gitlab_multi_repo_search_glab_json", _fake_multi_search_json)

    code = pi_skill_bridge.main(
        [
            "gitlab-multi-search",
            "--query",
            "hello world",
            "--group-id",
            "123",
            "--concurrency",
            "4",
            "--max-projects",
            "10",
            "--per-project-limit",
            "7",
            "--timeout-s",
            "9",
            "--max-retries",
            "2",
            "--base-backoff-s",
            "1.5",
            "--no-include-subgroups",
            "--include-archived",
        ]
    )
    out = capsys.readouterr().out

    assert code == 0
    assert out.strip() == "{\"ok\": true}"
    assert seen["query"] == "hello world"
    assert seen["group_ids"] == [123]
    assert seen["group_name_matchers"] is None
    assert seen["concurrency"] == 4
    assert seen["max_projects"] == 10
    assert seen["per_project_limit"] == 7
    assert seen["timeout_s"] == 9
    assert seen["max_retries"] == 2
    assert abs(float(seen["base_backoff_s"]) - 1.5) < 1e-9
    assert seen["include_subgroups"] is False
    assert seen["include_archived"] is True
