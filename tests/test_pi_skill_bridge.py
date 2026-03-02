from __future__ import annotations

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
