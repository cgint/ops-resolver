import json
from typing import Any

import pytest

import tool_opsgenie as tool_opsgenie


class _FakeAlert:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def to_dict(self) -> dict[str, Any]:
        return dict(self._payload)


class _FakeListItem:
    def __init__(self, alert_id: str) -> None:
        self.id = alert_id


class _FakeListAlertsResponse:
    def __init__(self, ids: list[str]) -> None:
        self.data = [_FakeListItem(i) for i in ids]


class _FakeGetAlertResponse:
    def __init__(self, alert: _FakeAlert | None) -> None:
        self.data = alert


class _FakeAlertApi:
    def __init__(self, alerts_by_id: dict[str, _FakeAlert]) -> None:
        self._alerts_by_id = alerts_by_id
        self.added_tags: list[tuple[str, list[str]]] = []
        self.removed_details: list[tuple[str, list[str]]] = []
        self.added_details: list[tuple[str, dict[str, Any]]] = []

    def list_alerts(self, query: str, limit: int) -> _FakeListAlertsResponse:
        # return all IDs, but allow limit to restrict
        ids = list(self._alerts_by_id.keys())[:limit]
        return _FakeListAlertsResponse(ids)

    def get_alert(self, alert_id: str) -> _FakeGetAlertResponse:
        return _FakeGetAlertResponse(self._alerts_by_id.get(alert_id))

    def add_tags(self, alert_id: str, payload: Any) -> None:
        self.added_tags.append((alert_id, list(payload.tags)))

    def remove_details(self, alert_id: str, keys: list[str]) -> None:
        self.removed_details.append((alert_id, list(keys)))

    def add_details(self, alert_id: str, payload: Any) -> None:
        self.added_details.append((alert_id, dict(payload.details)))


def test_missing_genie_key_is_graceful(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENIE_KEY", raising=False)

    msg = tool_opsgenie.opsgenie_fetch_single_alert_tool(alert_id="abc")
    assert "GENIE_KEY" in msg

    msg2 = tool_opsgenie.opsgenie_fetch_alerts_tool(max_alerts=1)
    assert "GENIE_KEY" in msg2

    msg3 = tool_opsgenie.opsgenie_update_alert_tool(alert_id="abc", note="hi")
    assert "GENIE_KEY" in msg3


def test_fetch_alerts_filters_acknowledged_false(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_api = _FakeAlertApi(
        {
            "a1": _FakeAlert(
                {
                    "id": "a1",
                    "acknowledged": False,
                    "created_at": 1_700_000_000_000,
                    "updated_at": 1_700_000_000_000,
                    "last_occurred_at": 1_700_000_000_000,
                }
            ),
            "a2": _FakeAlert({"id": "a2", "acknowledged": True}),
        }
    )

    monkeypatch.setattr(tool_opsgenie, "get_opsgenie_alert_api", lambda: fake_api)

    out = tool_opsgenie.opsgenie_fetch_alerts_tool(max_alerts=10)
    data = json.loads(out)
    assert isinstance(data, list)
    assert [a["id"] for a in data] == ["a1"]
    assert "created_at_string" in data[0]


def test_fetch_single_alert_returns_object(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, UTC

    fake_api = _FakeAlertApi(
        {
            "a1": _FakeAlert(
                {
                    "id": "a1",
                    "acknowledged": False,
                    "some_dt": datetime(2026, 1, 1, tzinfo=UTC),
                }
            )
        }
    )
    monkeypatch.setattr(tool_opsgenie, "get_opsgenie_alert_api", lambda: fake_api)

    out = tool_opsgenie.opsgenie_fetch_single_alert_tool(alert_id="a1")
    data = json.loads(out)
    assert data["id"] == "a1"
    assert isinstance(data["some_dt"], str)


def test_update_alert_adds_tag_and_note(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_api = _FakeAlertApi({"a1": _FakeAlert({"id": "a1"})})
    monkeypatch.setattr(tool_opsgenie, "get_opsgenie_alert_api", lambda: fake_api)

    out = tool_opsgenie.opsgenie_update_alert_tool(alert_id="a1", note="analysis")
    data = json.loads(out)
    assert data["ok"] is True

    assert fake_api.added_tags == [("a1", [tool_opsgenie.OPSGENIE_ANALYSED_TAG])]
    assert fake_api.added_details == [("a1", {"analysis_note": "analysis"})]


def test_update_alert_requires_note(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_api = _FakeAlertApi({})
    monkeypatch.setattr(tool_opsgenie, "get_opsgenie_alert_api", lambda: fake_api)

    out = tool_opsgenie.opsgenie_update_alert_tool(alert_id="a1", note=None)
    assert "note" in out.lower()
