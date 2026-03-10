import concurrent.futures
import json
import logging
import os
import traceback
from datetime import datetime, UTC
from typing import Any

import dspy  # type: ignore[import-untyped]
from opsgenie_sdk import (  # type: ignore[import-untyped]
    AddDetailsToAlertPayload,
    AddTagsToAlertPayload,
    AlertApi,
    ApiClient,
    Configuration,
)


OPSGENIE_DEFAULT_QUERY = "status: open priority>=P3"
OPSGENIE_ANALYSED_TAG = "ops-agent-analysed"

DATE_TIME_STRING_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _missing_genie_key_message() -> str:
    return "Error: Env-var GENIE_KEY is not set. This is required to access the OpsGenie API."


def _add_human_readable_dates_list(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add *_string keys for epoch-ms timestamp fields in each alert dict."""
    for alert in alerts:
        for col in ["last_occurred_at", "created_at", "updated_at"]:
            val = alert.get(col)
            if val is not None:
                try:
                    alert[f"{col}_string"] = datetime.fromtimestamp(int(val) / 1000, tz=UTC).strftime(DATE_TIME_STRING_FORMAT)
                except (TypeError, ValueError, OSError):
                    pass
    return alerts



def get_opsgenie_alert_api() -> Any:
    """Create an OpsGenie AlertApi client.

    Raises:
        ValueError: if GENIE_KEY is missing.
    """

    genie_api_key = os.getenv("GENIE_KEY")
    if not genie_api_key:
        raise ValueError(_missing_genie_key_message())

    configuration = Configuration()
    configuration.api_key["Authorization"] = genie_api_key
    return AlertApi(ApiClient(configuration))


def _alert_to_dict(alert: Any) -> dict[str, Any]:
    # opsgenie-sdk models implement to_dict(), but the library is untyped.
    raw = alert.to_dict()
    if isinstance(raw, dict):
        return raw
    return {"value": raw}


def _fetch_alert_details(alert_api: Any, alert_id: str) -> Any | None:
    response = alert_api.get_alert(alert_id)
    return response.data if getattr(response, "data", None) is not None else None


def _fetch_alert_notes(alert_api: Any, alert_id: str) -> list[dict[str, Any]]:
    """Fetch notes for an alert. Returns empty list on failure."""
    try:
        response = alert_api.list_notes(alert_id)
        notes_data = getattr(response, "data", None) or []
        return [
            {
                "owner": getattr(n, "owner", None),
                "note": getattr(n, "note", None),
                "created_at": str(getattr(n, "created_at", None)),
            }
            for n in notes_data
        ]
    except Exception:
        return []


def opsgenie_fetch_alerts(max_alerts: int = 10) -> list[dict[str, Any]]:
    """Fetch open, unacknowledged OpsGenie alerts (priority >= P3) as Python objects.

    This is the Python-native API (no JSON roundtrip). It raises on errors (e.g. missing GENIE_KEY).
    """

    alert_api = get_opsgenie_alert_api()

    api_response = alert_api.list_alerts(
        query=OPSGENIE_DEFAULT_QUERY,
        limit=max_alerts,
    )

    data = getattr(api_response, "data", None) or []
    alert_ids = [item.id for item in data if getattr(item, "id", None)]

    alert_dicts: list[dict[str, Any]] = []

    def fetch_one(aid: str) -> dict[str, Any] | None:
        alert = _fetch_alert_details(alert_api, aid)
        if alert is None:
            return None
        d = _alert_to_dict(alert)
        d["notes"] = _fetch_alert_notes(alert_api, aid)
        return d

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(fetch_one, aid) for aid in alert_ids]
        for fut in concurrent.futures.as_completed(futures):
            result = fut.result()
            if result is not None:
                alert_dicts.append(result)

    if not alert_dicts:
        return []

    alert_dicts = _add_human_readable_dates_list(alert_dicts)
    alert_dicts = [a for a in alert_dicts if not a.get("acknowledged")]

    return alert_dicts


def opsgenie_fetch_alerts_tool(max_alerts: int = 10) -> str:
    """Fetch open, unacknowledged OpsGenie alerts (priority >= P3).

    Returns JSON string (array of alert detail objects).
    """

    try:
        alert_dicts = opsgenie_fetch_alerts(max_alerts=max_alerts)
        return json.dumps(alert_dicts, indent=2, default=str)
    except Exception as exc:
        # Preserve the previous tool contract: return a clear error string instead of raising.
        if "GENIE_KEY" in str(exc):
            return str(exc)
        logging.error("Error fetching OpsGenie alerts: %s", exc)
        return f"Error fetching alerts: {exc}\nTRACEBACK:\n{traceback.format_exc()}"


def opsgenie_fetch_single_alert_tool(alert_id: str) -> str:
    """Fetch full OpsGenie alert details by alert id."""

    try:
        alert_api = get_opsgenie_alert_api()
    except Exception as exc:
        return str(exc)

    if not alert_id or not str(alert_id).strip():
        return "Error: alert_id must be provided"

    try:
        alert = _fetch_alert_details(alert_api, str(alert_id).strip())
        if alert is None:
            return json.dumps({"error": "not_found", "alert_id": alert_id}, indent=2)

        data = _alert_to_dict(alert)
        data["notes"] = _fetch_alert_notes(alert_api, str(alert_id).strip())

        # Add human readable dates if the ms fields are present
        for col in ["last_occurred_at", "created_at", "updated_at"]:
            if col in data and data[col] is not None:
                try:
                    data[f"{col}_string"] = (
                        datetime.fromtimestamp(float(data[col]) / 1000.0, tz=UTC).strftime(DATE_TIME_STRING_FORMAT)
                    )
                except Exception:
                    # best-effort only
                    pass

        # Keep output stable: an object, not a dataframe
        # OpsGenie payloads may contain datetime objects → use default=str for safe JSON output.
        return json.dumps(data, indent=2, default=str)

    except Exception as exc:
        logging.error("Error fetching OpsGenie alert %s: %s", alert_id, exc)
        return f"Error fetching alert {alert_id}: {exc}\nTRACEBACK:\n{traceback.format_exc()}"


def opsgenie_update_alert_tool(alert_id: str, note: str | None = None) -> str:
    """Add an analysis note to an OpsGenie alert and tag it as analysed."""

    try:
        alert_api = get_opsgenie_alert_api()
    except Exception as exc:
        return str(exc)

    if not alert_id or not str(alert_id).strip():
        return "Error: alert_id must be provided"

    if note is None or not str(note).strip():
        return "Error: note must be provided"

    try:
        aid = str(alert_id).strip()
        note_str = str(note).strip()

        # Tags: ensure our marker tag exists.
        alert_api.add_tags(aid, AddTagsToAlertPayload(tags=[OPSGENIE_ANALYSED_TAG]))

        # Details: store analysis note as a detail called analysis_note.
        try:
            alert_api.remove_details(aid, ["analysis_note"])
        except Exception:
            # Remove is best-effort; if it fails, we still try to add.
            pass

        alert_api.add_details(
            aid,
            AddDetailsToAlertPayload(details={"analysis_note": note_str}),
        )

        return json.dumps({"ok": True, "alert_id": aid, "tag_added": OPSGENIE_ANALYSED_TAG}, indent=2)

    except Exception as exc:
        logging.error("Error updating OpsGenie alert %s: %s", alert_id, exc)
        return f"Error updating alert {alert_id}: {exc}\nTRACEBACK:\n{traceback.format_exc()}"


# --- dspy.Tool wrappers (CLI agent use) ---

def get_opsgenie_fetch_alerts_tool() -> dspy.Tool:  # type: ignore[no-any-unimported]
    return dspy.Tool(
        opsgenie_fetch_alerts_tool,
        desc=(
            "Fetch open, unacknowledged OpsGenie alerts (priority >= P3).\n\n"
            "Args: { \"max_alerts\": 10 }\n"
            f"Note: requires env var GENIE_KEY. Query: {OPSGENIE_DEFAULT_QUERY}."
        ),
    )


def get_opsgenie_fetch_single_alert_tool() -> dspy.Tool:  # type: ignore[no-any-unimported]
    return dspy.Tool(
        opsgenie_fetch_single_alert_tool,
        desc=(
            "Fetch full OpsGenie alert details by alert ID.\n\n"
            "Args: { \"alert_id\": \"<uuid>\" }\n"
            "Note: requires env var GENIE_KEY."
        ),
    )


def get_opsgenie_update_alert_tool() -> dspy.Tool:  # type: ignore[no-any-unimported]
    return dspy.Tool(
        opsgenie_update_alert_tool,
        desc=(
            "Update an OpsGenie alert by adding an analysis note and tagging it as analysed.\n\n"
            "Args: { \"alert_id\": \"<uuid>\", \"note\": \"...\" }\n"
            f"Adds tag: {OPSGENIE_ANALYSED_TAG}. Requires env var GENIE_KEY."
        ),
    )
