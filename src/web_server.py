import argparse
import asyncio
import itertools
import json
import os
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import dspy  # type: ignore[import-untyped]
import socketio  # type: ignore[import-untyped]
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from main_dspy import (
    HistoryItem,
    OpsResolverSignature,
    load_history_from_files,
    setup_gcp_context,
    setup_logging,
)
from tool_gcloud_log_agent_filter import gcloud_logging_read_command
from tool_shell import KUBECTL_SHELL_INSTRUCTIONS, kubectl_shell
from tool_opsgenie import (
    opsgenie_fetch_alerts_tool,
    opsgenie_fetch_single_alert_tool,
    opsgenie_update_alert_tool,
)

import sys


def _chunk_text(text: str, max_chars: int = 10_000) -> list[str]:
    if not text:
        return [""]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _run_agent_once(
    *,
    mission: str,
    project: str | None,
    cluster: str | None,
    resume_files: list[str] | None,
    emit: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    log_filename = setup_logging()
    emit({"type": "log", "message": f"Log file: {log_filename}"})
    emit({"type": "log", "message": f"Mission started: {mission}"})
    emit({"type": "log", "message": f"Context: project={project or '-'} cluster={cluster or '-'}"})

    setup_gcp_context(project, cluster)

    history: list[HistoryItem] = []
    if resume_files:
        history = load_history_from_files(resume_files)

    OPS_RESOLVER_INSTRUCTIONS = f"""
You are a DevOps expert agent.
Your task is to use the provided tools to analyze the cluster and logs based on the user's request.

Think about what commands you need to run. After executing a command, observe the output and decide on the next step.
When you have gathered enough information to answer the user's request, provide a final, comprehensive answer.
Start with a short conclusion on the most critical information you have gathered.
After that, provide a detailed answer to the user's request.

The current date and time is {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}.
"""

    signature = OpsResolverSignature.with_instructions(OPS_RESOLVER_INSTRUCTIONS)

    call_counter = itertools.count(1)

    def kubectl_shell_ws(command: str) -> str:
        call_id = next(call_counter)
        emit({"type": "tool_start", "id": call_id, "tool": "kubectl_shell", "args": {"command": command}})
        try:
            out = kubectl_shell(command)
            for chunk in _chunk_text(out):
                emit({"type": "tool_output", "id": call_id, "tool": "kubectl_shell", "chunk": chunk})
            emit({"type": "tool_end", "id": call_id, "tool": "kubectl_shell", "ok": True})
            return out
        except Exception as exc:
            emit({"type": "tool_output", "id": call_id, "tool": "kubectl_shell", "chunk": f"{exc}\n"})
            emit({"type": "tool_end", "id": call_id, "tool": "kubectl_shell", "ok": False})
            raise

    def gcloud_logging_read_command_ws(
        project_id: str,
        query: str,
        start_time: str,
        end_time: str,
        ai_analyse_for_goal: str,
    ) -> str:
        call_id = next(call_counter)
        emit(
            {
                "type": "tool_start",
                "id": call_id,
                "tool": "gcloud_logging_read_command",
                "args": {
                    "project_id": project_id,
                    "query": query,
                    "start_time": start_time,
                    "end_time": end_time,
                    "ai_analyse_for_goal": ai_analyse_for_goal,
                },
            }
        )
        try:
            out = gcloud_logging_read_command(
                project_id=project_id,
                query=query,
                start_time=start_time,
                end_time=end_time,
                ai_analyse_for_goal=ai_analyse_for_goal,
            )
            for chunk in _chunk_text(out):
                emit({"type": "tool_output", "id": call_id, "tool": "gcloud_logging_read_command", "chunk": chunk})
            emit({"type": "tool_end", "id": call_id, "tool": "gcloud_logging_read_command", "ok": True})
            return out
        except Exception as exc:
            emit({"type": "tool_output", "id": call_id, "tool": "gcloud_logging_read_command", "chunk": f"{exc}\n"})
            emit({"type": "tool_end", "id": call_id, "tool": "gcloud_logging_read_command", "ok": False})
            raise

    def opsgenie_fetch_alerts_tool_ws(max_alerts: int = 10) -> str:
        call_id = next(call_counter)
        emit({
            "type": "tool_start",
            "id": call_id,
            "tool": "opsgenie_fetch_alerts_tool",
            "args": {"max_alerts": max_alerts},
        })
        try:
            out = opsgenie_fetch_alerts_tool(max_alerts=max_alerts)
            for chunk in _chunk_text(out):
                emit({"type": "tool_output", "id": call_id, "tool": "opsgenie_fetch_alerts_tool", "chunk": chunk})
            emit({"type": "tool_end", "id": call_id, "tool": "opsgenie_fetch_alerts_tool", "ok": True})
            return out
        except Exception as exc:
            emit({"type": "tool_output", "id": call_id, "tool": "opsgenie_fetch_alerts_tool", "chunk": f"{exc}\n"})
            emit({"type": "tool_end", "id": call_id, "tool": "opsgenie_fetch_alerts_tool", "ok": False})
            raise

    def opsgenie_fetch_single_alert_tool_ws(alert_id: str) -> str:
        call_id = next(call_counter)
        emit({
            "type": "tool_start",
            "id": call_id,
            "tool": "opsgenie_fetch_single_alert_tool",
            "args": {"alert_id": alert_id},
        })
        try:
            out = opsgenie_fetch_single_alert_tool(alert_id=alert_id)
            for chunk in _chunk_text(out):
                emit(
                    {
                        "type": "tool_output",
                        "id": call_id,
                        "tool": "opsgenie_fetch_single_alert_tool",
                        "chunk": chunk,
                    }
                )
            emit({"type": "tool_end", "id": call_id, "tool": "opsgenie_fetch_single_alert_tool", "ok": True})
            return out
        except Exception as exc:
            emit(
                {
                    "type": "tool_output",
                    "id": call_id,
                    "tool": "opsgenie_fetch_single_alert_tool",
                    "chunk": f"{exc}\n",
                }
            )
            emit({"type": "tool_end", "id": call_id, "tool": "opsgenie_fetch_single_alert_tool", "ok": False})
            raise

    def opsgenie_update_alert_tool_ws(alert_id: str, note: str | None = None) -> str:
        call_id = next(call_counter)
        emit({
            "type": "tool_start",
            "id": call_id,
            "tool": "opsgenie_update_alert_tool",
            "args": {"alert_id": alert_id, "note": note},
        })
        try:
            out = opsgenie_update_alert_tool(alert_id=alert_id, note=note)
            for chunk in _chunk_text(out):
                emit({"type": "tool_output", "id": call_id, "tool": "opsgenie_update_alert_tool", "chunk": chunk})
            emit({"type": "tool_end", "id": call_id, "tool": "opsgenie_update_alert_tool", "ok": True})
            return out
        except Exception as exc:
            emit({"type": "tool_output", "id": call_id, "tool": "opsgenie_update_alert_tool", "chunk": f"{exc}\n"})
            emit({"type": "tool_end", "id": call_id, "tool": "opsgenie_update_alert_tool", "ok": False})
            raise

    tools = [
        dspy.Tool(kubectl_shell_ws, desc=KUBECTL_SHELL_INSTRUCTIONS),
        dspy.Tool(gcloud_logging_read_command_ws),
        dspy.Tool(opsgenie_fetch_alerts_tool_ws),
        dspy.Tool(opsgenie_fetch_single_alert_tool_ws),
        dspy.Tool(opsgenie_update_alert_tool_ws),
    ]
    agent = dspy.ReAct(tools=tools, signature=signature)

    processing_start_time = datetime.now()
    response = agent(history=history, question=mission)
    processing_duration_seconds = (datetime.now() - processing_start_time).total_seconds()

    tracked_usage_metadata = None
    try:
        tracked_usage_metadata = response.get_lm_usage()
    except Exception:
        tracked_usage_metadata = None

    final_answer = response.answer

    tracked_usage_output = (
        json.dumps(tracked_usage_metadata, indent=2) if tracked_usage_metadata else "No token usage metadata available"
    )

    final_answer_output_md = f"""
# Mission to accomplish

{mission}

# Outcome

{final_answer}

# Metadata
Processing duration: {processing_duration_seconds:.2f} seconds

Token usage:
```json
{tracked_usage_output}
```
"""

    Path("logs").mkdir(exist_ok=True)
    answer_file = log_filename.replace(".log", ".web.0.final_answer.md")
    Path(answer_file).write_text(final_answer_output_md)

    return {
        "final_answer": final_answer,
        "log_file": log_filename,
        "answer_file": answer_file,
        "processing_duration_seconds": processing_duration_seconds,
    }


sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins=[])
fastapi_app = FastAPI()

_root = Path(__file__).resolve().parents[1]
# Support PyInstaller: when frozen, resources are extracted to sys._MEIPASS
if getattr(sys, "frozen", False):
    # sys._MEIPASS is injected by PyInstaller at runtime.
    _meipass = getattr(sys, "_MEIPASS", None)
    _web_root = Path(str(_meipass)) / "web"
else:
    _web_root = _root / "web"

_static_root = _web_root / "static"

fastapi_app.mount("/static", StaticFiles(directory=_static_root), name="static")


@fastapi_app.get("/")
async def index() -> FileResponse:
    return FileResponse(_web_root / "index.html")


_running_sids: set[str] = set()
_running_lock = asyncio.Lock()


def _capabilities_payload() -> dict[str, Any]:
    genie_key_set = bool(os.getenv("GENIE_KEY"))

    kubectl_available = shutil.which("kubectl") is not None

    return {
        "type": "capabilities",
        "sections": [
            {
                "id": "kubernetes",
                "label": "Kubernetes",
                "available": kubectl_available,
                "reason": None if kubectl_available else "kubectl not found in PATH",
                "tools": [
                    {"name": "kubectl_shell", "available": kubectl_available, "reason": None if kubectl_available else "kubectl not found in PATH"},
                ],
            },
            {
                "id": "gcp_logging",
                "label": "GCP Logging",
                "available": True,
                "reason": None,
                "tools": [
                    {"name": "gcloud_logging_read_command", "available": True, "reason": None},
                ],
            },
            {
                "id": "opsgenie",
                "label": "OpsGenie",
                "available": genie_key_set,
                "reason": None if genie_key_set else "Set env var GENIE_KEY to enable OpsGenie tools",
                "tools": [
                    {
                        "name": "opsgenie_fetch_alerts_tool",
                        "available": genie_key_set,
                        "reason": None if genie_key_set else "Missing GENIE_KEY",
                    },
                    {
                        "name": "opsgenie_fetch_single_alert_tool",
                        "available": genie_key_set,
                        "reason": None if genie_key_set else "Missing GENIE_KEY",
                    },
                    {
                        "name": "opsgenie_update_alert_tool",
                        "available": genie_key_set,
                        "reason": None if genie_key_set else "Missing GENIE_KEY",
                    },
                ],
            },
        ],
    }


@sio.event  # type: ignore[untyped-decorator]
async def connect(sid: str, environ: dict[str, Any]) -> None:
    await sio.emit("status", {"type": "status", "status": "idle"}, room=sid)
    # Best-effort: emit immediately. The UI also requests capabilities on its "connect" event
    # to avoid races where this message could be missed.
    await sio.emit("capabilities", _capabilities_payload(), room=sid)


@sio.on("get_capabilities")  # type: ignore[untyped-decorator]
async def get_capabilities(sid: str, data: Any) -> None:
    await sio.emit("capabilities", _capabilities_payload(), room=sid)


@sio.event  # type: ignore[untyped-decorator]
async def disconnect(sid: str) -> None:
    async with _running_lock:
        _running_sids.discard(sid)


@sio.on("run")  # type: ignore[untyped-decorator]
async def run_agent(sid: str, data: Any) -> None:
    async with _running_lock:
        if sid in _running_sids:
            await sio.emit("error", {"type": "error", "error": "already_running"}, room=sid)
            return
        _running_sids.add(sid)

    mission = (data or {}).get("mission") if isinstance(data, dict) else None
    mission = str(mission or "").strip()
    if not mission:
        await sio.emit("error", {"type": "error", "error": "missing_mission"}, room=sid)
        async with _running_lock:
            _running_sids.discard(sid)
        return

    project = (data or {}).get("project") if isinstance(data, dict) else None
    cluster = (data or {}).get("cluster") if isinstance(data, dict) else None

    loop = asyncio.get_running_loop()

    def emit(ev: dict[str, Any]) -> None:
        ev_type = str(ev.get("type") or "event")
        asyncio.run_coroutine_threadsafe(sio.emit(ev_type, ev, room=sid), loop)

    async def mark_idle() -> None:
        await sio.emit("status", {"type": "status", "status": "idle"}, room=sid)
        async with _running_lock:
            _running_sids.discard(sid)

    def worker() -> None:
        try:
            asyncio.run_coroutine_threadsafe(
                sio.emit("status", {"type": "status", "status": "running"}, room=sid),
                loop,
            )
            result = _run_agent_once(
                mission=mission,
                project=str(project) if project else None,
                cluster=str(cluster) if cluster else None,
                resume_files=None,
                emit=emit,
            )
            emit({"type": "final_answer", "answer": result["final_answer"], "log_file": result["log_file"]})
        except Exception as exc:
            emit({"type": "error", "error": str(exc)})
        finally:
            asyncio.run_coroutine_threadsafe(mark_idle(), loop)

    threading.Thread(target=worker, daemon=True).start()


app = socketio.ASGIApp(sio, other_asgi_app=fastapi_app)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ops Resolver Web UI (FastAPI + Socket.IO)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
