import json
from typing import Any, Dict, Optional


YOUTUBE_MUSIC_TOOL_NAME = "identify_youtube_music"


def _get_step_tool_calls(plan: Any) -> Dict[str, Any]:
    if isinstance(plan, dict):
        value = plan.get("step_tool_calls")
    else:
        value = getattr(plan, "step_tool_calls", None)
    return value if isinstance(value, dict) else {}


def _parse_tool_result(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_latest_youtube_music_final_answer(plan: Any) -> Optional[Dict[str, Any]]:
    """Return the latest successful YouTube music MCP answer from a plan.

    This is a deterministic finalization guard. It only trusts the dedicated
    MCP tool's structured success result and never infers an answer from notes.
    """
    latest: Optional[Dict[str, Any]] = None

    for section_calls in _get_step_tool_calls(plan).values():
        if not isinstance(section_calls, list):
            continue
        for call in section_calls:
            if not isinstance(call, dict):
                continue
            if call.get("tool_name") != YOUTUBE_MUSIC_TOOL_NAME:
                continue
            payload = _parse_tool_result(call.get("tool_result"))
            if not payload:
                continue
            final_answer = str(payload.get("final_answer") or "").strip()
            if payload.get("status") != "ok" or not final_answer:
                continue
            latest = {
                "final_answer": final_answer,
                "localized_event_timestamp_seconds": payload.get("localized_event_timestamp_seconds"),
                "music_change_verified": payload.get("music_change_verified"),
                "writer_source": payload.get("writer_source"),
                "tool_timestamp": call.get("timestamp"),
            }

    return latest
