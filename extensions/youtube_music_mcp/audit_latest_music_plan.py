from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_latest_final_plan(plans_dir: Path) -> Path | None:
    candidates = sorted(plans_dir.glob("*.final.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def iter_tool_calls(plan: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for section_calls in (plan.get("step_tool_calls") or {}).values():
        if isinstance(section_calls, list):
            calls.extend(call for call in section_calls if isinstance(call, dict))
    return calls


def parse_tool_result(call: dict[str, Any]) -> dict[str, Any] | None:
    raw = call.get("tool_result")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def audit_plan(plan: dict[str, Any]) -> dict[str, Any]:
    identify_payloads = []
    for call in iter_tool_calls(plan):
        if call.get("tool_name") != "identify_youtube_music":
            continue
        payload = parse_tool_result(call)
        if payload:
            identify_payloads.append(payload)

    progress = plan.get("progress") or {}
    completed = int(progress.get("completed") or 0)
    blocked = int(progress.get("blocked") or 0)
    final_answer = str(plan.get("result") or "")
    all_identify_blocked = bool(identify_payloads) and all(payload.get("status") == "blocked" for payload in identify_payloads)
    ok_final_answers = [
        str(payload.get("final_answer") or "").strip()
        for payload in identify_payloads
        if payload.get("status") == "ok" and str(payload.get("final_answer") or "").strip()
    ]
    any_identify_ok = bool(ok_final_answers)
    latest_ok_final_answer = ok_final_answers[-1] if ok_final_answers else ""
    false_completed = all_identify_blocked and completed > 0 and blocked == 0
    leaked_tool_markup = "<｜｜DSML｜｜tool_calls>" in final_answer or "<tool_calls>" in final_answer
    lower_final_answer = final_answer.lower()
    denies_available_tools = any(
        phrase in lower_final_answer
        for phrase in (
            "no tools",
            "don't have tools",
            "do not have tools",
            "cannot access youtube",
            "can't access youtube",
            "cannot analyze video",
            "can't analyze video",
            "cannot analyze audio",
            "can't analyze audio",
            "have no way to watch the video",
        )
    )

    status = "ok"
    failures = []
    if false_completed:
        status = "failed"
        failures.append("all identify_youtube_music calls were blocked but plan progress is completed")
    if leaked_tool_markup:
        status = "failed"
        failures.append("final result contains tool-call markup instead of an answer")
    if latest_ok_final_answer and latest_ok_final_answer not in final_answer:
        status = "failed"
        failures.append("final result does not include the latest ok identify_youtube_music final_answer")
    if latest_ok_final_answer and denies_available_tools:
        status = "failed"
        failures.append("final result denies tool access despite an ok identify_youtube_music result")
    if not any_identify_ok and final_answer.strip() and not final_answer.strip().startswith("I could not"):
        failures.append("final result exists without an ok identify_youtube_music result")

    return {
        "status": status,
        "failures": failures,
        "identify_call_count": len(identify_payloads),
        "all_identify_blocked": all_identify_blocked,
        "any_identify_ok": any_identify_ok,
        "latest_ok_final_answer": latest_ok_final_answer,
        "progress": progress,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit YouTube music MCP plan output for blocked false-completion.")
    parser.add_argument("--plan", type=Path, default=None, help="Specific .final.json plan to audit.")
    parser.add_argument("--plans-dir", type=Path, default=Path("work_space") / "plans")
    args = parser.parse_args()

    plan_path = args.plan or find_latest_final_plan(args.plans_dir)
    if not plan_path:
        print(json.dumps({"status": "failed", "failures": ["no final plan json found"]}, ensure_ascii=False, indent=2))
        return 1
    result = audit_plan(load_json(plan_path))
    result["plan_path"] = str(plan_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
