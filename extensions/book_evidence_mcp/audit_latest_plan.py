from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


TARGET_TERMS = ("joy of cooking", "raccoon", "stuffing", "page")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit the latest Co-Sight plan output for book-evidence success."
    )
    parser.add_argument(
        "--plans-dir",
        default="work_space/plans",
        help="Directory containing *.final.json plan outputs.",
    )
    parser.add_argument("--file", default=None, help="Specific final.json file to audit.")
    args = parser.parse_args()

    plan_path = Path(args.file) if args.file else latest_final_json(Path(args.plans_dir))
    if not plan_path:
        print("AUDIT FAIL: no *.final.json file found.")
        return 2

    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - command-line audit should explain failure.
        print(f"AUDIT FAIL: could not read {plan_path}: {exc}")
        return 2

    if not is_target_question(plan):
        print(f"AUDIT SKIP: {plan_path} is not the Joy of Cooking raccoon page task.")
        return 0

    tool_results = collect_book_evidence_results(plan)
    ok_results = [result for result in tool_results if result.get("can_answer") is True]
    all_completed = all(status == "completed" for status in plan.get("step_statuses", {}).values())
    all_blocked = bool(tool_results) and all(result.get("status") == "blocked" for result in tool_results)

    if ok_results:
        best = ok_results[-1]
        print(
            "AUDIT PASS: book evidence can answer. "
            f"page={best.get('answer_page')} evidence={best.get('evidence_level')} "
            f"source={best.get('source_url')}"
        )
        return 0

    if all_completed and all_blocked:
        print(
            "AUDIT FAIL: all plan steps are completed, but every "
            "find_book_page_evidence call was blocked."
        )
        return 1

    print("AUDIT FAIL: no find_book_page_evidence result with can_answer=true.")
    if tool_results:
        latest = tool_results[-1]
        print(f"Latest tool status: {latest.get('status')} reason: {latest.get('reason')}")
    else:
        print("No find_book_page_evidence calls were recorded.")
    return 1


def latest_final_json(plans_dir: Path) -> Path | None:
    if not plans_dir.exists():
        return None
    candidates = sorted(plans_dir.glob("*.final.json"), key=lambda path: path.stat().st_mtime)
    return candidates[-1] if candidates else None


def is_target_question(plan: dict[str, Any]) -> bool:
    text_parts = [
        plan.get("title", ""),
        plan.get("result", ""),
        " ".join(plan.get("steps", []) if isinstance(plan.get("steps"), list) else []),
    ]
    for calls in plan.get("step_tool_calls", {}).values():
        if isinstance(calls, list):
            for call in calls:
                if call.get("tool_name") == "find_book_page_evidence":
                    text_parts.append(str(call.get("tool_args", "")))
    combined = " ".join(text_parts).lower()
    return all(term in combined for term in TARGET_TERMS)


def collect_book_evidence_results(plan: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for calls in plan.get("step_tool_calls", {}).values():
        if not isinstance(calls, list):
            continue
        for call in calls:
            if call.get("tool_name") != "find_book_page_evidence":
                continue
            parsed = parse_tool_result(call.get("tool_result"))
            if parsed:
                results.append(parsed)
    return results


def parse_tool_result(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


if __name__ == "__main__":
    sys.exit(main())
