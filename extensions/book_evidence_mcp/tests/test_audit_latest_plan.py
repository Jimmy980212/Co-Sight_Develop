from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from extensions.book_evidence_mcp import audit_latest_plan


class AuditLatestPlanTests(unittest.TestCase):
    def test_audit_fails_when_completed_but_all_book_evidence_blocked(self) -> None:
        plan = {
            "title": "Find Joy of Cooking raccoon stuffing page",
            "steps": ["Locate page"],
            "step_statuses": {"Locate page": "completed"},
            "step_tool_calls": {
                "__global_tools__": [
                    {
                        "tool_name": "find_book_page_evidence",
                        "tool_args": json.dumps(
                            {
                                "question": "Joy of Cooking 1975 raccoon stuffing page?",
                                "keywords": ["raccoon", "stuffing"],
                            }
                        ),
                        "tool_result": json.dumps(
                            {
                                "status": "blocked",
                                "can_answer": False,
                                "reason": "No evidence",
                            }
                        ),
                    }
                ]
            },
            "result": "page not found",
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.final.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            code = run_audit_for(path)

        self.assertEqual(code, 1)

    def test_audit_passes_when_book_evidence_can_answer(self) -> None:
        plan = {
            "title": "Find Joy of Cooking raccoon stuffing page",
            "steps": ["Locate page"],
            "step_statuses": {"Locate page": "completed"},
            "step_tool_calls": {
                "__global_tools__": [
                    {
                        "tool_name": "find_book_page_evidence",
                        "tool_args": json.dumps(
                            {
                                "question": "Joy of Cooking 1975 raccoon stuffing page?",
                                "keywords": ["raccoon", "stuffing"],
                            }
                        ),
                        "tool_result": json.dumps(
                            {
                                "status": "ok",
                                "can_answer": True,
                                "answer_page": "515",
                                "evidence_level": "external_recipe_index",
                                "source_url": "https://www.eatyourbooks.com/library/recipes/215296/raccoon",
                            }
                        ),
                    }
                ]
            },
            "result": "page 515",
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.final.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            code = run_audit_for(path)

        self.assertEqual(code, 0)


def run_audit_for(path: Path) -> int:
    original_argv = audit_latest_plan.sys.argv
    try:
        audit_latest_plan.sys.argv = [
            "audit_latest_plan.py",
            "--file",
            str(path),
        ]
        return audit_latest_plan.main()
    finally:
        audit_latest_plan.sys.argv = original_argv


if __name__ == "__main__":
    unittest.main()
