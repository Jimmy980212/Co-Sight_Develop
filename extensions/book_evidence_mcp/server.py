from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from book_evidence import find_book_page_evidence as find_evidence
from book_evidence import result_to_text


mcp = FastMCP("book-evidence")


@mcp.tool()
def find_book_page_evidence(
    question: str,
    title: str | None = None,
    year: str | int | None = None,
    keywords: list[str] | None = None,
    known_identifier: str | None = None,
    max_candidates: int = 6,
) -> str:
    """Find a printed page number in Internet Archive book evidence.

    Use this for questions that require page-level evidence from a specific
    book edition. The tool returns JSON text and never guesses: if it cannot
    verify edition, text, and printed page, status is "blocked".
    """

    result: dict[str, Any] = find_evidence(
        question=question,
        title=title,
        year=year,
        keywords=keywords,
        known_identifier=known_identifier,
        max_candidates=max_candidates,
    )
    return result_to_text(result)


if __name__ == "__main__":
    mcp.run()

