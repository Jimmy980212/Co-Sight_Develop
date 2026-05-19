from __future__ import annotations

import argparse

from book_evidence import find_book_page_evidence, result_to_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Book Evidence tool once.")
    parser.add_argument("question")
    parser.add_argument("--title", default=None)
    parser.add_argument("--year", default=None)
    parser.add_argument("--identifier", default=None)
    parser.add_argument("--keyword", action="append", dest="keywords", default=None)
    args = parser.parse_args()

    result = find_book_page_evidence(
        question=args.question,
        title=args.title,
        year=args.year,
        keywords=args.keywords,
        known_identifier=args.identifier,
    )
    print(result_to_text(result))


if __name__ == "__main__":
    main()

