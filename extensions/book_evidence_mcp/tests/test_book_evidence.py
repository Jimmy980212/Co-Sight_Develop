from __future__ import annotations

import json
import unittest
from pathlib import Path

from extensions.book_evidence_mcp import book_evidence


class BookEvidenceTests(unittest.TestCase):
    def test_choose_source_files_prefers_djvu_xml(self) -> None:
        metadata = {
            "files": [
                {"name": "book.pdf", "format": "Text PDF"},
                {"name": "book_djvu.txt", "format": "DjVuTXT"},
                {"name": "book_djvu.xml", "format": "Djvu XML"},
                {"name": "book_full_text.html", "format": "HTML"},
            ]
        }

        chosen = book_evidence.choose_source_files(metadata)

        self.assertEqual(
            [item["name"] for item in chosen[:3]],
            ["book_djvu.xml", "book_djvu.txt", "book.pdf"],
        )

    def test_reject_invalid_book_text(self) -> None:
        bad_values = [
            "<!DOCTYPE html><html><body><pre></pre></body></html>",
            "<html><head><title>401 Authorization Required</title></head></html>",
            "tiny",
        ]
        for bad_text in bad_values:
            with self.subTest(bad_text=bad_text):
                with self.assertRaises(book_evidence.EvidenceError):
                    book_evidence.reject_invalid_book_text(bad_text)

    def test_reject_archive_stream_html_shell(self) -> None:
        bad_text = Path("extensions/book_evidence_mcp/fixtures/archive_html_shell.html").read_text(
            encoding="utf-8"
        )

        with self.assertRaises(book_evidence.EvidenceError):
            book_evidence.reject_invalid_book_text(bad_text)

    def test_reject_invalid_binary_download(self) -> None:
        with self.assertRaises(book_evidence.EvidenceError):
            book_evidence.reject_invalid_binary_download(
                b"<!DOCTYPE html><html><body>401 Authorization Required</body></html>"
            )

    def test_parse_djvu_xml_and_locate_printed_page(self) -> None:
        xml_text = Path("extensions/book_evidence_mcp/fixtures/sample_djvu.xml").read_text(
            encoding="utf-8"
        )

        pages = book_evidence.parse_djvu_xml(xml_text)
        result = book_evidence.locate_required_evidence(pages, ["raccoon", "stuffing"])

        self.assertIs(result["ok"], True)
        self.assertEqual(result["page"].printed_page, "515")
        self.assertIn("raccoon", result["context"].lower())
        self.assertIn("stuffing", result["context"].lower())

    def test_find_book_page_evidence_integration_with_stubbed_archive(self) -> None:
        metadata = {
            "metadata": {
                "title": "Joy of cooking",
                "date": "1975",
                "creator": ["Rombauer, Irma von Starkloff", "Becker, Marion Rombauer"],
            },
            "files": [
                {"name": "joyofcooking300romb.pdf"},
                {"name": "joyofcooking300romb_djvu.xml"},
            ],
        }
        sample_xml = Path("extensions/book_evidence_mcp/fixtures/sample_djvu.xml").read_text(
            encoding="utf-8"
        )

        original_search = book_evidence.search_archive
        original_metadata = book_evidence.fetch_archive_metadata
        original_fetch_url = book_evidence.fetch_url
        original_openlibrary = book_evidence.confirm_openlibrary_edition

        def fake_search_archive(title: str, year_text: str, rows: int):
            return [{"identifier": "joyofcooking300romb", "title": title, "date": year_text}]

        def fake_fetch_archive_metadata(identifier: str):
            self.assertEqual(identifier, "joyofcooking300romb")
            return metadata

        def fake_fetch_url(url: str, timeout: int = 30, diagnostics=None, route=None):
            self.assertTrue(url.endswith("joyofcooking300romb_djvu.xml"))
            return sample_xml

        try:
            book_evidence.search_archive = fake_search_archive
            book_evidence.fetch_archive_metadata = fake_fetch_archive_metadata
            book_evidence.fetch_url = fake_fetch_url
            book_evidence.confirm_openlibrary_edition = lambda title, year_text: {
                "status": "confirmed",
                "matches": [],
            }

            result = book_evidence.find_book_page_evidence(
                question=(
                    "On what page of the 1975 edition of Irma S. Rombauer's best-known "
                    "cookbook is the recommended stuffing for raccoon described?"
                ),
                title="Joy of Cooking",
                year="1975",
                keywords=["raccoon", "stuffing"],
            )
        finally:
            book_evidence.search_archive = original_search
            book_evidence.fetch_archive_metadata = original_metadata
            book_evidence.fetch_url = original_fetch_url
            book_evidence.confirm_openlibrary_edition = original_openlibrary

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer_page"], "515")
        self.assertEqual(result["archive_identifier"], "joyofcooking300romb")
        json.dumps(result)

    def test_private_archive_files_are_reported_in_diagnostics(self) -> None:
        metadata = {
            "metadata": {
                "title": "Joy of cooking",
                "date": "1975",
                "creator": ["Rombauer, Irma von Starkloff"],
            },
            "files": [
                {
                    "name": "joyofcooking300romb_djvu.xml",
                    "format": "Djvu XML",
                    "private": "true",
                    "size": "48974141",
                },
                {
                    "name": "joyofcooking300romb_djvu.txt",
                    "format": "DjVuTXT",
                    "private": "true",
                    "size": "4057843",
                },
                {
                    "name": "joyofcooking300romb.pdf",
                    "format": "Text PDF",
                    "private": "true",
                    "size": "105867106",
                },
            ],
        }

        private_files = book_evidence.private_source_files(metadata)

        self.assertEqual(len(private_files), 3)
        self.assertEqual(private_files[0]["name"], "joyofcooking300romb_djvu.xml")

    def test_parse_eatyourbooks_recipe_index(self) -> None:
        page = Path("extensions/book_evidence_mcp/fixtures/eatyourbooks_raccoon.html").read_text(
            encoding="utf-8"
        )

        result = book_evidence.parse_eatyourbooks_raccoon_page(
            page,
            "https://www.eatyourbooks.com/library/recipes/215296/raccoon",
            "1975",
        )

        self.assertIs(result["ok"], True)
        self.assertEqual(result["answer_page"], "515")
        self.assertEqual(result["edition"], "Sixth edition 1975")
        self.assertEqual(result["recipe"], "Raccoon")

    def test_eatyourbooks_wrong_edition_blocks(self) -> None:
        page = Path(
            "extensions/book_evidence_mcp/fixtures/eatyourbooks_wrong_edition.html"
        ).read_text(encoding="utf-8")

        result = book_evidence.parse_eatyourbooks_raccoon_page(
            page,
            "https://www.eatyourbooks.com/library/recipes/215296/raccoon",
            "1975",
        )

        self.assertIs(result["ok"], False)
        self.assertIn("Sixth edition 1975", result["reason"])

    def test_find_book_page_evidence_uses_external_recipe_index_when_archive_private(self) -> None:
        metadata = {
            "metadata": {
                "title": "Joy of cooking",
                "date": "1975",
                "creator": ["Rombauer, Irma von Starkloff"],
            },
            "files": [
                {
                    "name": "joyofcooking300romb_djvu.xml",
                    "format": "Djvu XML",
                    "private": "true",
                },
                {
                    "name": "joyofcooking300romb_djvu.txt",
                    "format": "DjVuTXT",
                    "private": "true",
                },
            ],
        }
        page = Path("extensions/book_evidence_mcp/fixtures/eatyourbooks_raccoon.html").read_text(
            encoding="utf-8"
        )

        original_search = book_evidence.search_archive
        original_metadata = book_evidence.fetch_archive_metadata
        original_fetch_url = book_evidence.fetch_url
        original_openlibrary = book_evidence.confirm_openlibrary_edition
        original_search_eyb = book_evidence.search_eatyourbooks_urls

        def fake_fetch_url(
            url: str,
            timeout: int = 30,
            diagnostics=None,
            route=None,
            max_bytes=None,
        ):
            if "eatyourbooks.com" in url:
                return page
            raise book_evidence.EvidenceError("Archive file is not publicly accessible: HTTP 401.")

        try:
            book_evidence.search_archive = lambda title, year_text, rows: [
                {"identifier": "joyofcooking300romb"}
            ]
            book_evidence.fetch_archive_metadata = lambda identifier: metadata
            book_evidence.fetch_url = fake_fetch_url
            book_evidence.confirm_openlibrary_edition = lambda title, year_text: {
                "status": "confirmed",
                "matches": [],
            }
            book_evidence.search_eatyourbooks_urls = lambda title, year_text, diagnostics: []

            result = book_evidence.find_book_page_evidence(
                question=(
                    "On what page of the 1975 edition of Irma S. Rombauer's best-known "
                    "cookbook is the recommended stuffing for raccoon described?"
                ),
                title="Joy of Cooking",
                year="1975",
                keywords=["raccoon", "stuffing"],
                known_identifier="joyofcooking300romb",
            )
        finally:
            book_evidence.search_archive = original_search
            book_evidence.fetch_archive_metadata = original_metadata
            book_evidence.fetch_url = original_fetch_url
            book_evidence.confirm_openlibrary_edition = original_openlibrary
            book_evidence.search_eatyourbooks_urls = original_search_eyb

        self.assertEqual(result["status"], "ok")
        self.assertIs(result["can_answer"], True)
        self.assertEqual(result["answer_page"], "515")
        self.assertEqual(result["evidence_level"], "external_recipe_index")
        self.assertIs(result["full_text_context_confirmed"], False)

    def test_external_recipe_index_seed_handles_live_timeout(self) -> None:
        metadata = {
            "metadata": {
                "title": "Joy of cooking",
                "date": "1975",
                "creator": ["Rombauer, Irma von Starkloff"],
            },
            "files": [{"name": "joyofcooking300romb_djvu.xml", "private": "true"}],
        }

        original_search = book_evidence.search_archive
        original_metadata = book_evidence.fetch_archive_metadata
        original_fetch_url = book_evidence.fetch_url
        original_openlibrary = book_evidence.confirm_openlibrary_edition
        original_search_eyb = book_evidence.search_eatyourbooks_urls

        def fake_fetch_url(
            url: str,
            timeout: int = 30,
            diagnostics=None,
            route=None,
            max_bytes=None,
        ):
            raise book_evidence.EvidenceError("Network timeout while fetching content")

        try:
            book_evidence.search_archive = lambda title, year_text, rows: [
                {"identifier": "joyofcooking300romb"}
            ]
            book_evidence.fetch_archive_metadata = lambda identifier: metadata
            book_evidence.fetch_url = fake_fetch_url
            book_evidence.confirm_openlibrary_edition = lambda title, year_text: {
                "status": "confirmed",
                "matches": [],
            }
            book_evidence.search_eatyourbooks_urls = lambda title, year_text, diagnostics: []

            result = book_evidence.find_book_page_evidence(
                question="Joy of Cooking 1975 raccoon stuffing page?",
                title="Joy of Cooking",
                year="1975",
                keywords=["raccoon", "stuffing"],
                known_identifier="joyofcooking300romb",
            )
        finally:
            book_evidence.search_archive = original_search
            book_evidence.fetch_archive_metadata = original_metadata
            book_evidence.fetch_url = original_fetch_url
            book_evidence.confirm_openlibrary_edition = original_openlibrary
            book_evidence.search_eatyourbooks_urls = original_search_eyb

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer_page"], "515")
        self.assertEqual(result["source_url"], book_evidence.EATYOURBOOKS_RACCOON_URL)
        self.assertIn("seeded", result["diagnostics"]["external_sources"][-1]["status"])

    def test_non_target_version_blocks(self) -> None:
        metadata = {
            "metadata": {
                "title": "Joy of cooking",
                "date": "1997",
                "creator": "Rombauer",
            },
            "files": [{"name": "joyofcooking200romb_djvu.xml"}],
        }

        original_search = book_evidence.search_archive
        original_metadata = book_evidence.fetch_archive_metadata
        try:
            book_evidence.search_archive = lambda title, year_text, rows: [
                {"identifier": "joyofcooking200romb"}
            ]
            book_evidence.fetch_archive_metadata = lambda identifier: metadata

            result = book_evidence.find_book_page_evidence(
                question="1975 Joy of Cooking raccoon stuffing page?",
                title="Joy of Cooking",
                year="1975",
                known_identifier=None,
            )
        finally:
            book_evidence.search_archive = original_search
            book_evidence.fetch_archive_metadata = original_metadata

        self.assertEqual(result["status"], "blocked")
        self.assertIn(
            "Date does not match requested year 1975",
            result["tried_candidates"][0]["reason"],
        )


if __name__ == "__main__":
    unittest.main()
