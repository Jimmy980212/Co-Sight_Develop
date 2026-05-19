from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from app.agent_dispatcher.domain.plan.action.skill.mcp.engine import MCPEngine
from extensions.youtube_music_mcp import youtube_music


class YouTubeMusicTests(unittest.TestCase):
    def test_parse_youtube_id_common_urls(self) -> None:
        self.assertEqual(
            youtube_music.parse_youtube_id("https://www.youtube.com/watch?v=zNM7OtnJFvU"),
            "zNM7OtnJFvU",
        )
        self.assertEqual(
            youtube_music.parse_youtube_id("https://youtu.be/zNM7OtnJFvU?t=40"),
            "zNM7OtnJFvU",
        )
        self.assertEqual(
            youtube_music.parse_youtube_id("https://www.youtube.com/shorts/zNM7OtnJFvU"),
            "zNM7OtnJFvU",
        )

    def test_uses_cookie_file_when_configured(self) -> None:
        opts = youtube_music.build_yt_dlp_options(cookiefile="C:/tmp/cookies.txt")
        self.assertEqual(opts["cookiefile"], "C:/tmp/cookies.txt")
        self.assertTrue(opts["noprogress"])
        self.assertIn("logger", opts)

    def test_uses_legacy_youtube_cookie_env_name(self) -> None:
        cookie_path = Path("tmp_test_youtube_cookies.txt").resolve()
        cookie_path.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
        try:
            with mock.patch.dict(
                os.environ,
                {"YT_COOKIES_PATH": "", "YOUTUBE_COOKIES_FILE": str(cookie_path)},
                clear=False,
            ):
                self.assertEqual(youtube_music.get_cookiefile([]), str(cookie_path))
        finally:
            cookie_path.unlink(missing_ok=True)

    def test_blocks_cleanly_when_audd_token_missing(self) -> None:
        with mock.patch.dict(os.environ, {"AUDD_API_TOKEN": "", "AUDD_TOKEN": ""}, clear=False):
            result = youtube_music.identify_youtube_music(
                "https://www.youtube.com/watch?v=zNM7OtnJFvU",
                "What song is this?",
            )
        self.assertEqual(result["status"], "blocked")
        self.assertIn("AUDD_API_TOKEN", result["diagnostics"][0])
        self.assertEqual(result["final_answer"], "")

    def test_normalizes_artist_name_to_ascii_without_special_chars(self) -> None:
        self.assertEqual(youtube_music.normalize_ascii_name("Beyonce & Reneé O'Connor"), "Beyonce Renee O Connor")

    def test_prefers_composer_over_performer_when_metadata_has_writer(self) -> None:
        result = {
            "title": "Example Song",
            "artist": "Example Performer",
            "metadata": {"composer": "Jane Composer"},
        }
        diagnostics: list[str] = []
        writer, source, confidence = youtube_music.resolve_writer_or_artist(
            "Example Song",
            "Example Performer",
            result,
            diagnostics,
            query_external=False,
        )
        self.assertEqual(writer, "Jane Composer")
        self.assertIn("composer", source or "")
        self.assertGreater(confidence, 0.9)

    def test_success_result_final_answer_format(self) -> None:
        result = youtube_music.success_result(
            song_name="Athletic Theme",
            artist_name="Koji Kondo",
            writer_source="AudD metadata field composer",
            confidence=0.9,
            evidence=[],
            diagnostics=[],
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["final_answer"], "Athletic Theme, Koji Kondo")
        json.dumps(result)

    def test_mcp_contract_lists_identify_tool(self) -> None:
        async def run_contract():
            return await MCPEngine.get_mcp_tools(
                "youtube_music_mcp_test",
                {
                    "command": sys.executable,
                    "args": ["extensions/youtube_music_mcp/server.py"],
                    "cwd": ".",
                    "encoding": "utf-8",
                    "encoding_error_handler": "replace",
                },
            )

        tools = asyncio.run(run_contract())
        names = {tool.name for tool in tools}
        self.assertIn("identify_youtube_music", names)


if __name__ == "__main__":
    unittest.main()
