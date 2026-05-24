from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from app.agent_dispatcher.domain.plan.action.skill.mcp.engine import MCPEngine
from app.cosight.agent.planner import final_answer_guard
from app.cosight.agent.planner.task_plannr_agent import TaskPlannerAgent
from extensions.youtube_music_mcp import audio_event_match
from extensions.youtube_music_mcp import audit_latest_music_plan
from extensions.youtube_music_mcp import visual_localization
from extensions.youtube_music_mcp import vision_client
from extensions.youtube_music_mcp import youtube_music


class YouTubeMusicTests(unittest.TestCase):
    def test_planner_guard_extracts_single_success(self) -> None:
        plan = {
            "step_tool_calls": {
                "__global_tools__": [
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps(
                            {
                                "status": "ok",
                                "final_answer": "Target Song, Target Artist",
                                "localized_event_timestamp_seconds": 2100.09,
                                "music_change_verified": True,
                                "writer_source": "AudD artist fallback",
                            }
                        ),
                        "timestamp": "2026-05-22 10:18:20",
                    }
                ]
            }
        }

        result = final_answer_guard.extract_latest_youtube_music_final_answer(plan)

        self.assertIsNotNone(result)
        self.assertEqual(result["final_answer"], "Target Song, Target Artist")
        self.assertEqual(result["localized_event_timestamp_seconds"], 2100.09)
        self.assertTrue(result["music_change_verified"])

    def test_planner_guard_prefers_later_ok_after_blocked(self) -> None:
        plan = {
            "step_tool_calls": {
                "__global_tools__": [
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "blocked", "final_answer": ""}),
                    },
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "ok", "final_answer": "Later Song, Later Artist"}),
                    },
                ]
            }
        }

        result = final_answer_guard.extract_latest_youtube_music_final_answer(plan)

        self.assertIsNotNone(result)
        self.assertEqual(result["final_answer"], "Later Song, Later Artist")

    def test_planner_guard_uses_last_success_when_multiple_ok(self) -> None:
        plan = {
            "step_tool_calls": {
                "step one": [
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "ok", "final_answer": "First Song, First Artist"}),
                    }
                ],
                "__global_tools__": [
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "ok", "final_answer": "Final Song, Final Artist"}),
                    }
                ],
            }
        }

        result = final_answer_guard.extract_latest_youtube_music_final_answer(plan)

        self.assertIsNotNone(result)
        self.assertEqual(result["final_answer"], "Final Song, Final Artist")

    def test_planner_guard_ignores_invalid_or_blocked_results(self) -> None:
        plan = {
            "step_tool_calls": {
                "__global_tools__": [
                    {"tool_name": "identify_youtube_music", "tool_result": "{not json"},
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "blocked", "final_answer": ""}),
                    },
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "ok", "final_answer": ""}),
                    },
                ]
            }
        }

        self.assertIsNone(final_answer_guard.extract_latest_youtube_music_final_answer(plan))

    def test_finalize_plan_uses_youtube_music_guard_before_llm_summary(self) -> None:
        class FakePlan:
            def __init__(self) -> None:
                self.result = ""
                self.step_tool_calls = {
                    "__global_tools__": [
                        {
                            "tool_name": "identify_youtube_music",
                            "tool_result": json.dumps(
                                {
                                    "status": "ok",
                                    "final_answer": "Guarded Song, Guarded Artist",
                                }
                            ),
                        }
                    ]
                }

            def set_plan_result(self, result: str) -> None:
                self.result = result

            def format(self) -> str:
                return "fake plan"

        agent = TaskPlannerAgent.__new__(TaskPlannerAgent)
        agent.plan = FakePlan()
        agent.history = []
        agent.llm = mock.Mock()

        with mock.patch(
            "app.cosight.agent.planner.task_plannr_agent.plan_report_event_manager.publish"
        ) as publish:
            result = agent.finalize_plan("What song?", "SONG NAME, ARTIST NAME")

        self.assertEqual(agent.plan.result, "Guarded Song, Guarded Artist")
        self.assertIn("Summary:\nGuarded Song, Guarded Artist", result)
        agent.llm.chat_to_llm.assert_not_called()
        publish.assert_called_once()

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

    def test_blocks_when_visual_config_missing_for_required_localization(self) -> None:
        with (
            mock.patch.dict(
                os.environ,
                {
                    "AUDD_API_TOKEN": "token",
                    "AUDD_TOKEN": "",
                    "VISION_API_KEY": "",
                    "VISION_API_BASE_URL": "",
                    "VISION_MODEL_NAME": "",
                },
                clear=False,
            ),
            mock.patch.object(
                youtube_music,
                "extract_youtube_metadata",
                return_value={"title": "Video", "duration": 1800, "uploader": "Uploader"},
            ),
            mock.patch.object(youtube_music, "collect_textual_evidence", return_value=[]),
            mock.patch.object(youtube_music, "download_youtube_audio") as download_audio,
        ):
            result = youtube_music.identify_youtube_music(
                "https://www.youtube.com/watch?v=zNM7OtnJFvU",
                "What song starts after the first jump?",
                event_hint="after the first jump onto the smiling cloud blocks",
            )

        self.assertEqual(result["status"], "blocked")
        self.assertIn("Visual localization is required", " ".join(result["diagnostics"]))
        download_audio.assert_not_called()

    def test_visual_event_limits_audd_scan_to_near_timestamp(self) -> None:
        localization = {
            "event_timestamp_seconds": 1234.0,
            "first_cloud_jump_timestamp_seconds": 1234.0,
            "confidence": 0.91,
            "evidence": [{"source": "vision_model", "event_found": True}],
            "visual_backend": "vision-test-model",
            "level_2000_verified": True,
            "smiling_cloud_blocks_verified": True,
            "first_jump_onto_cloud_blocks_verified": True,
            "level_timeline": [{"timestamp_seconds": 1200, "count": 2000}],
            "level_2000_window": {"start_seconds": 1200, "end_seconds": 1260},
            "best_candidates": [],
        }
        audd_result = {"title": "Target Song", "artist": "Target Artist"}
        audd_evidence = {
            "source": "AudD",
            "clip_start_seconds": 1236,
            "clip_seconds": 18,
            "title": "Target Song",
            "artist": "Target Artist",
            "event_to_audio_delta_seconds": 2.0,
        }
        audio_match = {
            "status": "ok",
            "audd_result": audd_result,
            "audd_evidence": audd_evidence,
            "pre_event_audio": [{"phase": "pre", "identified": False}],
            "post_event_audio": [{"phase": "post", "identified": True, "title": "Target Song"}],
            "music_change_verified": True,
        }

        with (
            mock.patch.dict(
                os.environ,
                {
                    "AUDD_API_TOKEN": "token",
                    "VISION_API_KEY": "vision-token",
                    "VISION_API_BASE_URL": "https://vision.example",
                    "VISION_MODEL_NAME": "vision-test-model",
                },
                clear=False,
            ),
            mock.patch.object(
                youtube_music,
                "extract_youtube_metadata",
                return_value={"title": "Video", "duration": 2000, "uploader": "Uploader"},
            ),
            mock.patch.object(youtube_music, "collect_textual_evidence", return_value=[]),
            mock.patch.object(youtube_music, "localize_video_event_with_vision", return_value=localization),
            mock.patch.object(youtube_music, "download_youtube_audio", return_value=({"duration": 2000}, "audio.webm")),
            mock.patch.object(youtube_music, "find_ffmpeg", return_value="ffmpeg"),
            mock.patch.object(youtube_music, "recognize_event_music_change", return_value=audio_match) as event_audio,
            mock.patch.object(youtube_music, "recognize_from_audio") as old_scan,
            mock.patch.object(youtube_music, "resolve_writer_or_artist", return_value=("Target Writer", "mock writer", 0.88)),
        ):
            result = youtube_music.identify_youtube_music(
                "https://www.youtube.com/watch?v=zNM7OtnJFvU",
                "What song starts after the first jump?",
                event_hint="after the first jump onto the smiling cloud blocks",
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["final_answer"], "Target Song, Target Writer")
        self.assertEqual(result["localized_event_timestamp_seconds"], 1234.0)
        self.assertEqual(result["audio_match_timestamp_seconds"], 1236)
        self.assertTrue(result["music_change_verified"])
        event_audio.assert_called_once()
        self.assertEqual(event_audio.call_args.kwargs["event_timestamp_seconds"], 1234.0)
        old_scan.assert_not_called()

    def test_low_confidence_visual_localization_blocks_before_audio(self) -> None:
        localization = {
            "event_timestamp_seconds": 100.0,
            "confidence": 0.31,
            "evidence": [{"source": "vision_model", "event_found": False}],
            "visual_backend": "vision-test-model",
        }

        with (
            mock.patch.dict(
                os.environ,
                {
                    "AUDD_API_TOKEN": "token",
                    "VISION_API_KEY": "vision-token",
                    "VISION_API_BASE_URL": "https://vision.example",
                    "VISION_MODEL_NAME": "vision-test-model",
                },
                clear=False,
            ),
            mock.patch.object(
                youtube_music,
                "extract_youtube_metadata",
                return_value={"title": "Video", "duration": 2000, "uploader": "Uploader"},
            ),
            mock.patch.object(youtube_music, "collect_textual_evidence", return_value=[]),
            mock.patch.object(youtube_music, "localize_video_event_with_vision", return_value=localization),
            mock.patch.object(youtube_music, "download_youtube_audio") as download_audio,
        ):
            result = youtube_music.identify_youtube_music(
                "https://www.youtube.com/watch?v=zNM7OtnJFvU",
                "What song starts after the first jump?",
                event_hint="after the first jump onto the smiling cloud blocks",
            )

        self.assertEqual(result["status"], "blocked")
        self.assertLess(result["localization_confidence"], 0.72)
        download_audio.assert_not_called()

    def test_same_song_before_and_after_visual_event_blocks(self) -> None:
        localization = {
            "event_timestamp_seconds": 100.0,
            "first_cloud_jump_timestamp_seconds": 100.0,
            "confidence": 0.9,
            "evidence": [{"source": "vision_model", "event_found": True}],
            "visual_backend": "vision-test-model",
            "level_2000_verified": True,
            "smiling_cloud_blocks_verified": True,
            "first_jump_onto_cloud_blocks_verified": True,
            "level_timeline": [{"timestamp_seconds": 100, "count": 2000}],
            "level_2000_window": {"start_seconds": 80, "end_seconds": 130},
        }
        audio_match = {
            "status": "blocked",
            "blocked_stage": "music_change_verification",
            "why_not_answerable": "The same song was identified before and after the visual event.",
            "pre_event_audio": [{"phase": "pre", "track_key": "same song performer"}],
            "post_event_audio": [{"phase": "post", "track_key": "same song performer"}],
            "music_change_verified": False,
            "audd_result": None,
            "audd_evidence": None,
        }

        with (
            mock.patch.dict(
                os.environ,
                {
                    "AUDD_API_TOKEN": "token",
                    "VISION_API_KEY": "vision-token",
                    "VISION_API_BASE_URL": "https://vision.example",
                    "VISION_MODEL_NAME": "vision-test-model",
                },
                clear=False,
            ),
            mock.patch.object(
                youtube_music,
                "extract_youtube_metadata",
                return_value={"title": "Video", "duration": 2000, "uploader": "Uploader"},
            ),
            mock.patch.object(youtube_music, "collect_textual_evidence", return_value=[]),
            mock.patch.object(youtube_music, "localize_video_event_with_vision", return_value=localization),
            mock.patch.object(youtube_music, "download_youtube_audio", return_value=({"duration": 2000}, "audio.webm")),
            mock.patch.object(youtube_music, "find_ffmpeg", return_value="ffmpeg"),
            mock.patch.object(youtube_music, "recognize_event_music_change", return_value=audio_match),
            mock.patch.object(youtube_music, "resolve_writer_or_artist") as resolve_writer,
        ):
            result = youtube_music.identify_youtube_music(
                "https://www.youtube.com/watch?v=zNM7OtnJFvU",
                "What song starts after the first jump?",
                event_hint="after the first jump onto the smiling cloud blocks",
            )

        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["blocked_stage"], "music_change_verification")
        self.assertFalse(result["music_change_verified"])
        self.assertIn("same song", result["why_not_answerable"])
        resolve_writer.assert_not_called()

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

    def test_level_timeline_estimates_2000_window_from_nearby_counts(self) -> None:
        observations = [
            {"timestamp_seconds": 100.0, "level_count": 1998, "confidence": 0.8, "visual_summary": "1998"},
            {"timestamp_seconds": 220.0, "level_count": 2001, "confidence": 0.8, "visual_summary": "2001"},
        ]
        timeline = visual_localization.build_level_timeline(observations)
        windows = visual_localization.estimate_level_2000_windows(timeline, duration=500)
        self.assertEqual([item["count"] for item in timeline], [1998, 2001])
        self.assertTrue(any("interpolated" in window["reason"] for window in windows))

    def test_cloud_seen_without_2000_level_blocks_localization(self) -> None:
        def fake_extract(**kwargs):
            if kwargs["prefix"] == "coarse":
                return [{"path": "coarse.jpg", "window_start_seconds": 0, "window_end_seconds": 180, "frame_timestamps_seconds": [0, 15], "window_reason": "coarse"}]
            return []

        def fake_vision(*args, **kwargs):
            return {
                "observations": [
                    {
                        "timestamp_seconds": 120,
                        "level_count": 1989,
                        "saw_smiling_cloud_blocks": True,
                        "saw_mario_on_or_near_cloud_blocks": True,
                        "confidence": 0.85,
                        "visual_summary": "clouds but level 1989",
                    }
                ]
            }

        with mock.patch.object(visual_localization, "extract_contact_sheets", side_effect=fake_extract):
            result = visual_localization.localize_from_video(
                ffmpeg="ffmpeg",
                video_path="video.mp4",
                duration=300,
                question="song after cloud jump",
                event_hint="after first jump onto clouds",
                visual_scan_seconds=300,
                frame_interval_seconds=2,
                temp_dir=".",
                diagnostics=[],
                vision_config={"model": "vision-test", "api_key": "x", "base_url": "https://vision"},
                call_vision=fake_vision,
            )

        self.assertEqual(result["blocked_stage"], "level_2000_localization")
        self.assertTrue(result["smiling_cloud_blocks_verified"])
        self.assertFalse(result["level_2000_verified"])

    def test_2000_level_without_first_cloud_jump_blocks_localization(self) -> None:
        def fake_extract(**kwargs):
            if kwargs["prefix"] == "coarse":
                return [{"path": "coarse.jpg", "window_start_seconds": 0, "window_end_seconds": 180, "frame_timestamps_seconds": [0, 15], "window_reason": "coarse"}]
            return [{"path": "fine.jpg", "window_start_seconds": 90, "window_end_seconds": 160, "frame_timestamps_seconds": [100, 101], "window_reason": "fine"}]

        def fake_vision(*args, **kwargs):
            prompt = kwargs["prompt"]
            if "observations" in prompt:
                return {"observations": [{"timestamp_seconds": 120, "level_count": 2000, "confidence": 0.9, "visual_summary": "level 2000"}]}
            return {
                "event_found": False,
                "event_timestamp_seconds": None,
                "confidence": 0.7,
                "level_2000_verified": True,
                "smiling_cloud_blocks_verified": True,
                "first_jump_onto_cloud_blocks_verified": False,
                "evidence": "clouds visible, but no first jump",
            }

        with mock.patch.object(visual_localization, "extract_contact_sheets", side_effect=fake_extract):
            result = visual_localization.localize_from_video(
                ffmpeg="ffmpeg",
                video_path="video.mp4",
                duration=300,
                question="song after cloud jump",
                event_hint="after first jump onto clouds",
                visual_scan_seconds=300,
                frame_interval_seconds=1,
                temp_dir=".",
                diagnostics=[],
                vision_config={"model": "vision-test", "api_key": "x", "base_url": "https://vision"},
                call_vision=fake_vision,
            )

        self.assertEqual(result["blocked_stage"], "cloud_jump_localization")
        self.assertTrue(result["level_2000_verified"])
        self.assertTrue(result["smiling_cloud_blocks_verified"])
        self.assertFalse(result["first_jump_onto_cloud_blocks_verified"])

    def test_audio_event_match_blocks_conflicting_post_event_songs(self) -> None:
        def fake_cut(*args, **kwargs):
            return None

        def fake_audd(path, token):
            if "post_100" in path:
                return {"title": "Song A", "artist": "Artist"}
            if "post_104" in path:
                return {"title": "Song B", "artist": "Artist"}
            return None

        result = audio_event_match.recognize_event_music_change(
            audio_path="audio.webm",
            duration=200,
            token="token",
            event_timestamp_seconds=100,
            clip_seconds=18,
            temp_dir=".",
            diagnostics=[],
            ffmpeg="ffmpeg",
            cut_audio_clip=fake_cut,
            call_audd=fake_audd,
        )
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["blocked_stage"], "audio_recognition")
        self.assertIn("conflicting", result["why_not_answerable"])

    def test_audio_event_match_succeeds_for_new_post_event_song(self) -> None:
        def fake_cut(*args, **kwargs):
            return None

        def fake_audd(path, token):
            if "pre_" in path:
                return None
            return {"title": "New Song", "artist": "New Artist", "song_link": "https://example"}

        result = audio_event_match.recognize_event_music_change(
            audio_path="audio.webm",
            duration=200,
            token="token",
            event_timestamp_seconds=100,
            clip_seconds=18,
            temp_dir=".",
            diagnostics=[],
            ffmpeg="ffmpeg",
            cut_audio_clip=fake_cut,
            call_audd=fake_audd,
        )
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["music_change_verified"])
        self.assertEqual(result["audd_result"]["title"], "New Song")

    def test_vision_client_retries_ssl_failure(self) -> None:
        class FakeResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "{\"ok\": true}"}}]}

        session = mock.Mock()
        session.post.side_effect = [Exception("SSLEOFError"), FakeResponse()]
        diagnostics: list[str] = []
        with mock.patch.object(vision_client.time, "sleep", return_value=None):
            result = vision_client.call_vision_json(
                {"api_key": "key", "base_url": "https://vision.example/v1", "model": "vision"},
                image_path=__file__,
                prompt="Return JSON",
                diagnostics=diagnostics,
                session=session,
            )
        self.assertEqual(result, {"ok": True})
        self.assertEqual(session.post.call_count, 2)

    def test_vision_client_extracts_fenced_json_and_wrapped_text(self) -> None:
        result = vision_client.extract_json_object(
            "Here is the requested payload.\n```json\n{\"event_found\": true, \"confidence\": 0.9}\n```\nDone."
        )
        self.assertEqual(result, {"event_found": True, "confidence": 0.9})

    def test_vision_client_wraps_top_level_observation_arrays(self) -> None:
        result = vision_client.extract_json_object(
            '[{"timestamp_seconds": 1965, "level_count": "Levels completed: 1999"}]'
        )
        self.assertEqual(result["observations"][0]["timestamp_seconds"], 1965)

    def test_completed_1999_then_2000_marks_playing_level_2000_context(self) -> None:
        observations = [
            {
                "timestamp_seconds": 1965.0,
                "level_count": 1999,
                "completed_level_count": 1999,
                "playing_level_candidate": 2000,
                "confidence": 0.98,
                "visual_summary": "Levels completed: 1999 while Mario jumps on the clouds.",
            },
            {
                "timestamp_seconds": 2010.0,
                "level_count": 2000,
                "completed_level_count": 2000,
                "playing_level_candidate": 2001,
                "confidence": 0.97,
                "visual_summary": "Result screen: Levels completed: 2000.",
            },
        ]
        timeline = visual_localization.build_level_timeline(observations)
        context = visual_localization.completed_level_counter_context(timeline)
        windows = visual_localization.estimate_level_2000_windows(timeline, duration=2234)

        self.assertIsNotNone(context)
        self.assertEqual(context["playing_level_candidate"], 2000)
        self.assertTrue(visual_localization.observation_is_playing_level_2000(observations[0], context))
        self.assertTrue(any("playing level 2000" in window["reason"] for window in windows))

    def test_coarse_cloud_jump_candidate_triggers_micro_scan(self) -> None:
        prefixes: list[str] = []

        def fake_extract(**kwargs):
            prefix = kwargs["prefix"]
            prefixes.append(prefix)
            if prefix == "coarse":
                return [
                    {
                        "path": "coarse.jpg",
                        "window_start_seconds": 1950,
                        "window_end_seconds": 2130,
                        "frame_timestamps_seconds": [1950, 1965, 1980, 2010],
                        "window_reason": "coarse",
                    }
                ]
            window = kwargs["windows"][0]
            return [
                {
                    "path": f"{prefix}.jpg",
                    "window_start_seconds": window["start_seconds"],
                    "window_end_seconds": window["end_seconds"],
                    "frame_timestamps_seconds": [1964.5, 1965.0, 1965.5],
                    "window_reason": window["reason"],
                    "candidate_context": window.get("candidate_context"),
                    "completed_level_counter_context": window.get("completed_level_counter_context"),
                }
            ]

        def fake_vision(*args, **kwargs):
            prompt = kwargs["prompt"]
            if "key observations" in prompt:
                return {
                    "observations": [
                        {
                            "timestamp_seconds": 1950,
                            "level_count": "Levels completed: 1999",
                            "saw_smiling_cloud_blocks": True,
                            "visual_summary": "Mario approaches cloud blocks; Levels completed: 1999.",
                            "confidence": 0.95,
                        },
                        {
                            "timestamp_seconds": 1965,
                            "level_count": "Levels completed: 1999",
                            "saw_smiling_cloud_blocks": True,
                            "saw_mario_on_or_near_cloud_blocks": True,
                            "saw_first_jump_onto_cloud_blocks": True,
                            "visual_summary": "Mario lands on the first smiling cloud block; Levels completed: 1999.",
                            "confidence": 0.98,
                        },
                        {
                            "timestamp_seconds": 2010,
                            "level_count": "Levels completed: 2000",
                            "visual_summary": "Clear screen: Levels completed: 2000.",
                            "confidence": 0.97,
                        },
                    ]
                }
            self.assertIn("Coarse candidate context", prompt)
            return {
                "event_found": True,
                "event_timestamp_seconds": 1965.0,
                "confidence": 0.93,
                "playing_level_2000_verified": True,
                "smiling_cloud_blocks_verified": True,
                "first_jump_onto_cloud_blocks_verified": True,
                "evidence": "Micro scan shows Mario landing on the first smiling cloud block.",
            }

        with mock.patch.object(visual_localization, "extract_contact_sheets", side_effect=fake_extract):
            result = visual_localization.localize_from_video(
                ffmpeg="ffmpeg",
                video_path="video.mp4",
                duration=2234,
                question="song after cloud jump in the 2,000th level",
                event_hint="after first jump onto smiling cloud blocks",
                visual_scan_seconds=2234,
                frame_interval_seconds=2,
                temp_dir=".",
                diagnostics=[],
                vision_config={"model": "vision-test", "api_key": "x", "base_url": "https://vision"},
                call_vision=fake_vision,
            )

        self.assertEqual(result["event_timestamp_seconds"], 1965.0)
        self.assertTrue(result["playing_level_2000_verified"])
        self.assertEqual(result["coarse_candidate_timestamp_seconds"], 1965)
        self.assertIn("micro", prefixes)
        self.assertTrue(result["micro_scan_evidence"])

    def test_audit_flags_blocked_music_false_completion(self) -> None:
        plan = {
            "progress": {"completed": 5, "blocked": 0},
            "result": "<｜｜DSML｜｜tool_calls>bad</｜｜DSML｜｜tool_calls>",
            "step_tool_calls": {
                "__global_tools__": [
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "blocked", "final_answer": ""}),
                    }
                ]
            },
        }
        result = audit_latest_music_plan.audit_plan(plan)
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["all_identify_blocked"])

    def test_audit_flags_ok_result_missing_from_final_answer(self) -> None:
        plan = {
            "progress": {"completed": 5, "blocked": 0},
            "result": "I don't have tools to access YouTube or analyze video/audio content.",
            "step_tool_calls": {
                "__global_tools__": [
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps(
                            {
                                "status": "ok",
                                "final_answer": (
                                    "Slide Race 64 (Bitcrushed Old Speaker Lofi Mix), Nostalgiacore"
                                ),
                            }
                        ),
                    }
                ]
            },
        }

        result = audit_latest_music_plan.audit_plan(plan)

        self.assertEqual(result["status"], "failed")
        self.assertIn(
            "final result does not include the latest ok identify_youtube_music final_answer",
            result["failures"],
        )
        self.assertIn(
            "final result denies tool access despite an ok identify_youtube_music result",
            result["failures"],
        )

    def test_audit_accepts_ok_result_used_as_final_answer(self) -> None:
        final_answer = "Slide Race 64 (Bitcrushed Old Speaker Lofi Mix), Nostalgiacore"
        plan = {
            "progress": {"completed": 5, "blocked": 0},
            "result": final_answer,
            "step_tool_calls": {
                "__global_tools__": [
                    {
                        "tool_name": "identify_youtube_music",
                        "tool_result": json.dumps({"status": "ok", "final_answer": final_answer}),
                    }
                ]
            },
        }

        result = audit_latest_music_plan.audit_plan(plan)

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["any_identify_ok"])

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
