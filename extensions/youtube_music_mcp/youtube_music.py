from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import requests

try:
    from .audio_event_match import recognize_event_music_change
    from .vision_client import get_vision_config as get_event_vision_config
    from .visual_localization import localize_from_video
except ImportError:  # pragma: no cover - direct MCP server execution path
    from audio_event_match import recognize_event_music_change
    from vision_client import get_vision_config as get_event_vision_config
    from visual_localization import localize_from_video


AUDD_ENDPOINT = "https://api.audd.io/"
USER_AGENT = "Co-Sight YouTube Music MCP/1.0 (music evidence tool)"
MUSICBRAINZ_BASE = "https://musicbrainz.org/ws/2"
VISION_CONFIDENCE_THRESHOLD = 0.72
AUDIO_ALIGNMENT_TOLERANCE_SECONDS = 45


class QuietYtDlpLogger:
    def debug(self, message: str) -> None:
        pass

    def info(self, message: str) -> None:
        pass

    def warning(self, message: str) -> None:
        pass

    def error(self, message: str) -> None:
        pass


try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


class MusicIdentificationError(RuntimeError):
    """Raised when the tool cannot safely continue a recognition step."""


def result_to_text(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2)


def parse_youtube_id(video_url: str) -> str | None:
    """Extract an 11-character YouTube id from common URL shapes."""

    if not video_url:
        return None
    parsed = urlparse(video_url.strip())
    host = parsed.netloc.lower().removeprefix("www.")

    if host in {"youtu.be"}:
        candidate = parsed.path.strip("/").split("/")[0]
        return candidate if _looks_like_youtube_id(candidate) else None

    if host.endswith("youtube.com") or host.endswith("youtube-nocookie.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
            return candidate if candidate and _looks_like_youtube_id(candidate) else None
        for prefix in ("/shorts/", "/embed/", "/live/"):
            if parsed.path.startswith(prefix):
                candidate = parsed.path[len(prefix) :].split("/")[0]
                return candidate if _looks_like_youtube_id(candidate) else None

    match = re.search(r"(?<![A-Za-z0-9_-])([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])", video_url)
    return match.group(1) if match else None


def _looks_like_youtube_id(value: str | None) -> bool:
    return bool(value and re.fullmatch(r"[A-Za-z0-9_-]{11}", value))


def normalize_ascii_name(name: str | None) -> str:
    """Normalize a person/artist name to plain ASCII with no special chars."""

    if not name:
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    ascii_text = re.sub(r"[^A-Za-z0-9 ]+", " ", ascii_text)
    return re.sub(r"\s+", " ", ascii_text).strip()


def make_final_answer(song_name: str, artist_name: str, preferred_format: str) -> str:
    """Format the final answer. The supported public format is comma-separated."""

    clean_song = re.sub(r"\s+", " ", song_name or "").strip()
    clean_artist = normalize_ascii_name(artist_name)
    if not clean_song or not clean_artist:
        return ""
    return f"{clean_song}, {clean_artist}"


def block_result(
    reason: str,
    diagnostics: list[str] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    *,
    song_name: str | None = None,
    artist_name_ascii: str | None = None,
    localized_event_timestamp_seconds: int | float | None = None,
    localization_confidence: int | float | None = None,
    localization_evidence: list[dict[str, Any]] | None = None,
    audio_match_timestamp_seconds: int | float | None = None,
    event_to_audio_delta_seconds: int | float | None = None,
    visual_backend: str | None = None,
    blocked_stage: str | None = None,
    why_not_answerable: str | None = None,
    best_candidates: list[dict[str, Any]] | None = None,
    level_timeline: list[dict[str, Any]] | None = None,
    level_2000_window: dict[str, Any] | None = None,
    first_cloud_jump_timestamp_seconds: int | float | None = None,
    playing_level_2000_verified: bool = False,
    completed_level_counter_context: dict[str, Any] | None = None,
    coarse_candidate_timestamp_seconds: int | float | None = None,
    micro_scan_evidence: list[dict[str, Any]] | None = None,
    visual_parse_failures: int = 0,
    pre_event_audio: list[dict[str, Any]] | None = None,
    post_event_audio: list[dict[str, Any]] | None = None,
    music_change_verified: bool = False,
) -> dict[str, Any]:
    combined_diagnostics = list(diagnostics or [])
    if reason and reason not in combined_diagnostics:
        combined_diagnostics.append(reason)
    return {
        "status": "blocked",
        "can_answer": False,
        "final_answer": "",
        "song_name": song_name or "",
        "artist_name_ascii": artist_name_ascii or "",
        "writer_source": "",
        "confidence": 0.0,
        "evidence": evidence or [],
        "localized_event_timestamp_seconds": localized_event_timestamp_seconds,
        "localization_confidence": round(float(localization_confidence or 0.0), 3),
        "localization_evidence": localization_evidence or [],
        "audio_match_timestamp_seconds": audio_match_timestamp_seconds,
        "event_to_audio_delta_seconds": event_to_audio_delta_seconds,
        "visual_backend": visual_backend or "",
        "blocked_stage": blocked_stage or "",
        "why_not_answerable": why_not_answerable or reason,
        "best_candidates": best_candidates or [],
        "level_timeline": level_timeline or [],
        "level_2000_window": level_2000_window,
        "first_cloud_jump_timestamp_seconds": first_cloud_jump_timestamp_seconds,
        "playing_level_2000_verified": bool(playing_level_2000_verified),
        "completed_level_counter_context": completed_level_counter_context,
        "coarse_candidate_timestamp_seconds": coarse_candidate_timestamp_seconds,
        "micro_scan_evidence": micro_scan_evidence or [],
        "visual_parse_failures": int(visual_parse_failures or 0),
        "pre_event_audio": pre_event_audio or [],
        "post_event_audio": post_event_audio or [],
        "music_change_verified": bool(music_change_verified),
        "diagnostics": combined_diagnostics,
        "recommended_actor_action": (
            "Do not guess. Report that the music could not be verified and include "
            "the blocked reason from diagnostics."
        ),
    }


def success_result(
    *,
    song_name: str,
    artist_name: str,
    writer_source: str,
    confidence: float,
    evidence: list[dict[str, Any]],
    diagnostics: list[str],
    preferred_format: str = "SONG NAME, ARTIST NAME",
    localized_event_timestamp_seconds: int | float | None = None,
    localization_confidence: int | float | None = None,
    localization_evidence: list[dict[str, Any]] | None = None,
    audio_match_timestamp_seconds: int | float | None = None,
    event_to_audio_delta_seconds: int | float | None = None,
    visual_backend: str | None = None,
    blocked_stage: str | None = None,
    why_not_answerable: str | None = None,
    best_candidates: list[dict[str, Any]] | None = None,
    level_timeline: list[dict[str, Any]] | None = None,
    level_2000_window: dict[str, Any] | None = None,
    first_cloud_jump_timestamp_seconds: int | float | None = None,
    playing_level_2000_verified: bool = False,
    completed_level_counter_context: dict[str, Any] | None = None,
    coarse_candidate_timestamp_seconds: int | float | None = None,
    micro_scan_evidence: list[dict[str, Any]] | None = None,
    visual_parse_failures: int = 0,
    pre_event_audio: list[dict[str, Any]] | None = None,
    post_event_audio: list[dict[str, Any]] | None = None,
    music_change_verified: bool = False,
) -> dict[str, Any]:
    artist_name_ascii = normalize_ascii_name(artist_name)
    final_answer = make_final_answer(song_name, artist_name_ascii, preferred_format)
    if not final_answer:
        return block_result(
            "Could not format a verified final answer.",
            diagnostics,
            evidence,
            song_name=song_name,
            artist_name_ascii=artist_name_ascii,
            localized_event_timestamp_seconds=localized_event_timestamp_seconds,
            localization_confidence=localization_confidence,
            localization_evidence=localization_evidence,
            audio_match_timestamp_seconds=audio_match_timestamp_seconds,
            event_to_audio_delta_seconds=event_to_audio_delta_seconds,
            visual_backend=visual_backend,
            best_candidates=best_candidates,
            level_timeline=level_timeline,
            level_2000_window=level_2000_window,
            first_cloud_jump_timestamp_seconds=first_cloud_jump_timestamp_seconds,
            playing_level_2000_verified=playing_level_2000_verified,
            completed_level_counter_context=completed_level_counter_context,
            coarse_candidate_timestamp_seconds=coarse_candidate_timestamp_seconds,
            micro_scan_evidence=micro_scan_evidence,
            visual_parse_failures=visual_parse_failures,
            pre_event_audio=pre_event_audio,
            post_event_audio=post_event_audio,
            music_change_verified=music_change_verified,
        )
    return {
        "status": "ok",
        "can_answer": True,
        "final_answer": final_answer,
        "song_name": song_name.strip(),
        "artist_name_ascii": artist_name_ascii,
        "writer_source": writer_source,
        "confidence": round(max(0.0, min(float(confidence), 1.0)), 3),
        "evidence": evidence,
        "localized_event_timestamp_seconds": localized_event_timestamp_seconds,
        "localization_confidence": round(float(localization_confidence or 0.0), 3),
        "localization_evidence": localization_evidence or [],
        "audio_match_timestamp_seconds": audio_match_timestamp_seconds,
        "event_to_audio_delta_seconds": event_to_audio_delta_seconds,
        "visual_backend": visual_backend or "",
        "blocked_stage": "",
        "why_not_answerable": "",
        "best_candidates": best_candidates or [],
        "level_timeline": level_timeline or [],
        "level_2000_window": level_2000_window,
        "first_cloud_jump_timestamp_seconds": first_cloud_jump_timestamp_seconds,
        "playing_level_2000_verified": bool(playing_level_2000_verified),
        "completed_level_counter_context": completed_level_counter_context,
        "coarse_candidate_timestamp_seconds": coarse_candidate_timestamp_seconds,
        "micro_scan_evidence": micro_scan_evidence or [],
        "visual_parse_failures": int(visual_parse_failures or 0),
        "pre_event_audio": pre_event_audio or [],
        "post_event_audio": post_event_audio or [],
        "music_change_verified": bool(music_change_verified),
        "diagnostics": diagnostics,
        "recommended_actor_action": "Answer with final_answer only.",
    }


def localization_output_fields(localization: dict[str, Any] | None) -> dict[str, Any]:
    loc = localization or {}
    return {
        "localized_event_timestamp_seconds": loc.get("event_timestamp_seconds"),
        "localization_confidence": loc.get("confidence"),
        "localization_evidence": loc.get("evidence") or [],
        "visual_backend": loc.get("visual_backend"),
        "blocked_stage": loc.get("blocked_stage"),
        "why_not_answerable": loc.get("why_not_answerable"),
        "best_candidates": loc.get("best_candidates") or [],
        "level_timeline": loc.get("level_timeline") or [],
        "level_2000_window": loc.get("level_2000_window"),
        "first_cloud_jump_timestamp_seconds": loc.get("first_cloud_jump_timestamp_seconds"),
        "playing_level_2000_verified": bool(loc.get("playing_level_2000_verified") or loc.get("level_2000_verified")),
        "completed_level_counter_context": loc.get("completed_level_counter_context"),
        "coarse_candidate_timestamp_seconds": loc.get("coarse_candidate_timestamp_seconds"),
        "micro_scan_evidence": loc.get("micro_scan_evidence") or [],
        "visual_parse_failures": int(loc.get("visual_parse_failures") or 0),
    }


def audio_output_fields(audio_match: dict[str, Any] | None) -> dict[str, Any]:
    match = audio_match or {}
    audd_evidence = match.get("audd_evidence") or {}
    return {
        "audio_match_timestamp_seconds": audd_evidence.get("clip_start_seconds"),
        "event_to_audio_delta_seconds": audd_evidence.get("event_to_audio_delta_seconds"),
        "pre_event_audio": match.get("pre_event_audio") or [],
        "post_event_audio": match.get("post_event_audio") or [],
        "music_change_verified": bool(match.get("music_change_verified")),
    }


def get_audd_token() -> str:
    return (os.environ.get("AUDD_API_TOKEN") or os.environ.get("AUDD_TOKEN") or "").strip()


def get_vision_config(diagnostics: list[str]) -> dict[str, Any] | None:
    api_key = (os.environ.get("VISION_API_KEY") or "").strip()
    base_url = (os.environ.get("VISION_API_BASE_URL") or "").strip()
    model = (os.environ.get("VISION_MODEL_NAME") or "").strip()
    if not (api_key and base_url and model):
        diagnostics.append(
            "VISION_API_KEY/VISION_API_BASE_URL/VISION_MODEL_NAME are not all set; "
            "visual event localization cannot be performed."
        )
        return None
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "max_tokens": int(os.environ.get("VISION_MAX_TOKENS") or "900"),
        "temperature": float(os.environ.get("VISION_TEMPERATURE") or "0"),
    }


def vision_chat_completion_urls(base_url: str) -> list[str]:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return [base]
    if base.endswith("/v1"):
        return [f"{base}/chat/completions"]
    urls = [f"{base}/chat/completions"]
    v1_url = f"{base}/v1/chat/completions"
    if v1_url not in urls:
        urls.append(v1_url)
    return urls


def get_cookiefile(diagnostics: list[str]) -> str | None:
    cookiefile = (
        os.environ.get("YT_COOKIES_PATH")
        or os.environ.get("YOUTUBE_COOKIES_FILE")
        or ""
    ).strip()
    if not cookiefile:
        diagnostics.append("YT_COOKIES_PATH/YOUTUBE_COOKIES_FILE is not set; yt-dlp will try public access only.")
        return None
    expanded = os.path.abspath(os.path.expanduser(cookiefile))
    if not os.path.exists(expanded):
        diagnostics.append(f"Configured YouTube cookies file does not exist: {expanded}")
        return None
    return expanded


def build_yt_dlp_options(
    *,
    download_dir: str | None = None,
    cookiefile: str | None = None,
    skip_download: bool = True,
) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": QuietYtDlpLogger(),
        "noplaylist": True,
        "skip_download": skip_download,
        "ignoreerrors": False,
        "socket_timeout": 30,
        "retries": 3,
        "fragment_retries": 3,
    }
    node_path = shutil.which("node")
    if node_path:
        opts["js_runtimes"] = {"node": {}}
    if cookiefile:
        opts["cookiefile"] = cookiefile
    if download_dir:
        opts["format"] = "bestaudio/best"
        opts["outtmpl"] = str(Path(download_dir) / "%(id)s.%(ext)s")
    return opts


def extract_youtube_metadata(video_url: str, cookiefile: str | None, diagnostics: list[str]) -> dict[str, Any]:
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MusicIdentificationError("yt_dlp is not installed.") from exc

    opts = build_yt_dlp_options(cookiefile=cookiefile, skip_download=True)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
    except Exception as exc:
        raise MusicIdentificationError(f"Could not read YouTube metadata: {exc}") from exc

    diagnostics.append(
        "Read YouTube metadata: "
        f"title={info.get('title')!r}, duration={info.get('duration')!r}, uploader={info.get('uploader')!r}"
    )
    return info


def collect_textual_evidence(info: dict[str, Any], video_url: str, question: str, diagnostics: list[str]) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    text_blob = "\n".join(
        str(value or "")
        for value in [
            info.get("title"),
            info.get("description"),
            info.get("uploader"),
            info.get("channel"),
        ]
    )
    clues = extract_music_clues_from_text(text_blob)
    if clues:
        evidence.append({"source": "youtube_metadata_text", "clues": clues[:6]})

    video_id = parse_youtube_id(video_url)
    if video_id:
        snippets = search_web_snippets(video_id, question, diagnostics)
        if snippets:
            evidence.append({"source": "web_snippets", "clues": snippets[:6]})
    return evidence


def extract_music_clues_from_text(text: str) -> list[str]:
    clues: list[str] = []
    for raw_line in (text or "").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or len(line) > 240:
            continue
        lower = line.lower()
        if not any(word in lower for word in ("song", "music", "bgm", "track", "ost", "soundtrack", "composer")):
            continue
        clues.append(line)
    return clues


def search_web_snippets(video_id: str, question: str, diagnostics: list[str]) -> list[str]:
    """Best-effort public snippet search; never required for success."""

    query = f'"{video_id}" music song Panga 2000th level'
    if "Panga" not in question:
        query = f'"{video_id}" music song'
    try:
        response = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": USER_AGENT},
            timeout=8,
        )
        response.raise_for_status()
    except Exception as exc:
        diagnostics.append(f"Web snippet search skipped/failed: {exc}")
        return []

    snippets = []
    for match in re.finditer(r'<a[^>]+class="result__a"[^>]*>(.*?)</a>|<a[^>]+class="result__snippet"[^>]*>(.*?)</a>', response.text, re.I | re.S):
        html = match.group(1) or match.group(2) or ""
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            snippets.append(text)
    diagnostics.append(f"Web snippet search returned {len(snippets)} snippets.")
    return snippets


def download_youtube_audio(video_url: str, cookiefile: str | None, download_dir: str, diagnostics: list[str]) -> tuple[dict[str, Any], str]:
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MusicIdentificationError("yt_dlp is not installed.") from exc

    opts = build_yt_dlp_options(download_dir=download_dir, cookiefile=cookiefile, skip_download=False)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video_url, download=True)
    except Exception as exc:
        raise MusicIdentificationError(f"Could not download YouTube audio: {exc}") from exc

    candidates = []
    for item in info.get("requested_downloads") or []:
        filepath = item.get("filepath")
        if filepath:
            candidates.append(filepath)
    prepared = str(Path(download_dir) / f"{info.get('id')}.{info.get('ext')}")
    candidates.append(prepared)
    for path in candidates:
        if path and os.path.exists(path):
            diagnostics.append(f"Downloaded audio file for recognition: {os.path.basename(path)}")
            return info, path
    downloaded = list(Path(download_dir).glob("*"))
    if downloaded:
        path = str(downloaded[0])
        diagnostics.append(f"Downloaded audio file for recognition: {downloaded[0].name}")
        return info, path
    raise MusicIdentificationError("yt-dlp completed but no audio file was found.")


def download_youtube_video_for_frames(
    video_url: str,
    cookiefile: str | None,
    download_dir: str,
    diagnostics: list[str],
) -> tuple[dict[str, Any], str]:
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MusicIdentificationError("yt_dlp is not installed.") from exc

    opts = build_yt_dlp_options(download_dir=download_dir, cookiefile=cookiefile, skip_download=False)
    opts["format"] = "bestvideo[height<=480][ext=mp4]/bestvideo[height<=480]/best[height<=480]/best"
    opts["outtmpl"] = str(Path(download_dir) / "%(id)s_video.%(ext)s")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video_url, download=True)
    except Exception as exc:
        raise MusicIdentificationError(f"Could not download YouTube video for visual localization: {exc}") from exc

    candidates = []
    for item in info.get("requested_downloads") or []:
        filepath = item.get("filepath")
        if filepath:
            candidates.append(filepath)
    for path in candidates:
        if path and os.path.exists(path):
            diagnostics.append(f"Downloaded video file for visual localization: {os.path.basename(path)}")
            return info, path
    downloaded = sorted(Path(download_dir).glob("*_video.*"))
    if downloaded:
        path = str(downloaded[0])
        diagnostics.append(f"Downloaded video file for visual localization: {downloaded[0].name}")
        return info, path
    raise MusicIdentificationError("yt-dlp completed but no video file was found for visual localization.")


def find_ffmpeg() -> str | None:
    configured = (os.environ.get("FFMPEG_PATH") or "").strip()
    if configured and os.path.exists(configured):
        return configured
    system_path = shutil.which("ffmpeg")
    if system_path:
        return system_path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - depends on environment
        return None


def build_candidate_starts(
    *,
    duration: int | float | None,
    max_scan_seconds: int,
    clip_seconds: int,
) -> list[int]:
    clip_seconds = int(max(5, min(clip_seconds or 18, 60)))
    scan_limit = int(max(clip_seconds, min(max_scan_seconds or 720, 1800)))
    if duration:
        scan_limit = min(scan_limit, int(duration))

    preferred = [15, 30, 45, 60, 75, 90, 120, 150, 180, 240, 300, 420, 600, 720, 900, 1200, 1500]
    starts = [s for s in preferred if s + clip_seconds <= scan_limit]
    if not starts:
        starts = [0]
    return starts


def build_visual_candidate_windows(
    *,
    info: dict[str, Any],
    question: str,
    event_hint: str | None,
    duration: int | float | None,
    visual_scan_seconds: int,
) -> list[dict[str, Any]]:
    scan_limit = int(max(60, min(visual_scan_seconds or 2400, 3600)))
    if duration:
        scan_limit = min(scan_limit, int(duration))

    hint_text = f"{question or ''} {event_hint or ''}".lower()
    important_terms = [term for term in ("2000", "2,000", "cloud", "jump", "level", "panga") if term in hint_text]
    windows: list[dict[str, Any]] = []

    for chapter in info.get("chapters") or []:
        if not isinstance(chapter, dict):
            continue
        title = str(chapter.get("title") or "")
        title_lower = title.lower()
        if important_terms and not any(term in title_lower for term in important_terms):
            continue
        start = int(max(0, float(chapter.get("start_time") or 0) - 30))
        end = int(min(scan_limit, float(chapter.get("end_time") or start + 180) + 30))
        if end > start:
            windows.append(
                {
                    "start_seconds": start,
                    "end_seconds": end,
                    "reason": f"YouTube chapter matched target terms: {title[:80]}",
                }
            )

    # Fall back to a broad visual pass. This is intentionally separate from the
    # old fixed audio starts: these windows only guide visual localization.
    broad_window_seconds = 180
    step_seconds = 150
    start = 0
    while start < scan_limit:
        end = min(scan_limit, start + broad_window_seconds)
        windows.append(
            {
                "start_seconds": start,
                "end_seconds": end,
                "reason": "broad visual scan",
            }
        )
        if end >= scan_limit:
            break
        start += step_seconds

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for window in windows:
        key = (int(window["start_seconds"]), int(window["end_seconds"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(window)
    return deduped


def extract_timestamped_frames(
    ffmpeg: str,
    video_path: str,
    windows: list[dict[str, Any]],
    frame_interval_seconds: int | float,
    temp_dir: str,
    diagnostics: list[str],
) -> list[dict[str, Any]]:
    batches: list[dict[str, Any]] = []
    sheet_dir = Path(temp_dir) / "visual_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)

    for index, window in enumerate(windows):
        start = float(window["start_seconds"])
        end = float(window["end_seconds"])
        length = max(1.0, end - start)
        target_frames = 12
        interval = max(float(frame_interval_seconds or 2), length / target_frames)
        sheet_path = sheet_dir / f"window_{index:03d}_{int(start)}_{int(end)}.jpg"
        vf = f"fps=1/{interval},scale=360:-1,tile=4x3:padding=6:margin=6"
        command = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{min(length, interval * target_frames):.3f}",
            "-i",
            video_path,
            "-vf",
            vf,
            "-frames:v",
            "1",
            str(sheet_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=45)
        if completed.returncode != 0 or not sheet_path.exists() or sheet_path.stat().st_size == 0:
            diagnostics.append(
                "ffmpeg could not extract visual contact sheet "
                f"for {start:.1f}-{end:.1f}s: {(completed.stderr or completed.stdout or 'unknown error')[:300]}"
            )
            continue
        frame_times = []
        current = start
        while current <= end and len(frame_times) < target_frames:
            frame_times.append(round(current, 2))
            current += interval
        batches.append(
            {
                "source": "ffmpeg_contact_sheet",
                "path": str(sheet_path),
                "window_start_seconds": round(start, 2),
                "window_end_seconds": round(end, 2),
                "frame_timestamps_seconds": frame_times,
                "window_reason": window.get("reason", "visual scan"),
            }
        )

    diagnostics.append(f"Prepared {len(batches)} visual contact sheet(s) for event localization.")
    return batches


def cut_audio_clip(ffmpeg: str, audio_path: str, start_seconds: int, clip_seconds: int, output_path: str) -> None:
    command = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-ss",
        str(start_seconds),
        "-t",
        str(clip_seconds),
        "-i",
        audio_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "44100",
        "-b:a",
        "128k",
        output_path,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=max(20, clip_seconds + 20))
    if completed.returncode != 0:
        raise MusicIdentificationError(
            "ffmpeg failed to cut audio clip: "
            + (completed.stderr or completed.stdout or "unknown ffmpeg error")[:500]
        )


def call_audd(clip_path: str, token: str) -> dict[str, Any] | None:
    with open(clip_path, "rb") as audio_file:
        response = requests.post(
            AUDD_ENDPOINT,
            data={"api_token": token, "return": "musicbrainz,apple_music,spotify"},
            files={"file": audio_file},
            timeout=30,
        )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise MusicIdentificationError(f"AudD returned an error: {payload}")
    result = payload.get("result")
    return result if isinstance(result, dict) else None


def recognize_from_audio(
    *,
    audio_path: str,
    duration: int | float | None,
    token: str,
    max_scan_seconds: int,
    clip_seconds: int,
    temp_dir: str,
    diagnostics: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise MusicIdentificationError("ffmpeg is not available. Set FFMPEG_PATH or install ffmpeg/imageio_ffmpeg.")

    starts = build_candidate_starts(duration=duration, max_scan_seconds=max_scan_seconds, clip_seconds=clip_seconds)
    diagnostics.append(f"Scanning candidate audio starts: {starts}")
    for start in starts:
        clip_path = str(Path(temp_dir) / f"clip_{start}.mp3")
        cut_audio_clip(ffmpeg, audio_path, start, clip_seconds, clip_path)
        result = call_audd(clip_path, token)
        if result and result.get("title") and result.get("artist"):
            evidence = {
                "source": "AudD",
                "clip_start_seconds": start,
                "clip_seconds": clip_seconds,
                "title": result.get("title"),
                "artist": result.get("artist"),
                "score": result.get("score"),
                "song_link": result.get("song_link"),
            }
            return result, evidence
    return None, None


def build_audio_starts_near_event(
    *,
    event_timestamp_seconds: int | float,
    duration: int | float | None,
    clip_seconds: int,
) -> list[int]:
    clip_seconds = int(max(5, min(clip_seconds or 18, 60)))
    upper_bound = int(duration) - clip_seconds if duration else None
    starts: list[int] = []
    for offset in (-8, -4, 0, 6, 12, 20, 30):
        start = int(round(float(event_timestamp_seconds) + offset))
        start = max(0, start)
        if upper_bound is not None:
            start = min(start, max(0, upper_bound))
        if start not in starts:
            starts.append(start)
    return starts


def recognize_audio_near_event(
    *,
    audio_path: str,
    duration: int | float | None,
    token: str,
    event_timestamp_seconds: int | float,
    clip_seconds: int,
    temp_dir: str,
    diagnostics: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise MusicIdentificationError("ffmpeg is not available. Set FFMPEG_PATH or install ffmpeg/imageio_ffmpeg.")

    starts = build_audio_starts_near_event(
        event_timestamp_seconds=event_timestamp_seconds,
        duration=duration,
        clip_seconds=clip_seconds,
    )
    diagnostics.append(
        "Scanning audio starts near localized visual event "
        f"{round(float(event_timestamp_seconds), 2)}s: {starts}"
    )
    for start in starts:
        clip_path = str(Path(temp_dir) / f"clip_event_{start}.mp3")
        cut_audio_clip(ffmpeg, audio_path, start, clip_seconds, clip_path)
        result = call_audd(clip_path, token)
        if result and result.get("title") and result.get("artist"):
            delta = round(start - float(event_timestamp_seconds), 3)
            evidence = {
                "source": "AudD",
                "clip_start_seconds": start,
                "clip_seconds": clip_seconds,
                "title": result.get("title"),
                "artist": result.get("artist"),
                "score": result.get("score"),
                "song_link": result.get("song_link"),
                "localized_event_timestamp_seconds": round(float(event_timestamp_seconds), 3),
                "event_to_audio_delta_seconds": delta,
            }
            return result, evidence
    return None, None


def encode_image_data_url(path: str) -> str:
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def call_vision_model(
    config: dict[str, Any],
    batch: dict[str, Any],
    *,
    question: str,
    event_hint: str | None,
    diagnostics: list[str],
) -> dict[str, Any] | None:
    prompt = (
        "You are localizing a visual event in a YouTube gameplay video before audio recognition. "
        "Use the provided contact sheet only. The sheet tiles are in chronological order, left to right, top to bottom. "
        "The tile timestamps are: "
        f"{batch.get('frame_timestamps_seconds')}. "
        "Question: "
        f"{question}. "
        "Event hint: "
        f"{event_hint or ''}. "
        "Return JSON only with these keys: event_found (boolean), event_timestamp_seconds (number or null), "
        "confidence (0 to 1), saw_2000th_level_context (boolean), saw_smiling_cloud_blocks (boolean), "
        "saw_first_jump_onto_cloud_blocks (boolean), evidence (short string). "
        "If you cannot verify the target visual event from the sheet, set event_found false and confidence below 0.5."
    )
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": encode_image_data_url(str(batch["path"]))}},
    ]
    payload = {
        "model": config["model"],
        "messages": [{"role": "user", "content": content}],
        "max_tokens": config.get("max_tokens", 900),
        "temperature": config.get("temperature", 0),
    }
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }

    last_error = ""
    for url in vision_chat_completion_urls(str(config["base_url"])):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            if response.status_code == 404:
                last_error = f"{url} returned 404"
                continue
            response.raise_for_status()
            raw = response.json()
            text = ""
            choices = raw.get("choices") if isinstance(raw, dict) else None
            if choices and isinstance(choices, list):
                message = choices[0].get("message") or {}
                content_value = message.get("content")
                if isinstance(content_value, str):
                    text = content_value
                elif isinstance(content_value, list):
                    text = "\n".join(str(item.get("text") or item) for item in content_value if isinstance(item, dict))
            parsed = extract_json_object(text)
            if parsed is None:
                diagnostics.append(f"Vision model returned non-JSON localization output: {text[:300]}")
            return parsed
        except Exception as exc:
            last_error = str(exc)
            continue
    diagnostics.append(f"Vision localization request failed: {last_error}")
    return None


def localize_video_event_with_vision(
    *,
    video_url: str,
    cookiefile: str | None,
    info: dict[str, Any],
    question: str,
    event_hint: str | None,
    visual_scan_seconds: int,
    frame_interval_seconds: int | float,
    temp_dir: str,
    diagnostics: list[str],
) -> dict[str, Any]:
    config = get_event_vision_config(diagnostics)
    if not config:
        raise MusicIdentificationError("Visual localization is required but the VISION_* configuration is incomplete.")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise MusicIdentificationError("ffmpeg is not available for visual localization.")

    video_dir = str(Path(temp_dir) / "video")
    Path(video_dir).mkdir(parents=True, exist_ok=True)
    downloaded_info, video_path = download_youtube_video_for_frames(video_url, cookiefile, video_dir, diagnostics)
    duration = downloaded_info.get("duration") or info.get("duration")
    return localize_from_video(
        ffmpeg=ffmpeg,
        video_path=video_path,
        duration=duration,
        question=question,
        event_hint=event_hint,
        visual_scan_seconds=visual_scan_seconds,
        frame_interval_seconds=frame_interval_seconds,
        temp_dir=temp_dir,
        diagnostics=diagnostics,
        vision_config=config,
    )


def validate_localization_result(localization: dict[str, Any], diagnostics: list[str]) -> bool:
    confidence = float(localization.get("confidence") or 0.0)
    timestamp = localization.get("event_timestamp_seconds")
    if timestamp is None:
        diagnostics.append("Visual localization did not provide an event timestamp.")
        return False
    if confidence < VISION_CONFIDENCE_THRESHOLD:
        diagnostics.append(
            "Visual localization confidence is below threshold: "
            f"{round(confidence, 3)} < {VISION_CONFIDENCE_THRESHOLD}."
        )
        return False
    playing_level_verified = bool(
        localization.get("playing_level_2000_verified") or localization.get("level_2000_verified")
    )
    if not playing_level_verified:
        diagnostics.append("Visual localization is incomplete: the 2,000th level gameplay was not visually verified.")
        return False
    required_flags = {
        "smiling_cloud_blocks_verified": "smiling cloud blocks were not visually verified",
        "first_jump_onto_cloud_blocks_verified": "the first jump onto smiling cloud blocks was not visually verified",
    }
    for key, message in required_flags.items():
        if not localization.get(key):
            diagnostics.append(f"Visual localization is incomplete: {message}.")
            return False
    return True


def validate_visual_audio_alignment(
    localization: dict[str, Any],
    audd_evidence: dict[str, Any] | None,
    diagnostics: list[str],
) -> tuple[bool, float | None]:
    if not audd_evidence:
        diagnostics.append("No AudD evidence is available for visual/audio alignment.")
        return False, None
    event_timestamp = localization.get("event_timestamp_seconds")
    audio_timestamp = audd_evidence.get("clip_start_seconds")
    if event_timestamp is None or audio_timestamp is None:
        diagnostics.append("Missing timestamp for visual/audio alignment.")
        return False, None
    delta = round(float(audio_timestamp) - float(event_timestamp), 3)
    if abs(delta) > AUDIO_ALIGNMENT_TOLERANCE_SECONDS:
        diagnostics.append(
            "AudD match is too far from localized visual event: "
            f"delta={delta}s, tolerance={AUDIO_ALIGNMENT_TOLERANCE_SECONDS}s."
        )
        return False, delta
    return True, delta


def first_string(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        for item in value:
            found = first_string(item)
            if found:
                return found
    if isinstance(value, dict):
        for key in ("name", "artist", "credit", "value", "text"):
            found = first_string(value.get(key))
            if found:
                return found
    return None


def extract_writer_from_metadata(result: dict[str, Any]) -> tuple[str | None, str | None]:
    writer_keys = {
        "writer",
        "writers",
        "songwriter",
        "songwriters",
        "composer",
        "composers",
        "written_by",
        "composed_by",
    }

    def walk(value: Any) -> tuple[str | None, str | None]:
        if isinstance(value, dict):
            for key, item in value.items():
                normalized_key = key.lower().replace(" ", "_")
                if normalized_key in writer_keys:
                    found = first_string(item)
                    if found:
                        return found, f"AudD metadata field {key}"
                nested = walk(item)
                if nested[0]:
                    return nested
        elif isinstance(value, list):
            for item in value:
                nested = walk(item)
                if nested[0]:
                    return nested
        return None, None

    return walk(result)


def extract_musicbrainz_recording_id(result: dict[str, Any]) -> str | None:
    mb = result.get("musicbrainz")
    if isinstance(mb, dict):
        for key in ("recording_id", "id", "recording"):
            value = mb.get(key)
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f-]{36}", value):
                return value
        recordings = mb.get("recordings")
        if isinstance(recordings, list):
            for item in recordings:
                if isinstance(item, dict):
                    value = item.get("id")
                    if isinstance(value, str) and re.fullmatch(r"[0-9a-f-]{36}", value):
                        return value
    return None


def musicbrainz_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    try:
        response = requests.get(f"{MUSICBRAINZ_BASE}{path}", params=params, headers=headers, timeout=12)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def extract_writer_from_relations(data: dict[str, Any]) -> tuple[str | None, str | None]:
    for relation in data.get("relations") or []:
        if not isinstance(relation, dict):
            continue
        rel_type = str(relation.get("type") or "").lower()
        if rel_type not in {"composer", "writer", "lyricist"}:
            continue
        artist = relation.get("artist")
        if isinstance(artist, dict) and artist.get("name"):
            return str(artist["name"]), f"MusicBrainz relation {rel_type}"
    return None, None


def query_musicbrainz_writer(song_name: str, artist_name: str, result: dict[str, Any]) -> tuple[str | None, str | None]:
    recording_id = extract_musicbrainz_recording_id(result)
    if recording_id:
        data = musicbrainz_get(f"/recording/{recording_id}", {"fmt": "json", "inc": "artist-rels+work-rels"})
        if data:
            writer, source = extract_writer_from_relations(data)
            if writer:
                return writer, source
            for relation in data.get("relations") or []:
                if isinstance(relation, dict) and relation.get("type") == "performance" and isinstance(relation.get("work"), dict):
                    work_id = relation["work"].get("id")
                    if work_id:
                        work = musicbrainz_get(f"/work/{work_id}", {"fmt": "json", "inc": "artist-rels"})
                        if work:
                            writer, source = extract_writer_from_relations(work)
                            if writer:
                                return writer, source

    query = f'recording:"{song_name}" AND artist:"{artist_name}"'
    search = musicbrainz_get("/recording", {"fmt": "json", "query": query, "limit": 3})
    for recording in (search or {}).get("recordings") or []:
        recording_id = recording.get("id")
        if not recording_id:
            continue
        data = musicbrainz_get(f"/recording/{recording_id}", {"fmt": "json", "inc": "artist-rels+work-rels"})
        if not data:
            continue
        writer, source = extract_writer_from_relations(data)
        if writer:
            return writer, source
    return None, None


def resolve_writer_or_artist(
    song_name: str,
    artist_name: str,
    result: dict[str, Any],
    diagnostics: list[str],
    *,
    query_external: bool = True,
) -> tuple[str | None, str | None, float]:
    writer, source = extract_writer_from_metadata(result)
    if writer:
        return writer, source, 0.92

    if query_external:
        writer, source = query_musicbrainz_writer(song_name, artist_name, result)
        if writer:
            return writer, source, 0.86
        diagnostics.append("No MusicBrainz writer/composer relation found; falling back to AudD artist.")

    if artist_name:
        return artist_name, "AudD artist fallback", 0.74
    return None, None, 0.0


def identify_youtube_music(
    video_url: str,
    question: str,
    event_hint: str | None = None,
    preferred_format: str = "SONG NAME, ARTIST NAME",
    max_scan_seconds: int = 720,
    clip_seconds: int = 18,
    localization_mode: str = "visual_first",
    visual_scan_seconds: int = 2400,
    frame_interval_seconds: int = 2,
    localization_required: bool = True,
) -> dict[str, Any]:
    diagnostics: list[str] = []
    evidence: list[dict[str, Any]] = []
    localization: dict[str, Any] | None = None
    audio_match: dict[str, Any] | None = None
    audd_result: dict[str, Any] | None = None
    audd_evidence: dict[str, Any] | None = None

    video_id = parse_youtube_id(video_url)
    if not video_id:
        return block_result("The provided URL does not contain a valid YouTube video id.", diagnostics)

    token = get_audd_token()
    if not token:
        return block_result(
            "AUDD_API_TOKEN is not set; music recognition cannot be performed safely.",
            diagnostics,
            evidence,
        )

    cookiefile = get_cookiefile(diagnostics)
    try:
        info = extract_youtube_metadata(video_url, cookiefile, diagnostics)
        evidence.extend(collect_textual_evidence(info, video_url, question, diagnostics))
    except MusicIdentificationError as exc:
        return block_result(str(exc), diagnostics, evidence)

    if event_hint:
        diagnostics.append(f"Event hint supplied by user: {event_hint}")

    normalized_mode = (localization_mode or "visual_first").strip().lower()
    if normalized_mode not in {"visual_first", "audio_only"}:
        return block_result(
            f"Unsupported localization_mode: {localization_mode!r}. Use visual_first or audio_only.",
            diagnostics,
            evidence,
        )

    with tempfile.TemporaryDirectory(prefix="youtube_music_mcp_") as temp_dir:
        try:
            should_localize = normalized_mode == "visual_first" and (localization_required or bool(event_hint))
            if should_localize:
                localization = localize_video_event_with_vision(
                    video_url=video_url,
                    cookiefile=cookiefile,
                    info=info,
                    question=question,
                    event_hint=event_hint,
                    visual_scan_seconds=visual_scan_seconds,
                    frame_interval_seconds=frame_interval_seconds,
                    temp_dir=temp_dir,
                    diagnostics=diagnostics,
                )
                if not validate_localization_result(localization, diagnostics):
                    loc_fields = localization_output_fields(localization)
                    return block_result(
                        "Could not verify the requested visual event in the video.",
                        diagnostics,
                        evidence,
                        **loc_fields,
                    )
                evidence.append(
                    {
                        "source": "visual_localization",
                        "localized_event_timestamp_seconds": localization.get("event_timestamp_seconds"),
                        "localization_confidence": round(float(localization.get("confidence") or 0.0), 3),
                        "visual_backend": localization.get("visual_backend"),
                        "level_2000_window": localization.get("level_2000_window"),
                        "first_cloud_jump_timestamp_seconds": localization.get("first_cloud_jump_timestamp_seconds"),
                        "evidence": localization.get("evidence") or [],
                    }
                )
            elif normalized_mode == "audio_only":
                diagnostics.append("Audio-only recognition mode was explicitly requested; visual localization skipped.")
            else:
                diagnostics.append("Visual localization skipped because localization_required is false and no event hint was supplied.")

            audio_dir = str(Path(temp_dir) / "audio")
            Path(audio_dir).mkdir(parents=True, exist_ok=True)
            downloaded_info, audio_path = download_youtube_audio(video_url, cookiefile, audio_dir, diagnostics)
            duration = downloaded_info.get("duration") or info.get("duration")
            if localization:
                ffmpeg = find_ffmpeg()
                if not ffmpeg:
                    raise MusicIdentificationError("ffmpeg is not available. Set FFMPEG_PATH or install ffmpeg/imageio_ffmpeg.")
                audio_match = recognize_event_music_change(
                    audio_path=audio_path,
                    duration=duration,
                    token=token,
                    event_timestamp_seconds=float(localization["event_timestamp_seconds"]),
                    clip_seconds=clip_seconds,
                    temp_dir=temp_dir,
                    diagnostics=diagnostics,
                    ffmpeg=ffmpeg,
                    cut_audio_clip=cut_audio_clip,
                    call_audd=call_audd,
                )
                if audio_match.get("status") != "ok":
                    fields = localization_output_fields(localization)
                    fields.update(audio_output_fields(audio_match))
                    fields["blocked_stage"] = audio_match.get("blocked_stage") or "audio_recognition"
                    fields["why_not_answerable"] = audio_match.get("why_not_answerable") or "Audio event matching failed."
                    return block_result(
                        "Music recognition did not verify a new post-event song.",
                        diagnostics,
                        evidence,
                        **fields,
                    )
                audd_result = audio_match.get("audd_result")
                audd_evidence = audio_match.get("audd_evidence")
            else:
                if localization_required and normalized_mode != "audio_only":
                    return block_result(
                        "Visual localization is required, but no localization evidence was produced.",
                        diagnostics,
                        evidence,
                    )
                audd_result, audd_evidence = recognize_from_audio(
                    audio_path=audio_path,
                    duration=duration,
                    token=token,
                    max_scan_seconds=max_scan_seconds,
                    clip_seconds=clip_seconds,
                    temp_dir=temp_dir,
                    diagnostics=diagnostics,
                )
        except MusicIdentificationError as exc:
            return block_result(str(exc), diagnostics, evidence)
        except Exception as exc:
            return block_result(f"Unexpected recognition failure: {exc}", diagnostics, evidence)

    if not audd_result:
        return block_result("AudD did not identify any scanned audio clip.", diagnostics, evidence)

    evidence.append(audd_evidence or {"source": "AudD", "raw_result_seen": True})
    song_name = str(audd_result.get("title") or "").strip()
    artist_name = str(audd_result.get("artist") or "").strip()
    if not song_name or not artist_name:
        return block_result("AudD result did not include both title and artist.", diagnostics, evidence)

    writer, writer_source, confidence = resolve_writer_or_artist(song_name, artist_name, audd_result, diagnostics)
    if not writer:
        fields = localization_output_fields(localization)
        fields.update(audio_output_fields(audio_match))
        fields["blocked_stage"] = "writer_verification"
        fields["why_not_answerable"] = "The song was identified, but writer/artist information could not be verified."
        return block_result(
            "The song was identified, but writer/artist information could not be verified.",
            diagnostics,
            evidence,
            song_name=song_name,
            **fields,
        )

    fields = localization_output_fields(localization)
    fields.update(audio_output_fields(audio_match))
    return success_result(
        song_name=song_name,
        artist_name=writer,
        writer_source=writer_source or "unknown",
        confidence=min(confidence, float((localization or {}).get("confidence") or confidence)),
        evidence=evidence,
        diagnostics=diagnostics,
        preferred_format=preferred_format,
        **fields,
    )
