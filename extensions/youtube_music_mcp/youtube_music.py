from __future__ import annotations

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


AUDD_ENDPOINT = "https://api.audd.io/"
USER_AGENT = "Co-Sight YouTube Music MCP/1.0 (music evidence tool)"
MUSICBRAINZ_BASE = "https://musicbrainz.org/ws/2"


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
        "diagnostics": diagnostics,
        "recommended_actor_action": "Answer with final_answer only.",
    }


def get_audd_token() -> str:
    return (os.environ.get("AUDD_API_TOKEN") or os.environ.get("AUDD_TOKEN") or "").strip()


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
) -> dict[str, Any]:
    diagnostics: list[str] = []
    evidence: list[dict[str, Any]] = []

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

    with tempfile.TemporaryDirectory(prefix="youtube_music_mcp_") as temp_dir:
        try:
            downloaded_info, audio_path = download_youtube_audio(video_url, cookiefile, temp_dir, diagnostics)
            duration = downloaded_info.get("duration") or info.get("duration")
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
        return block_result(
            "The song was identified, but writer/artist information could not be verified.",
            diagnostics,
            evidence,
            song_name=song_name,
        )

    return success_result(
        song_name=song_name,
        artist_name=writer,
        writer_source=writer_source or "unknown",
        confidence=confidence,
        evidence=evidence,
        diagnostics=diagnostics,
        preferred_format=preferred_format,
    )
