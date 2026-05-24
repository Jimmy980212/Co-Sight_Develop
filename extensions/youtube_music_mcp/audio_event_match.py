from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable


def normalize_track_key(result: dict[str, Any] | None) -> str:
    if not result:
        return ""
    title = str(result.get("title") or "").lower()
    artist = str(result.get("artist") or "").lower()
    text = f"{title} {artist}"
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def build_event_probe_starts(
    *,
    event_timestamp_seconds: int | float,
    duration: int | float | None,
    clip_seconds: int,
) -> dict[str, list[int]]:
    clip_seconds = int(max(5, min(clip_seconds or 18, 60)))
    upper_bound = int(duration) - clip_seconds if duration else None

    def clamp(value: float) -> int:
        start = max(0, int(round(value)))
        if upper_bound is not None:
            start = min(start, max(0, upper_bound))
        return start

    event = float(event_timestamp_seconds)
    probes = {
        "pre": [clamp(event - 20), clamp(event - 10)],
        "post": [clamp(event + offset) for offset in (0, 4, 8, 15)],
    }
    for key, values in probes.items():
        deduped = []
        for value in values:
            if value not in deduped:
                deduped.append(value)
        probes[key] = deduped
    return probes


def result_to_probe_evidence(
    *,
    phase: str,
    start: int,
    clip_seconds: int,
    result: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "phase": phase,
        "clip_start_seconds": start,
        "clip_seconds": clip_seconds,
        "identified": bool(result and result.get("title") and result.get("artist")),
        "title": (result or {}).get("title"),
        "artist": (result or {}).get("artist"),
        "score": (result or {}).get("score"),
        "song_link": (result or {}).get("song_link"),
        "track_key": normalize_track_key(result),
    }


def recognize_event_music_change(
    *,
    audio_path: str,
    duration: int | float | None,
    token: str,
    event_timestamp_seconds: int | float,
    clip_seconds: int,
    temp_dir: str,
    diagnostics: list[str],
    ffmpeg: str,
    cut_audio_clip: Callable[[str, str, int, int, str], None],
    call_audd: Callable[[str, str], dict[str, Any] | None],
) -> dict[str, Any]:
    probes = build_event_probe_starts(
        event_timestamp_seconds=event_timestamp_seconds,
        duration=duration,
        clip_seconds=clip_seconds,
    )
    diagnostics.append(
        "Scanning event audio probes; pre-event starts "
        f"{probes['pre']}, post-event starts {probes['post']}."
    )
    temp_path = Path(temp_dir)
    pre_event_audio: list[dict[str, Any]] = []
    post_event_audio: list[dict[str, Any]] = []

    for phase in ("pre", "post"):
        for start in probes[phase]:
            clip_path = str(temp_path / f"clip_{phase}_{start}.mp3")
            cut_audio_clip(ffmpeg, audio_path, start, clip_seconds, clip_path)
            result = call_audd(clip_path, token)
            evidence = result_to_probe_evidence(
                phase=phase,
                start=start,
                clip_seconds=clip_seconds,
                result=result,
            )
            evidence["raw_result"] = result or {}
            if phase == "pre":
                pre_event_audio.append(evidence)
            else:
                post_event_audio.append(evidence)

    pre_keys = {item["track_key"] for item in pre_event_audio if item.get("track_key")}
    post_identified = [item for item in post_event_audio if item.get("track_key")]
    post_keys = {item["track_key"] for item in post_identified}
    if not post_identified:
        return {
            "status": "blocked",
            "blocked_stage": "audio_recognition",
            "why_not_answerable": "AudD did not identify any post-event audio clip.",
            "pre_event_audio": pre_event_audio,
            "post_event_audio": post_event_audio,
            "music_change_verified": False,
            "audd_result": None,
            "audd_evidence": None,
        }
    if len(post_keys) > 1:
        return {
            "status": "blocked",
            "blocked_stage": "audio_recognition",
            "why_not_answerable": "Post-event AudD probes produced conflicting song identities.",
            "pre_event_audio": pre_event_audio,
            "post_event_audio": post_event_audio,
            "music_change_verified": False,
            "audd_result": None,
            "audd_evidence": None,
        }
    post_key = next(iter(post_keys))
    if post_key in pre_keys:
        return {
            "status": "blocked",
            "blocked_stage": "music_change_verification",
            "why_not_answerable": "The same song was identified before and after the visual event.",
            "pre_event_audio": pre_event_audio,
            "post_event_audio": post_event_audio,
            "music_change_verified": False,
            "audd_result": None,
            "audd_evidence": None,
        }

    selected = post_identified[0]
    audd_result = selected.get("raw_result") or {}
    audd_evidence = {
        "source": "AudD",
        "clip_start_seconds": selected["clip_start_seconds"],
        "clip_seconds": selected["clip_seconds"],
        "title": selected.get("title"),
        "artist": selected.get("artist"),
        "score": selected.get("score"),
        "song_link": selected.get("song_link"),
        "localized_event_timestamp_seconds": round(float(event_timestamp_seconds), 3),
        "event_to_audio_delta_seconds": round(selected["clip_start_seconds"] - float(event_timestamp_seconds), 3),
        "music_change_verified": True,
    }
    return {
        "status": "ok",
        "blocked_stage": "",
        "why_not_answerable": "",
        "pre_event_audio": pre_event_audio,
        "post_event_audio": post_event_audio,
        "music_change_verified": True,
        "audd_result": audd_result,
        "audd_evidence": audd_evidence,
    }
