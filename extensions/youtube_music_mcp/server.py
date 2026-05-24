from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from youtube_music import identify_youtube_music as identify_music
from youtube_music import result_to_text


mcp = FastMCP("youtube-music")


@mcp.tool()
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
) -> str:
    """Identify background music in a YouTube video and return a verified answer.

    Use this for questions that ask for the name of a song or background music
    heard after a visual event in a YouTube/video clip, especially when the user
    gives an event hint such as "after the first jump". The tool first localizes
    the visual event with video frames and a configured vision model, verifies
    that post-event audio differs from pre-event audio, then identifies the new
    song with AudD. It returns JSON text and never guesses: if visual
    localization, music-change verification, song recognition, or writer/artist
    verification is insufficient, status is "blocked" and
    recommended_actor_action explains what to do next. When status is "ok", the
    actor should output final_answer only.
    """

    result = identify_music(
        video_url=video_url,
        question=question,
        event_hint=event_hint,
        preferred_format=preferred_format,
        max_scan_seconds=max_scan_seconds,
        clip_seconds=clip_seconds,
        localization_mode=localization_mode,
        visual_scan_seconds=visual_scan_seconds,
        frame_interval_seconds=frame_interval_seconds,
        localization_required=localization_required,
    )
    return result_to_text(result)


if __name__ == "__main__":
    mcp.run()
