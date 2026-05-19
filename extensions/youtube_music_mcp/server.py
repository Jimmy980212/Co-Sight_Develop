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
) -> str:
    """Identify background music in a YouTube video and return a verified answer.

    Use this for questions that ask for the name of a song or background music
    heard in a YouTube/video clip, especially when the user gives an event hint
    such as "after the first jump". The tool uses YouTube audio extraction and
    AudD recognition. It returns JSON text and never guesses: if video access,
    music recognition, or writer/artist verification is insufficient, status is
    "blocked" and recommended_actor_action explains what to do next.
    """

    result = identify_music(
        video_url=video_url,
        question=question,
        event_hint=event_hint,
        preferred_format=preferred_format,
        max_scan_seconds=max_scan_seconds,
        clip_seconds=clip_seconds,
    )
    return result_to_text(result)


if __name__ == "__main__":
    mcp.run()

