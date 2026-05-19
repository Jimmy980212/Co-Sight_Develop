# YouTube Music MCP

This is a non-invasive Co-Sight extension. It adds one local MCP tool,
`identify_youtube_music`, for questions that ask which song or background
music is playing in a YouTube video.

## Required configuration

Set an AudD token before starting Co-Sight:

```bash
AUDD_API_TOKEN=your_audd_token
```

For YouTube videos that trigger bot checks, export a Netscape-format cookies
file path:

```bash
YT_COOKIES_PATH=C:\path\to\cookies.txt
```

The tool uses `yt_dlp` to read/download audio. It uses `FFMPEG_PATH` when set,
then system `ffmpeg`, then `imageio_ffmpeg` as a fallback:

```bash
FFMPEG_PATH=C:\path\to\ffmpeg.exe
```

No secrets are stored in this repository.

## Safety behavior

The tool returns JSON text. It returns `status: "ok"` only when it has a
recognized song and a usable writer/artist name. Otherwise it returns
`status: "blocked"` with diagnostics and tells the actor not to guess.

When `status` is `ok`, Co-Sight should answer with `final_answer` only.

## Intended Co-Sight use

For a question like:

> Could you please tell me the name of the song that starts playing while
> Panga was playing the 2,000th level in this video?

the actor should call:

```json
{
  "video_url": "https://www.youtube.com/watch?v=zNM7OtnJFvU",
  "question": "Could you please tell me the name of the song that starts playing while Panga was playing the 2,000th level in this video?",
  "event_hint": "after the first jump onto the smiling cloud blocks",
  "preferred_format": "SONG NAME, ARTIST NAME"
}
```

