# YouTube Music MCP

This is a non-invasive Co-Sight extension. It adds one local MCP tool,
`identify_youtube_music`, for questions that ask which song or background
music is playing in a YouTube video. Event-based questions are handled by
localizing the target gameplay moment before any song answer is allowed.

## Required configuration

Set an AudD token before starting Co-Sight. AudD is used for song
recognition after the target video event has been localized:

```bash
AUDD_API_TOKEN=your_audd_token
```

For questions that point to a visual event in the video, such as "after the
first jump onto the smiling cloud blocks", configure an OpenAI-compatible
vision model. Without these values the tool returns `status: "blocked"` instead
of scanning arbitrary early audio clips:

```bash
VISION_API_KEY=your_vision_api_key
VISION_API_BASE_URL=https://your-openai-compatible-endpoint
VISION_MODEL_NAME=your-vision-model
```

For YouTube videos that trigger bot checks, export a Netscape-format cookies
file path:

```bash
YT_COOKIES_PATH=C:\path\to\cookies.txt
```

The tool uses `yt_dlp` to read/download low-resolution video for visual scans
and audio for AudD recognition. It uses `FFMPEG_PATH` when set, then system
`ffmpeg`, then `imageio_ffmpeg` as a fallback:

```bash
FFMPEG_PATH=C:\path\to\ffmpeg.exe
```

No secrets are stored in this repository.

## Safety behavior

The tool returns JSON text. It returns `status: "ok"` only when it has
localized the requested visual event, verified that a different song starts
after that event, recognized the post-event song, and found a usable
writer/artist name. Otherwise it returns `status: "blocked"` with diagnostics
and tells the actor not to guess.

For Endless Challenge counters, the visual localizer distinguishes completed
levels from the level currently being played. A gameplay window with `Levels
completed: 1999` followed by a result screen with `Levels completed: 2000` is
treated as a level-2000 candidate and is checked with focused cloud-jump
micro-scans before any audio recognition can succeed.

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
  "preferred_format": "SONG NAME, ARTIST NAME",
  "localization_mode": "visual_first",
  "localization_required": true
}
```

The response includes visual/audio audit fields such as
`localized_event_timestamp_seconds`, `localization_confidence`,
`localization_evidence`, `audio_match_timestamp_seconds`,
`event_to_audio_delta_seconds`, `blocked_stage`, `level_timeline`,
`level_2000_window`, `first_cloud_jump_timestamp_seconds`,
`playing_level_2000_verified`, `completed_level_counter_context`,
`coarse_candidate_timestamp_seconds`, `micro_scan_evidence`,
`visual_parse_failures`, `pre_event_audio`, `post_event_audio`,
`music_change_verified`, and `visual_backend`. These fields are present so
Co-Sight can distinguish a verified event-aligned music match from an
unsupported audio-only guess.

## Local audit

`audit_latest_music_plan.py` can be run against a saved Co-Sight final plan to
detect the failure mode where every `identify_youtube_music` call was blocked
but the outer plan was still marked completed:

```bash
python extensions/youtube_music_mcp/audit_latest_music_plan.py --plan work_space\plans\<plan-id>.final.json
```
