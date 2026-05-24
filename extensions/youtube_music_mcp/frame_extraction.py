from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def build_scan_windows(
    *,
    duration: int | float | None,
    scan_seconds: int,
    window_seconds: int,
    step_seconds: int,
    reason: str,
) -> list[dict[str, Any]]:
    scan_limit = int(max(60, min(scan_seconds or 2400, 3600)))
    if duration:
        scan_limit = min(scan_limit, int(duration))
    windows: list[dict[str, Any]] = []
    start = 0
    while start < scan_limit:
        end = min(scan_limit, start + window_seconds)
        windows.append({"start_seconds": start, "end_seconds": end, "reason": reason})
        if end >= scan_limit:
            break
        start += step_seconds
    return windows


def expand_window(
    *,
    center_seconds: int | float,
    before_seconds: int | float,
    after_seconds: int | float,
    duration: int | float | None,
    reason: str,
) -> dict[str, Any]:
    start = max(0.0, float(center_seconds) - float(before_seconds))
    end = float(center_seconds) + float(after_seconds)
    if duration:
        end = min(end, float(duration))
    return {"start_seconds": round(start, 3), "end_seconds": round(max(start, end), 3), "reason": reason}


def extract_contact_sheets(
    *,
    ffmpeg: str,
    video_path: str,
    windows: list[dict[str, Any]],
    frame_interval_seconds: int | float,
    temp_dir: str,
    diagnostics: list[str],
    prefix: str,
    target_frames: int = 12,
    columns: int = 4,
    scale_width: int = 360,
) -> list[dict[str, Any]]:
    batches: list[dict[str, Any]] = []
    rows = max(1, (target_frames + columns - 1) // columns)
    sheet_dir = Path(temp_dir) / "visual_sheets" / prefix
    sheet_dir.mkdir(parents=True, exist_ok=True)

    for index, window in enumerate(windows):
        start = float(window["start_seconds"])
        end = float(window["end_seconds"])
        length = max(1.0, end - start)
        interval = max(float(frame_interval_seconds or 2), length / target_frames)
        sheet_path = sheet_dir / f"{prefix}_{index:03d}_{int(start)}_{int(end)}.jpg"
        vf = f"fps=1/{interval},scale={scale_width}:-1,tile={columns}x{rows}:padding=6:margin=6"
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
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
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
                "frame_interval_seconds": round(interval, 3),
                "candidate_context": window.get("candidate_context"),
                "completed_level_counter_context": window.get("completed_level_counter_context"),
            }
        )

    diagnostics.append(f"Prepared {len(batches)} {prefix} visual contact sheet(s).")
    return batches
