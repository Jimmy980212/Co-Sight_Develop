from __future__ import annotations

import re
from typing import Any, Callable

try:
    from .frame_extraction import build_scan_windows, expand_window, extract_contact_sheets
    from .vision_client import call_vision_json
except ImportError:  # pragma: no cover - direct MCP server execution path
    from frame_extraction import build_scan_windows, expand_window, extract_contact_sheets
    from vision_client import call_vision_json


LOCALIZATION_THRESHOLD = 0.72
COARSE_CANDIDATE_THRESHOLD = 0.85


def parse_level_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        candidate = int(value)
        return candidate if 1 <= candidate <= 100000 else None
    if isinstance(value, str):
        text = value.replace(",", "")
        matches = re.findall(r"\b(\d{3,5})\b", text)
        for match in matches:
            candidate = int(match)
            if 1 <= candidate <= 100000:
                return candidate
    return None


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "y", "1"}:
            return True
        if normalized in {"false", "no", "n", "0", ""}:
            return False
    return False


def _completed_counter_hint(raw: dict[str, Any]) -> bool:
    text = " ".join(
        str(raw.get(key) or "")
        for key in ("level_count", "level_counter", "level_counter_text", "text", "visual_summary", "evidence")
    ).lower()
    return "completed" in text or "levels cleared" in text or "cleared" in text


def normalize_observation(raw: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
    timestamp = raw.get("timestamp_seconds")
    if timestamp is None:
        timestamp = raw.get("time_seconds")
    if timestamp is None:
        timestamp = batch.get("window_start_seconds")
    level_count = (
        parse_level_count(raw.get("level_count"))
        or parse_level_count(raw.get("level_counter"))
        or parse_level_count(raw.get("level_counter_text"))
        or parse_level_count(raw.get("text"))
        or parse_level_count(raw.get("visual_summary"))
    )
    confidence = float(raw.get("confidence") or raw.get("level_confidence") or 0.0)
    is_completed_counter = _completed_counter_hint(raw)
    playing_level_candidate = level_count + 1 if level_count is not None and is_completed_counter else None
    return {
        "timestamp_seconds": round(float(timestamp), 3) if timestamp is not None else None,
        "level_count": level_count,
        "completed_level_count": level_count if is_completed_counter else None,
        "playing_level_candidate": playing_level_candidate,
        "level_counter_text": str(raw.get("level_counter_text") or raw.get("text") or ""),
        "saw_smiling_cloud_blocks": parse_bool(raw.get("saw_smiling_cloud_blocks")),
        "saw_mario_on_or_near_cloud_blocks": parse_bool(raw.get("saw_mario_on_or_near_cloud_blocks")),
        "saw_first_jump_onto_cloud_blocks": parse_bool(raw.get("saw_first_jump_onto_cloud_blocks")),
        "visual_summary": str(raw.get("visual_summary") or raw.get("evidence") or "")[:500],
        "confidence": round(confidence, 3),
        "source_window": {
            "start_seconds": batch.get("window_start_seconds"),
            "end_seconds": batch.get("window_end_seconds"),
            "reason": batch.get("window_reason"),
        },
    }


def collect_observations(parsed: dict[str, Any], batch: dict[str, Any]) -> list[dict[str, Any]]:
    raw_items = parsed.get("observations")
    if not isinstance(raw_items, list):
        raw_items = parsed.get("frames")
    if not isinstance(raw_items, list):
        raw_items = [parsed]
    observations = []
    for item in raw_items:
        if isinstance(item, dict):
            observations.append(normalize_observation(item, batch))
    return observations


def build_level_timeline(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    timeline = []
    for observation in observations:
        level_count = observation.get("level_count")
        timestamp = observation.get("timestamp_seconds")
        if level_count is None or timestamp is None:
            continue
        timeline.append(
            {
                "timestamp_seconds": timestamp,
                "count": int(level_count),
                "completed_count": observation.get("completed_level_count"),
                "playing_level_candidate": observation.get("playing_level_candidate"),
                "confidence": observation.get("confidence", 0.0),
                "evidence": observation.get("visual_summary", ""),
            }
        )
    timeline.sort(key=lambda item: (item["timestamp_seconds"], item["count"]))
    deduped = []
    seen: set[tuple[float, int]] = set()
    for item in timeline:
        key = (float(item["timestamp_seconds"]), int(item["count"]))
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def completed_level_counter_context(timeline: list[dict[str, Any]]) -> dict[str, Any] | None:
    before = [
        item
        for item in timeline
        if item.get("count") == 1999 or item.get("completed_count") == 1999 or item.get("playing_level_candidate") == 2000
    ]
    after = [item for item in timeline if item.get("count") == 2000 or item.get("completed_count") == 2000]
    pairs = [
        (left, right)
        for left in before
        for right in after
        if right["timestamp_seconds"] >= left["timestamp_seconds"]
    ]
    if not pairs:
        return None
    left, right = min(pairs, key=lambda pair: pair[1]["timestamp_seconds"] - pair[0]["timestamp_seconds"])
    return {
        "completed_before": left,
        "completed_after": right,
        "playing_level_candidate": 2000,
        "reason": (
            "Gameplay with Levels completed: 1999 before a later Levels completed: 2000 screen "
            "means the intervening gameplay is the 2,000th level."
        ),
    }


def observation_is_playing_level_2000(observation: dict[str, Any], context: dict[str, Any] | None) -> bool:
    if observation.get("playing_level_candidate") == 2000:
        return True
    timestamp = observation.get("timestamp_seconds")
    if timestamp is None or not context:
        return False
    before = context.get("completed_before") or {}
    after = context.get("completed_after") or {}
    start = float(before.get("timestamp_seconds", -1_000_000)) - 60
    end = float(after.get("timestamp_seconds", 1_000_000)) + 5
    return start <= float(timestamp) <= end and observation.get("level_count") in {1999, 2000}


def estimate_level_2000_windows(
    timeline: list[dict[str, Any]],
    *,
    duration: int | float | None,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    context = completed_level_counter_context(timeline)
    if context:
        left = context["completed_before"]
        right = context["completed_after"]
        center = (float(left["timestamp_seconds"]) + float(right["timestamp_seconds"])) / 2
        span = max(30.0, float(right["timestamp_seconds"]) - float(left["timestamp_seconds"]))
        windows.append(
            expand_window(
                center_seconds=center,
                before_seconds=span / 2 + 30,
                after_seconds=span / 2 + 30,
                duration=duration,
                reason="playing level 2000 inferred between completed counters 1999 and 2000",
            )
        )

    for item in timeline:
        if item["count"] == 2000:
            windows.append(
                expand_window(
                    center_seconds=item["timestamp_seconds"],
                    before_seconds=45,
                    after_seconds=90,
                    duration=duration,
                    reason="direct visual reading of level counter 2000",
                )
            )

    before = [item for item in timeline if item["count"] < 2000]
    after = [item for item in timeline if item["count"] > 2000]
    if before and after:
        left = max(before, key=lambda item: item["count"])
        right = min(after, key=lambda item: item["count"])
        if left["count"] < 2000 < right["count"] and right["timestamp_seconds"] > left["timestamp_seconds"]:
            ratio = (2000 - left["count"]) / max(1, right["count"] - left["count"])
            estimated = left["timestamp_seconds"] + ratio * (right["timestamp_seconds"] - left["timestamp_seconds"])
            windows.append(
                expand_window(
                    center_seconds=estimated,
                    before_seconds=75,
                    after_seconds=105,
                    duration=duration,
                    reason=(
                        "interpolated from visual level counts "
                        f"{left['count']} at {left['timestamp_seconds']}s and "
                        f"{right['count']} at {right['timestamp_seconds']}s"
                    ),
                )
            )

    nearby = [item for item in timeline if 1998 <= item["count"] <= 2002]
    for item in nearby:
        windows.append(
            expand_window(
                center_seconds=item["timestamp_seconds"],
                before_seconds=90,
                after_seconds=120,
                duration=duration,
                reason=f"nearby level counter {item['count']} seen visually",
            )
        )

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for window in windows:
        key = (int(window["start_seconds"]), int(window["end_seconds"]))
        if key not in seen and window["end_seconds"] > window["start_seconds"]:
            seen.add(key)
            deduped.append(window)
    return deduped


def high_confidence_cloud_jump_candidates(
    observations: list[dict[str, Any]],
    context: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    candidates = []
    for observation in observations:
        if not (
            observation.get("saw_smiling_cloud_blocks")
            and observation.get("saw_mario_on_or_near_cloud_blocks")
            and observation.get("saw_first_jump_onto_cloud_blocks")
            and float(observation.get("confidence") or 0.0) >= COARSE_CANDIDATE_THRESHOLD
            and observation.get("timestamp_seconds") is not None
        ):
            continue
        enriched = dict(observation)
        enriched["playing_level_2000_candidate"] = observation_is_playing_level_2000(observation, context)
        candidates.append(enriched)
    candidates.sort(
        key=lambda item: (
            bool(item.get("playing_level_2000_candidate")),
            float(item.get("confidence") or 0.0),
        ),
        reverse=True,
    )
    return candidates


def build_candidate_micro_windows(
    *,
    candidates: list[dict[str, Any]],
    context: dict[str, Any] | None,
    duration: int | float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    micro_windows: list[dict[str, Any]] = []
    dense_windows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates[:3]):
        timestamp = float(candidate["timestamp_seconds"])
        candidate_context = {
            "timestamp_seconds": candidate.get("timestamp_seconds"),
            "level_count": candidate.get("level_count"),
            "playing_level_2000_candidate": candidate.get("playing_level_2000_candidate"),
            "visual_summary": candidate.get("visual_summary"),
            "confidence": candidate.get("confidence"),
        }
        base = expand_window(
            center_seconds=timestamp + 2,
            before_seconds=10,
            after_seconds=10,
            duration=duration,
            reason="candidate micro-scan from coarse visual cloud-jump observation",
        )
        base["candidate_context"] = candidate_context
        base["completed_level_counter_context"] = context
        micro_windows.append(base)
        if index == 0:
            dense = expand_window(
                center_seconds=timestamp + 1,
                before_seconds=4,
                after_seconds=5,
                duration=duration,
                reason="dense candidate micro-scan from strongest coarse cloud-jump observation",
            )
            dense["candidate_context"] = candidate_context
            dense["completed_level_counter_context"] = context
            dense_windows.append(dense)
    return micro_windows, dense_windows


def coarse_prompt(batch: dict[str, Any], question: str, event_hint: str | None) -> str:
    return (
        "Analyze this Super Mario Maker 2 contact sheet. Tiles are chronological left-to-right, top-to-bottom. "
        f"Tile timestamps are {batch.get('frame_timestamps_seconds')}. "
        f"Question: {question}. Event hint: {event_hint or ''}. "
        "Return JSON only with key observations, a list. Each observation should include timestamp_seconds, "
        "level_count or level_counter_text when visible, saw_smiling_cloud_blocks, "
        "saw_mario_on_or_near_cloud_blocks, saw_first_jump_onto_cloud_blocks, visual_summary, confidence."
    )


def fine_prompt(batch: dict[str, Any], question: str, event_hint: str | None) -> str:
    context = batch.get("completed_level_counter_context") or {}
    candidate_context = batch.get("candidate_context") or {}
    return (
        "Find the exact requested event in this Super Mario Maker 2 contact sheet. Tiles are chronological. "
        f"Tile timestamps are {batch.get('frame_timestamps_seconds')}. "
        f"Question: {question}. Event hint: {event_hint or ''}. "
        f"Completed-counter context: {context}. Coarse candidate context: {candidate_context}. "
        "Important: the question asks for Panga playing the 2,000th level. In Endless Challenge, gameplay showing "
        "'Levels completed: 1999' before a later 'Levels completed: 2000' result screen is the 2,000th level being "
        "played, not the 1,999th level. Return JSON only with keys: event_found, event_timestamp_seconds, "
        "confidence, playing_level_2000_verified, level_2000_verified, smiling_cloud_blocks_verified, "
        "first_jump_onto_cloud_blocks_verified, evidence, evidence_frames. Only set event_found true if Mario is "
        "making the first jump onto/landing on the smiling cloud blocks in that 2,000th-level gameplay. "
        "Otherwise set event_found false."
    )


def localize_from_video(
    *,
    ffmpeg: str,
    video_path: str,
    duration: int | float | None,
    question: str,
    event_hint: str | None,
    visual_scan_seconds: int,
    frame_interval_seconds: int | float,
    temp_dir: str,
    diagnostics: list[str],
    vision_config: dict[str, Any],
    call_vision: Callable[..., dict[str, Any] | None] = call_vision_json,
) -> dict[str, Any]:
    diagnostics_start = len(diagnostics)
    scan_windows = build_scan_windows(
        duration=duration,
        scan_seconds=visual_scan_seconds,
        window_seconds=180,
        step_seconds=150,
        reason="coarse full-video level and cloud scan",
    )
    coarse_batches = extract_contact_sheets(
        ffmpeg=ffmpeg,
        video_path=video_path,
        windows=scan_windows,
        frame_interval_seconds=max(float(frame_interval_seconds or 2), 10.0),
        temp_dir=temp_dir,
        diagnostics=diagnostics,
        prefix="coarse",
        target_frames=12,
    )

    observations: list[dict[str, Any]] = []
    vision_failures = 0
    for batch in coarse_batches:
        parsed = call_vision(
            vision_config,
            image_path=str(batch["path"]),
            prompt=coarse_prompt(batch, question, event_hint),
            diagnostics=diagnostics,
        )
        if not parsed:
            vision_failures += 1
            continue
        observations.extend(collect_observations(parsed, batch))

    level_timeline = build_level_timeline(observations)
    completed_context = completed_level_counter_context(level_timeline)
    for observation in observations:
        observation["playing_level_2000_candidate"] = observation_is_playing_level_2000(observation, completed_context)
    level_windows = estimate_level_2000_windows(level_timeline, duration=duration)
    coarse_candidates = high_confidence_cloud_jump_candidates(observations, completed_context)
    coarse_candidate_timestamp = coarse_candidates[0].get("timestamp_seconds") if coarse_candidates else None
    best_candidates = sorted(
        observations,
        key=lambda item: (
            bool(item.get("playing_level_2000_candidate")),
            bool(item.get("saw_smiling_cloud_blocks")),
            item.get("level_count") in {1998, 1999, 2000, 2001, 2002},
            float(item.get("confidence") or 0.0),
        ),
        reverse=True,
    )[:8]

    if not level_windows:
        diagnostics.append("Could not build a candidate window for level 2000 from visual observations.")
        return {
            "event_timestamp_seconds": None,
            "first_cloud_jump_timestamp_seconds": None,
            "confidence": 0.0,
            "evidence": [],
            "visual_backend": vision_config["model"],
            "level_timeline": level_timeline,
            "level_2000_window": None,
            "best_candidates": best_candidates,
            "level_2000_verified": False,
            "playing_level_2000_verified": False,
            "smiling_cloud_blocks_verified": any(item.get("saw_smiling_cloud_blocks") for item in observations),
            "first_jump_onto_cloud_blocks_verified": False,
            "blocked_stage": "level_2000_localization",
            "why_not_answerable": "The visual scan could not verify or estimate the 2000th level window.",
            "vision_failures": vision_failures,
            "visual_parse_failures": sum(1 for item in diagnostics[diagnostics_start:] if item.startswith("Vision model returned")),
            "completed_level_counter_context": completed_context,
            "coarse_candidate_timestamp_seconds": coarse_candidate_timestamp,
            "micro_scan_evidence": [],
        }

    micro_windows, dense_windows = build_candidate_micro_windows(
        candidates=coarse_candidates,
        context=completed_context,
        duration=duration,
    )
    fine_windows = []
    for window in level_windows:
        contextual_window = dict(window)
        contextual_window["completed_level_counter_context"] = completed_context
        fine_windows.append(contextual_window)
        centered_window = expand_window(
            center_seconds=(float(window["start_seconds"]) + float(window["end_seconds"])) / 2,
            before_seconds=30,
            after_seconds=30,
            duration=duration,
            reason=f"fine scan inside {window.get('reason', 'level 2000 candidate')}",
        )
        centered_window["completed_level_counter_context"] = completed_context
        fine_windows.append(centered_window)
    fine_batches = []
    if micro_windows:
        fine_batches.extend(
            extract_contact_sheets(
                ffmpeg=ffmpeg,
                video_path=video_path,
                windows=micro_windows,
                frame_interval_seconds=0.5,
                temp_dir=temp_dir,
                diagnostics=diagnostics,
                prefix="micro",
                target_frames=40,
                columns=5,
                scale_width=300,
            )
        )
    if dense_windows:
        fine_batches.extend(
            extract_contact_sheets(
                ffmpeg=ffmpeg,
                video_path=video_path,
                windows=dense_windows,
                frame_interval_seconds=0.25,
                temp_dir=temp_dir,
                diagnostics=diagnostics,
                prefix="micro_dense",
                target_frames=32,
                columns=4,
                scale_width=340,
            )
        )
    fine_batches.extend(
        extract_contact_sheets(
            ffmpeg=ffmpeg,
            video_path=video_path,
            windows=fine_windows,
            frame_interval_seconds=max(0.5, min(float(frame_interval_seconds or 1), 1.0)),
            temp_dir=temp_dir,
            diagnostics=diagnostics,
            prefix="fine",
            target_frames=16,
            columns=4,
            scale_width=420,
        )
    )

    best_event: dict[str, Any] | None = None
    fine_evidence: list[dict[str, Any]] = []
    micro_scan_evidence: list[dict[str, Any]] = []
    for batch in fine_batches:
        parsed = call_vision(
            vision_config,
            image_path=str(batch["path"]),
            prompt=fine_prompt(batch, question, event_hint),
            diagnostics=diagnostics,
        )
        if not parsed:
            vision_failures += 1
            continue
        confidence = float(parsed.get("confidence") or 0.0)
        event_timestamp = parsed.get("event_timestamp_seconds")
        playing_level_verified = parse_bool(parsed.get("playing_level_2000_verified")) or parse_bool(parsed.get("level_2000_verified"))
        evidence_item = {
            "source": "vision_model",
            "visual_backend": vision_config["model"],
            "window_start_seconds": batch.get("window_start_seconds"),
            "window_end_seconds": batch.get("window_end_seconds"),
            "frame_timestamps_seconds": batch.get("frame_timestamps_seconds"),
            "window_reason": batch.get("window_reason"),
            "event_found": parse_bool(parsed.get("event_found")),
            "event_timestamp_seconds": event_timestamp,
            "confidence": round(confidence, 3),
            "playing_level_2000_verified": playing_level_verified,
            "level_2000_verified": playing_level_verified,
            "smiling_cloud_blocks_verified": parse_bool(parsed.get("smiling_cloud_blocks_verified")),
            "first_jump_onto_cloud_blocks_verified": parse_bool(parsed.get("first_jump_onto_cloud_blocks_verified")),
            "evidence_frames": parsed.get("evidence_frames") if isinstance(parsed.get("evidence_frames"), list) else [],
            "evidence": str(parsed.get("evidence") or "")[:500],
            "candidate_context": batch.get("candidate_context"),
            "completed_level_counter_context": batch.get("completed_level_counter_context"),
        }
        fine_evidence.append(evidence_item)
        if "micro" in str(batch.get("window_reason") or ""):
            micro_scan_evidence.append(evidence_item)
        if best_event is None or confidence > float(best_event.get("confidence") or 0.0):
            best_event = evidence_item
        if (
            evidence_item["event_found"]
            and evidence_item["playing_level_2000_verified"]
            and evidence_item["smiling_cloud_blocks_verified"]
            and evidence_item["first_jump_onto_cloud_blocks_verified"]
            and event_timestamp is not None
            and confidence >= LOCALIZATION_THRESHOLD
        ):
            diagnostics.append(
                "Vision verified level 2000 cloud-jump event at "
                f"{round(float(event_timestamp), 3)}s with confidence {round(confidence, 3)}."
            )
            return {
                "event_timestamp_seconds": float(event_timestamp),
                "first_cloud_jump_timestamp_seconds": float(event_timestamp),
                "confidence": confidence,
                "evidence": [evidence_item],
                "visual_backend": vision_config["model"],
                "level_timeline": level_timeline,
                "level_2000_window": level_windows[0],
                "best_candidates": best_candidates,
                "level_2000_verified": True,
                "playing_level_2000_verified": True,
                "smiling_cloud_blocks_verified": True,
                "first_jump_onto_cloud_blocks_verified": True,
                "blocked_stage": "",
                "why_not_answerable": "",
                "vision_failures": vision_failures,
                "visual_parse_failures": sum(1 for item in diagnostics[diagnostics_start:] if item.startswith("Vision model returned")),
                "completed_level_counter_context": completed_context,
                "coarse_candidate_timestamp_seconds": coarse_candidate_timestamp,
                "micro_scan_evidence": micro_scan_evidence,
            }

    diagnostics.append("Fine visual scan did not verify the requested first cloud jump in level 2000.")
    return {
        "event_timestamp_seconds": None,
        "first_cloud_jump_timestamp_seconds": None,
        "confidence": float((best_event or {}).get("confidence") or 0.0),
        "evidence": fine_evidence[:4] or ([best_event] if best_event else []),
        "visual_backend": vision_config["model"],
        "level_timeline": level_timeline,
        "level_2000_window": level_windows[0] if level_windows else None,
        "best_candidates": best_candidates,
        "level_2000_verified": bool((best_event or {}).get("level_2000_verified")),
        "playing_level_2000_verified": bool((best_event or {}).get("playing_level_2000_verified")),
        "smiling_cloud_blocks_verified": bool((best_event or {}).get("smiling_cloud_blocks_verified")),
        "first_jump_onto_cloud_blocks_verified": bool((best_event or {}).get("first_jump_onto_cloud_blocks_verified")),
        "blocked_stage": "cloud_jump_localization",
        "why_not_answerable": "The visual scan found a candidate level window but did not verify the first jump onto smiling cloud blocks.",
        "vision_failures": vision_failures,
        "visual_parse_failures": sum(1 for item in diagnostics[diagnostics_start:] if item.startswith("Vision model returned")),
        "completed_level_counter_context": completed_context,
        "coarse_candidate_timestamp_seconds": coarse_candidate_timestamp,
        "micro_scan_evidence": micro_scan_evidence,
    }
