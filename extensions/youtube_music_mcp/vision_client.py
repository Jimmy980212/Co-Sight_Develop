from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests


USER_AGENT = "Co-Sight YouTube Music MCP/1.0 (music evidence tool)"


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


def image_path_to_data_url(path: str, diagnostics: list[str], *, max_bytes: int = 2_000_000) -> str:
    image_path = Path(path)
    size = image_path.stat().st_size
    if size > max_bytes:
        diagnostics.append(
            f"Vision image is {size} bytes, above the preferred {max_bytes} byte budget; "
            "using it as-is because no external image library is required."
        )
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _normalize_json_payload(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"observations": value}
    return None


def _candidate_json_texts(text: str) -> list[str]:
    stripped = (text or "").strip()
    if not stripped:
        return []

    candidates = []
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", stripped, re.I | re.S):
        candidate = match.group(1).strip()
        if candidate:
            candidates.append(candidate)
    candidates.append(stripped)
    return candidates


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract an object-shaped response from common vision-model JSON variants."""

    decoder = json.JSONDecoder()
    for candidate in _candidate_json_texts(text):
        try:
            normalized = _normalize_json_payload(json.loads(candidate))
        except json.JSONDecodeError:
            normalized = None
        if normalized is not None:
            return normalized

        for start, character in enumerate(candidate):
            if character not in "{[":
                continue
            try:
                value, _ = decoder.raw_decode(candidate[start:])
            except json.JSONDecodeError:
                continue
            normalized = _normalize_json_payload(value)
            if normalized is not None:
                return normalized
    return None


def extract_chat_text(raw: dict[str, Any]) -> str:
    choices = raw.get("choices") if isinstance(raw, dict) else None
    if not choices or not isinstance(choices, list):
        return ""
    message = choices[0].get("message") or {}
    content_value = message.get("content")
    if isinstance(content_value, str):
        return content_value
    if isinstance(content_value, list):
        parts = []
        for item in content_value:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return ""


def call_vision_json(
    config: dict[str, Any],
    *,
    image_path: str,
    prompt: str,
    diagnostics: list[str],
    retries: int = 3,
    session: requests.Session | None = None,
) -> dict[str, Any] | None:
    client = session or requests.Session()
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_path_to_data_url(image_path, diagnostics)}},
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
        for attempt in range(1, retries + 1):
            try:
                response = client.post(url, headers=headers, json=payload, timeout=60)
                if response.status_code == 404:
                    last_error = f"{url} returned 404"
                    break
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    last_error = f"{url} returned HTTP {response.status_code}"
                    if attempt < retries:
                        time.sleep(0.5 * (2 ** (attempt - 1)))
                        continue
                response.raise_for_status()
                text = extract_chat_text(response.json())
                parsed = extract_json_object(text)
                if parsed is None:
                    shape = "JSON-like text that could not be parsed" if re.search(r"[{\[]", text) else "non-JSON output"
                    diagnostics.append(f"Vision model returned {shape}: {text[:300]}")
                return parsed
            except Exception as exc:
                last_error = str(exc)
                if attempt < retries:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                    continue
        diagnostics.append(f"Vision request failed for {url}: {last_error}")
    return None
