"""Minimal Gemini client using google.genai SDK.

Reads GEMINI_API_KEY from environment.
Uses GEMINI_MODEL env var (default: gemini-3.8-flash).
Tracks API calls for reporting.
"""

from __future__ import annotations

import os
import json
import re
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types


@dataclass
class GeminiConfig:
    """Configuration for Gemini client."""
    api_key: str
    model: str = "gemini-3.8-flash"


# Call tracking for reporting
_api_calls = {"vision": 0, "text": 0}
_cache_hits = 0

# Quota circuit breaker.  Once the free tier is exhausted the API answers
# RESOURCE_EXHAUSTED for every remaining request, so the client stops asking
# and lets the caller fall back to the deterministic path.
_quota_exhausted = False
_quota_reason = ""

# In-memory prompt cache.  The same prompt is often asked more than once (for
# example the same creative recommendation across a re-run), and a cached
# answer costs nothing and consumes no quota.
_prompt_cache: dict[str, dict[str, Any]] = {}


def reset_call_counts() -> None:
    """Reset API call counters and the quota breaker."""
    global _api_calls, _cache_hits, _quota_exhausted, _quota_reason
    _api_calls = {"vision": 0, "text": 0}
    _cache_hits = 0
    _quota_exhausted = False
    _quota_reason = ""
    _prompt_cache.clear()


def get_call_counts() -> dict[str, int]:
    """Get current API call counts and cache hits."""
    return {"vision_calls": _api_calls["vision"], "text_calls": _api_calls["text"], "cache_hits": _cache_hits}


def quota_exhausted() -> bool:
    """True when the API has refused further requests for this run."""
    return _quota_exhausted


def quota_reason() -> str:
    """Why the circuit breaker tripped, for the run report."""
    return _quota_reason


def _trip_quota(error: Exception) -> None:
    """Record a quota refusal so later calls short-circuit."""
    global _quota_exhausted, _quota_reason
    _quota_exhausted = True
    _quota_reason = str(error)[:300]


def _is_quota_error(error: Exception) -> bool:
    """Detect the quota/permission refusals worth short-circuiting."""
    text = str(error).upper()
    return (
        "RESOURCE_EXHAUSTED" in text
        or "429" in text
        or "QUOTA" in text
        or "PERMISSION_DENIED" in text
        or "BILLING" in text
    )


def record_vision_call() -> None:
    _api_calls["vision"] += 1


def record_text_call() -> None:
    _api_calls["text"] += 1


def record_cache_hit() -> None:
    global _cache_hits
    _cache_hits += 1


def _cache_key(prompt: str) -> str:
    """Stable key for a prompt."""
    import hashlib
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def get_config() -> GeminiConfig | None:
    """Load config from environment. Returns None if not configured."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
    return GeminiConfig(api_key=api_key, model=model)


def _make_client(config: GeminiConfig) -> genai.Client:
    """Create Gemini client."""
    return genai.Client(api_key=config.api_key)


def describe_image(image_path: str | None, config: GeminiConfig | None = None, custom_prompt: str | None = None) -> dict[str, Any]:
    """Describe a marketing creative image using Gemini vision.

    Returns structured JSON with:
    - description: 2-3 sentence summary
    - key_elements: list of visible objects/people/settings
    - text_content: list of visible text (headlines, CTAs, prices, offers)
    - composition: framing/style description
    - suggested_timestamps: for video (empty for images)

    If image_path is None, uses custom_prompt for text-only generation (e.g., video synthesis).
    """
    if config is None:
        config = get_config()
    if config is None:
        return {"error": "GEMINI_API_KEY not set"}
    if quota_exhausted():
        return {"error": "Gemini quota exhausted; using the deterministic fallback"}

    client = _make_client(config)

    if custom_prompt is not None:
        # Text-only generation (e.g., video frame synthesis)
        record_text_call()
        prompt = custom_prompt
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    else:
        # Image description
        record_vision_call()
        from pathlib import Path
        path = Path(image_path)
        if not path.exists():
            return {"error": f"File not found: {image_path}"}

        image_bytes = path.read_bytes()

        prompt = """Describe this marketing creative image in detail. Focus on:
1. What product, brand, or offer is shown
2. Key visual elements (people, objects, settings, colors, composition)
3. Any visible text, headlines, CTAs, prices, offers, logos
4. Composition and framing (close-up, lifestyle, product-only, etc.)
5. Notable details that could affect ad performance

Return ONLY valid JSON with this exact structure:
{
  "description": "2-3 sentence summary",
  "key_elements": ["element1", "element2", ...],
  "text_content": ["visible text 1", "visible text 2", ...],
  "composition": "framing and style description",
  "suggested_timestamps": []
}"""

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    types.Part.from_text(text=prompt),
                ],
            )
        ]

    try:
        response = client.models.generate_content(
            model=config.model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=1024,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:
        if _is_quota_error(exc):
            _trip_quota(exc)
        return {"error": str(exc)[:300]}

    # Parse JSON from response
    text = response.text or ""
    try:
        # Try direct JSON parse first
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown/code block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"error": "Failed to parse JSON", "raw": text}


def generate_json(prompt: str, config: GeminiConfig | None = None) -> dict[str, Any]:
    """Send a text prompt to Gemini and parse the JSON response.

    Used for structured extraction (question parsing) and recommendation
    generation.  Returns a dict on success or ``{"error": ...}`` on failure.

    Repeated prompts are served from an in-memory cache, and once the API
    refuses for quota the circuit breaker short-circuits every later call so
    the run falls back instead of burning time on refusals.
    """
    # Check cache FIRST — serve cached responses even without an API key
    key = _cache_key(prompt)
    if key in _prompt_cache:
        record_cache_hit()
        return _prompt_cache[key]

    if config is None:
        config = get_config()
    if config is None:
        return {"error": "GEMINI_API_KEY not set"}

    if quota_exhausted():
        return {"error": "Gemini quota exhausted; using the deterministic fallback"}

    record_text_call()
    client = _make_client(config)
    try:
        response = client.models.generate_content(
            model=config.model,
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=2048,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:
        if _is_quota_error(exc):
            _trip_quota(exc)
        return {"error": str(exc)[:300]}

    text = response.text or ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = {"error": "Failed to parse JSON", "raw": text}
        else:
            data = {"error": "Failed to parse JSON", "raw": text}
    _prompt_cache[key] = data
    return data


def describe_video_frames(frame_paths: list[str], config: GeminiConfig | None = None) -> dict[str, Any]:
    """Describe video by analyzing multiple frames.

    Returns structured JSON with synthesized video description.
    """
    if config is None:
        config = get_config()
    if config is None:
        return {"error": "GEMINI_API_KEY not set"}

    client = _make_client(config)

    # Analyze each frame
    frame_descriptions = []
    for i, frame_path in enumerate(frame_paths):
        result = describe_image(frame_path, config)
        if "error" not in result:
            frame_descriptions.append(f"Frame {i+1}: {result.get('description', '')}")
        else:
            frame_descriptions.append(f"Frame {i+1}: [error: {result['error']}]")

    # Synthesize
    synthesis_prompt = f"""Synthesize these video frame descriptions into a coherent video ad summary:

{chr(10).join(frame_descriptions)}

Return ONLY valid JSON:
{{
  "description": "2-3 sentence video summary",
  "key_elements": ["recurring elements across frames"],
  "text_content": ["all visible text mentioned across frames"],
  "composition": "video style and pacing description",
  "suggested_timestamps": [
    {{"start_pct": 0.25, "end_pct": 0.5, "description": "what happens in this segment"}}
  ]
}}"""

    response = client.models.generate_content(
        model=config.model,
        contents=synthesis_prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=1024,
            response_mime_type="application/json",
        ),
    )

    text = response.text or ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return {"error": "Failed to parse JSON", "raw": text}


if __name__ == "__main__":
    import sys
    config = get_config()
    if not config:
        print("GEMINI_API_KEY not set in environment")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: python gemini_client.py <image_path>")
        sys.exit(1)

    result = describe_image(sys.argv[1], config)
    print(json.dumps(result, indent=2, ensure_ascii=False))