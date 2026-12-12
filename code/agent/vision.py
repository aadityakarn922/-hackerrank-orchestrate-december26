"""Vision module for image/video frame description.

Provides cached, deterministic descriptions of creative assets using Google Gemini vision API.
Falls back to filename-based heuristics if no API key is configured.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Cache directory for vision results
CACHE_DIR = Path(__file__).parent.parent / "traces" / "vision_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Supported image extensions
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}

# Import Gemini client
try:
    from .gemini_client import describe_image as gemini_describe_image
    from .gemini_client import record_cache_hit
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


@dataclass
class MediaDescription:
    """Structured description of a media asset."""
    media_path: str
    media_type: str  # "image" | "video" | "unknown"
    description: str  # Human-readable description
    key_elements: list[str]  # Objects, text, people, actions visible
    text_content: list[str]  # OCR'd or visible text
    suggested_timestamps: list[dict[str, Any]]  # For video: notable segments
    source: str  # "vision_api" | "filename_heuristic"


def _file_hash(path: Path) -> str:
    """SHA256 hash of file contents for cache key."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _cache_path(media_path: str) -> Path:
    """Cache file path for a media asset."""
    # Use relative path from dataset/media as part of key
    rel = media_path.replace("media/", "").replace("/", "_")
    return CACHE_DIR / f"{rel}.json"


def _load_cached(media_path: str) -> MediaDescription | None:
    """Load cached description if exists."""
    cache_file = _cache_path(media_path)
    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return MediaDescription(**data)
        except Exception:
            pass
    return None


def _save_cached(media_path: str, desc: MediaDescription) -> None:
    """Save description to cache."""
    cache_file = _cache_path(media_path)
    cache_file.write_text(
        json.dumps(desc.__dict__, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def _filename_heuristic(media_path: str) -> MediaDescription:
    """Fallback description from filename when no vision API available."""
    path = Path(media_path)
    stem = path.stem
    # Clean up common patterns
    stem = stem.replace("-preview-", " ").replace("_", " ")
    # Remove trailing numbers/hashes
    import re
    stem = re.sub(r"-\d{6,}$", "", stem)
    stem = re.sub(r"-\d+$", "", stem)
    tokens = [t for t in stem.split("-") if t and not t.isdigit()]
    desc = " ".join(tokens[:8]) or "creative asset"
    ext = path.suffix.lower()
    media_type = "image" if ext in IMAGE_EXTS else ("video" if ext in VIDEO_EXTS else "unknown")
    return MediaDescription(
        media_path=media_path,
        media_type=media_type,
        description=f"Media file: {desc}",
        key_elements=[desc],
        text_content=[],
        suggested_timestamps=[],
        source="filename_heuristic"
    )


def _encode_image(image_path: Path) -> str:
    """Encode image as base64 for API."""
    with image_path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _extract_video_frames(video_path: Path, max_frames: int = 3) -> list[Path]:
    """Extract key frames from video using ffmpeg if available."""
    frames = []
    try:
        import subprocess
        # Get duration
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, text=True, timeout=10
        )
        duration = float(result.stdout.strip()) if result.stdout.strip() else 10
        # Extract frames at 25%, 50%, 75%
        for i, pct in enumerate([0.25, 0.5, 0.75]):
            if i >= max_frames:
                break
            timestamp = duration * pct
            frame_path = CACHE_DIR / f"{video_path.stem}_frame_{i}.jpg"
            subprocess.run([
                "ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path),
                "-vframes", "1", "-q:v", "2", str(frame_path)
            ], capture_output=True, timeout=15)
            if frame_path.exists():
                frames.append(frame_path)
    except Exception:
        pass
    return frames


def describe_media(media_path: str, dataset_root: str = "dataset") -> MediaDescription:
    """Describe a media asset using vision API or fallback.

    Args:
        media_path: Relative path from dataset root (e.g., "media/amazon/foo.jpg")
        dataset_root: Root directory containing media/

    Returns:
        MediaDescription with structured description
    """
    full_path = Path(dataset_root) / media_path
    if not full_path.exists():
        return MediaDescription(
            media_path=media_path,
            media_type="unknown",
            description="File not found",
            key_elements=[],
            text_content=[],
            suggested_timestamps=[],
            source="error"
        )

    # Check cache first
    cached = _load_cached(media_path)
    if cached:
        if GEMINI_AVAILABLE:
            try:
                record_cache_hit()
            except Exception:
                pass
        return cached

    # Try Gemini vision API if configured
    gemini_key = os.environ.get("GEMINI_API_KEY")
    ext = full_path.suffix.lower()

    if GEMINI_AVAILABLE and gemini_key and ext in IMAGE_EXTS:
        try:
            result = gemini_describe_image(full_path)
            # The client reports a refusal as {"error": ...} rather than raising,
            # so an exhausted quota must fall through to the heuristic instead
            # of caching an empty "vision_api" description.
            if "error" not in result:
                desc = MediaDescription(
                    media_path=media_path,
                    media_type="image",
                    description=result.get("description", ""),
                    key_elements=result.get("key_elements", []),
                    text_content=result.get("text_content", []),
                    suggested_timestamps=result.get("suggested_timestamps", []),
                    source="vision_api"
                )
                _save_cached(media_path, desc)
                return desc
        except Exception:
            pass

    if GEMINI_AVAILABLE and gemini_key and ext in VIDEO_EXTS:
        try:
            desc = _describe_video_gemini(full_path, media_path)
            _save_cached(media_path, desc)
            return desc
        except Exception:
            pass

    # Fallback to filename heuristic
    desc = _filename_heuristic(media_path)
    _save_cached(media_path, desc)
    return desc


def _describe_video_gemini(video_path: Path, media_path: str) -> MediaDescription:
    """Describe video by extracting key frames and analyzing each with Gemini."""
    frames = _extract_video_frames(video_path)
    if not frames:
        return _filename_heuristic(media_path)

    frame_descriptions = []
    for i, frame in enumerate(frames):
        try:
            result = gemini_describe_image(frame)
            if "error" not in result:
                frame_descriptions.append({
                    "frame": i + 1,
                    "description": result.get("description", ""),
                    "key_elements": result.get("key_elements", []),
                    "text_content": result.get("text_content", []),
                })
        except Exception:
            pass
        # Clean up temp frame
        try:
            frame.unlink()
        except Exception:
            pass

    if not frame_descriptions:
        return _filename_heuristic(media_path)

    # Synthesize video description using Gemini
    try:
        synthesis_prompt = f"""Synthesize these video frame descriptions into a coherent video ad summary:
{chr(10).join(f"Frame {fd['frame']}: {fd['description']} (elements: {', '.join(fd['key_elements'])}, text: {', '.join(fd['text_content'])})" for fd in frame_descriptions)}

Return JSON:
{{
  "description": "2-3 sentence video summary",
  "key_elements": ["recurring elements across frames"],
  "text_content": ["all visible text mentioned"],
  "suggested_timestamps": [
    {{"start_pct": 0.25, "end_pct": 0.5, "description": "what happens in this segment"}}
  ]
}}"""

        result = gemini_describe_image(None, custom_prompt=synthesis_prompt)
        data = {
            "description": result.get("description", ""),
            "key_elements": result.get("key_elements", []),
            "text_content": result.get("text_content", []),
            "suggested_timestamps": result.get("suggested_timestamps", []),
        }
    except Exception:
        # Fallback: simple concatenation
        data = {
            "description": " ".join(fd["description"] for fd in frame_descriptions[:3]),
            "key_elements": list(set().union(*[fd["key_elements"] for fd in frame_descriptions])),
            "text_content": list(set().union(*[fd["text_content"] for fd in frame_descriptions])),
            "suggested_timestamps": [
                {"start_pct": 0.25, "end_pct": 0.5, "description": "mid-section of video"}
            ],
        }

    return MediaDescription(
        media_path=media_path,
        media_type="video",
        description=data.get("description", ""),
        key_elements=data.get("key_elements", []),
        text_content=data.get("text_content", []),
        suggested_timestamps=data.get("suggested_timestamps", []),
        source="vision_api"
    )


def get_media_descriptions_for_ad(ad: dict[str, Any], dataset_root: str = "dataset") -> list[MediaDescription]:
    """Get descriptions for all media files linked to an ad."""
    media_paths = [p.strip() for p in (ad.get("media_path") or "").splitlines() if p.strip()]
    return [describe_media(p, dataset_root) for p in media_paths]


if __name__ == "__main__":
    # Quick test
    import sys
    if len(sys.argv) > 1:
        desc = describe_media(sys.argv[1])
        print(json.dumps(desc.__dict__, indent=2, ensure_ascii=False))