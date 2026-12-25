"""Hermes image generation, video generation, and transcription backends for Muse Code.

Stdlib only. Reads the active profile's Muse Code subscription credential via
``auth_cache.resolve_api_key()`` so no separate login or API key is required.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import wave
from array import array
from pathlib import Path
from typing import Any

if __package__:
    from .auth_cache import (
        DEFAULT_BASE_URL,
        MediaJobError,
        MetaApiError,
        api_download_bytes,
        api_json,
        api_multipart,
        download_with_retry,
        generated_cache_dir,
        guard_local_read,
        image_input_to_url,
        job_failure_text,
        job_succeeded,
        poll_job,
        resolve_api_key,
    )
    from .video_inputs import (
        MAX_AUDIOS,
        MAX_CLIP_SECS,
        MAX_CLIPS,
        RATIO_SIZES,
        ClipUploads,
        audio_references,
        fit_clip,
        image_ratio,
        nearest_ratio,
        probe_clip,
    )
else:
    from auth_cache import (
        DEFAULT_BASE_URL,
        MediaJobError,
        MetaApiError,
        api_download_bytes,
        api_json,
        api_multipart,
        download_with_retry,
        generated_cache_dir,
        guard_local_read,
        image_input_to_url,
        job_failure_text,
        job_succeeded,
        poll_job,
        resolve_api_key,
    )
    from video_inputs import (
        MAX_AUDIOS,
        MAX_CLIP_SECS,
        MAX_CLIPS,
        RATIO_SIZES,
        ClipUploads,
        audio_references,
        fit_clip,
        image_ratio,
        nearest_ratio,
        probe_clip,
    )

logger = logging.getLogger(__name__)

PROVIDER_NAME = "muse-code"
PROVIDER_DISPLAY = "Muse Code (subscription)"

_ASPECT_SIZES = {
    "landscape": "1536x1024",
    "square": "1024x1024",
    "portrait": "1024x1536",
}
_DEFAULT_IMAGE_MODEL = "muse-image-2.0"
_IMAGE_MODELS = (
    {
        "id": "muse-image-2.0",
        "display": "Muse Image 2.0",
        "speed": "~10s",
        "strengths": "Agentic image generation and multi-reference editing (up to 10 refs)",
    },
    {
        "id": "muse-image-1.0",
        "display": "Muse Image 1.0",
        "speed": "~10s",
        "strengths": "Meta Muse Image 1.0 generation",
    },
)

_DEFAULT_VIDEO_MODEL = "muse-video-2.0"
_VIDEO_MODELS = (
    {
        "id": "muse-video-2.0",
        "display": "Muse Video 2.0",
        "speed": "~1-4min",
        "strengths": "720p video with sound (4-30s) from text, images, clips and audio; "
        "continues and edits clips",
    },
)
# The values POST /v1/videos documents. It names the aspect ratio field ``ratio``.
_VIDEO_RATIOS = tuple(RATIO_SIZES)
_VIDEO_RESOLUTIONS = ("720p",)
_MAX_VIDEO_REFERENCE_IMAGES = 20
_VIDEO_JOB_FIELDS = ("status", "created_at", "completed_at", "duration", "ratio", "prompt")

_DEFAULT_STT_MODEL = "muse-voice-transcribe-1.0"
_STT_MODELS = (
    {
        "id": "muse-voice-transcribe-1.0",
        "display": "Muse Voice Transcribe 1.0",
    },
)
# Meta takes mono 16-bit PCM WAV at these rates, up to 10 minutes and 32 MB.
_ASR_WAV_RATES = (16000, 24000)
_MAX_ASR_BYTES = 32 * 1024 * 1024
_MAX_ASR_SECS = 600
# A longer recording is cut at the quietest moment of the last seconds before the limit.
_ASR_CUT_WINDOW_SECS = 20
_MAX_ASR_PARTS = 24
_ASR_ATTEMPTS = 3
# ``languageBias`` takes these names; Hermes passes ISO 639-1 codes.
_ASR_LANGUAGES = {
    "ar": "Arabic",
    "bn": "Bengali",
    "nl": "Dutch",
    "en": "English",
    "fr": "French",
    "de": "German",
    "he": "Hebrew",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "ms": "Malay",
    "zh": "Mandarin Chinese",
    "mr": "Marathi",
    "pl": "Polish",
    "pt": "Portuguese",
    "es": "Spanish",
    "tl": "Tagalog",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
}
_ALLOWED_STT_MODES = frozenset({"PUSH_TO_TALK", "ENDPOINTING", "DIARIZATION"})


def _load_top_config(section: str) -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config
    except ImportError:
        return {}
    try:
        cfg = load_config()
    except Exception:
        return {}
    if not isinstance(cfg, dict):
        return {}
    top = cfg.get(section)
    return top if isinstance(top, dict) else {}


def _load_section_config(section: str) -> dict[str, Any]:
    sub = _load_top_config(section).get(PROVIDER_NAME)
    return sub if isinstance(sub, dict) else {}


try:
    from agent.image_gen_provider import (
        DEFAULT_ASPECT_RATIO as _IMG_DEFAULT_ASPECT,
    )
    from agent.image_gen_provider import (
        ImageGenProvider as _ImageGenBase,
    )
    from agent.image_gen_provider import (
        error_response as _img_error_response,
    )
    from agent.image_gen_provider import (
        normalize_reference_images as _normalize_refs,
    )
    from agent.image_gen_provider import (
        resolve_aspect_ratio as _resolve_aspect_ratio,
    )
    from agent.image_gen_provider import (
        save_b64_image as _save_b64_image,
    )
    from agent.image_gen_provider import (
        save_url_image as _save_url_image,
    )
    from agent.image_gen_provider import (
        success_response as _img_success_response,
    )

    _HAS_IMAGE_GEN = True
except ImportError:
    _HAS_IMAGE_GEN = False
    _IMG_DEFAULT_ASPECT = "landscape"

    class _ImageGenBase:  # type: ignore[no-redef]
        pass

    def _resolve_aspect_ratio(value: str | None) -> str:
        v = value.strip().lower() if isinstance(value, str) else ""
        return v if v in _ASPECT_SIZES else "landscape"

    def _normalize_refs(value: Any) -> list[str] | None:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return None
        return [item.strip() for item in value if isinstance(item, str) and item.strip()] or None

    def _save_b64_image(b64_data: str, *, prefix: str = "image", extension: str = "webp") -> Path:
        raw = base64.b64decode(b64_data)
        out = generated_cache_dir("images") / f"{prefix}_{os.urandom(6).hex()}.{extension}"
        out.write_bytes(raw)
        return out

    def _save_url_image(url: str, *, prefix: str = "image") -> Path:
        raw, _ = api_download_bytes(url, api_key=resolve_api_key()[0])
        out = generated_cache_dir("images") / f"{prefix}_{os.urandom(6).hex()}.webp"
        out.write_bytes(raw)
        return out

    def _img_success_response(
        *,
        image: str,
        model: str,
        prompt: str,
        aspect_ratio: str,
        provider: str,
        modality: str = "text",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "success": True,
            "image": image,
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "modality": modality,
            "provider": provider,
        }
        for k, v in (extra or {}).items():
            payload.setdefault(k, v)
        return payload

    def _img_error_response(
        *,
        error: str,
        error_type: str = "provider_error",
        provider: str = "",
        model: str = "",
        prompt: str = "",
        aspect_ratio: str = "landscape",
    ) -> dict[str, Any]:
        return {
            "success": False,
            "image": None,
            "error": error,
            "error_type": error_type,
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "provider": provider,
        }


try:
    from agent.video_gen_provider import (
        DEFAULT_ASPECT_RATIO as _VID_DEFAULT_ASPECT,
    )
    from agent.video_gen_provider import (
        DEFAULT_RESOLUTION as _VID_DEFAULT_RESOLUTION,
    )
    from agent.video_gen_provider import (
        VideoGenProvider as _VideoGenBase,
    )
    from agent.video_gen_provider import (
        error_response as _vid_error_response,
    )
    from agent.video_gen_provider import (
        save_bytes_video as _save_bytes_video,
    )
    from agent.video_gen_provider import (
        success_response as _vid_success_response,
    )

    _HAS_VIDEO_GEN = True
except ImportError:
    _HAS_VIDEO_GEN = False
    _VID_DEFAULT_ASPECT = "16:9"
    _VID_DEFAULT_RESOLUTION = "720p"

    class _VideoGenBase:  # type: ignore[no-redef]
        pass

    def _save_bytes_video(raw: bytes, *, prefix: str = "video", extension: str = "mp4") -> Path:
        out = generated_cache_dir("videos") / f"{prefix}_{os.urandom(6).hex()}.{extension}"
        out.write_bytes(raw)
        return out

    def _vid_success_response(
        *,
        video: str,
        model: str,
        prompt: str,
        modality: str = "text",
        aspect_ratio: str = "",
        duration: int = 0,
        provider: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "success": True,
            "video": video,
            "model": model,
            "prompt": prompt,
            "modality": modality,
            "aspect_ratio": aspect_ratio,
            "duration": int(duration) if duration else 0,
            "provider": provider,
        }
        for k, v in (extra or {}).items():
            payload.setdefault(k, v)
        return payload

    def _vid_error_response(
        *,
        error: str,
        error_type: str = "provider_error",
        provider: str = "",
        model: str = "",
        prompt: str = "",
        aspect_ratio: str = "",
    ) -> dict[str, Any]:
        return {
            "success": False,
            "video": None,
            "error": error,
            "error_type": error_type,
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "provider": provider,
        }


try:
    from agent.transcription_provider import TranscriptionProvider as _TranscriptionBase

    _HAS_TRANSCRIPTION = True
except ImportError:
    _HAS_TRANSCRIPTION = False

    class _TranscriptionBase:  # type: ignore[no-redef]
        pass


_IMAGE_OPTIONS = {
    "output_format": ("png", "jpeg", "webp"),
    "reasoning_strength": ("low", "high"),
}


def _image_options(kwargs: dict[str, Any]) -> dict[str, str]:
    """The optional image fields set by the caller or under ``image_gen.muse-code``."""
    cfg = _load_section_config("image_gen")
    options = {}
    for name, allowed in _IMAGE_OPTIONS.items():
        value = str(kwargs.get(name) or cfg.get(name) or "").strip().lower()
        value = "jpeg" if value == "jpg" else value
        if value in allowed:
            options[name] = value
        elif value:
            logger.warning("Ignoring image_gen.muse-code.%s: use one of %s", name, ", ".join(allowed))
    return options


class MuseCodeImageGenProvider(_ImageGenBase):
    """Meta Muse Image 2.0 / 1.0 backend using the Muse Code subscription credential."""

    _base_url = DEFAULT_BASE_URL

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return PROVIDER_DISPLAY

    def is_available(self) -> bool:
        return bool(resolve_api_key()[0])

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(item) for item in _IMAGE_MODELS]

    def default_model(self) -> str:
        configured = str(_load_section_config("image_gen").get("model") or "").strip()
        return configured or _DEFAULT_IMAGE_MODEL

    def capabilities(self) -> dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": 10}

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = _IMG_DEFAULT_ASPECT,
        *,
        image_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        aspect = _resolve_aspect_ratio(aspect_ratio)
        model_id = str(kwargs.get("model") or "").strip() or self.default_model()
        if not clean_prompt:
            return _img_error_response(
                error="prompt is required",
                error_type="invalid_request",
                provider=PROVIDER_NAME,
                model=model_id,
                aspect_ratio=aspect,
            )
        api_key, _ = resolve_api_key()
        if not api_key:
            return _img_error_response(
                error="Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
                error_type="auth_required",
                provider=PROVIDER_NAME,
                model=model_id,
                prompt=clean_prompt,
                aspect_ratio=aspect,
            )

        sources: list[str] = []
        if isinstance(image_url, str) and image_url.strip():
            sources.append(image_url.strip())
        for ref in _normalize_refs(reference_image_urls) or ():
            if ref not in sources:
                sources.append(ref)
        sources = sources[:10]

        size = _ASPECT_SIZES.get(aspect, "1024x1024")
        modality = "image" if sources else "text"
        options = _image_options(kwargs)
        try:
            if sources:
                image_urls = [image_input_to_url(src) for src in sources]
                resp = api_json(
                    "POST",
                    "/images/edits",
                    {
                        "model": model_id,
                        "prompt": clean_prompt,
                        "images": [{"image_url": url} for url in image_urls],
                        "size": size,
                        "n": 1,
                        **options,
                    },
                    api_key=api_key,
                    base_url=self._base_url,
                    timeout=120.0,
                )
            else:
                resp = api_json(
                    "POST",
                    "/images/generations",
                    {
                        "model": model_id,
                        "prompt": clean_prompt,
                        "size": size,
                        "n": 1,
                        **options,
                    },
                    api_key=api_key,
                    base_url=self._base_url,
                    timeout=120.0,
                )
        except (MetaApiError, ValueError, OSError) as exc:
            err_type = "api_error" if isinstance(exc, MetaApiError) else "invalid_request"
            return _img_error_response(
                error=f"Muse image generation failed: {exc}",
                error_type=err_type,
                provider=PROVIDER_NAME,
                model=model_id,
                prompt=clean_prompt,
                aspect_ratio=aspect,
            )

        items = resp.get("data")
        first = items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else {}
        b64 = first.get("b64_json")
        url = first.get("url")
        try:
            if isinstance(b64, str) and b64:
                extension = {"jpeg": "jpg"}.get(output_format := options.get("output_format", "webp"))
                image_ref = str(
                    _save_b64_image(b64, prefix="muse-code", extension=extension or output_format)
                )
            elif isinstance(url, str) and url:
                image_ref = str(_save_url_image(url, prefix="muse-code"))
            else:
                return _img_error_response(
                    error="Meta image response contained neither b64_json nor URL",
                    error_type="empty_response",
                    provider=PROVIDER_NAME,
                    model=model_id,
                    prompt=clean_prompt,
                    aspect_ratio=aspect,
                )
        except Exception as exc:
            return _img_error_response(
                error=f"Failed to save Muse image: {type(exc).__name__}: {exc}",
                error_type="io_error",
                provider=PROVIDER_NAME,
                model=model_id,
                prompt=clean_prompt,
                aspect_ratio=aspect,
            )

        extra: dict[str, Any] = {"size": size}
        if first.get("revised_prompt"):
            extra["revised_prompt"] = first["revised_prompt"]
        if sources:
            extra["reference_count"] = len(sources)
        return _img_success_response(
            image=image_ref,
            model=model_id,
            prompt=clean_prompt,
            aspect_ratio=aspect,
            provider=PROVIDER_NAME,
            modality=modality,
            extra=extra,
        )


class MuseCodeVideoGenProvider(_VideoGenBase):
    """Meta Muse Video 2.0 backend (POST /v1/videos -> poll -> download MP4)."""

    _base_url = DEFAULT_BASE_URL
    _poll_interval_s = 10.0
    _poll_deadline_s = 600.0
    _download_backoff_s = 2.0

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return PROVIDER_DISPLAY

    def is_available(self) -> bool:
        return bool(resolve_api_key()[0])

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(item) for item in _VIDEO_MODELS]

    def default_model(self) -> str:
        configured = str(_load_section_config("video_gen").get("model") or "").strip()
        return configured or _DEFAULT_VIDEO_MODEL

    def capabilities(self) -> dict[str, Any]:
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": list(_VIDEO_RATIOS),
            "resolutions": list(_VIDEO_RESOLUTIONS),
            "min_duration": 4,
            "max_duration": 30,
            # Every video has sound and the API has no switch for it.
            "supports_audio": False,
            "supports_negative_prompt": False,
            "supports_seed": False,
            "supports_upscale": False,
            "max_reference_images": _MAX_VIDEO_REFERENCE_IMAGES,
            "max_reference_videos": MAX_CLIPS,
            "max_reference_audios": MAX_AUDIOS,
            "accepts_local_image_paths": True,
            "aspect_ratio_follows_input": True,
            "video_input": {
                "params": ["duration", "aspect_ratio"],
                "aspect_ratios": list(_VIDEO_RATIOS),
                "min_duration": 4,
                "max_duration": 30,
                "reference_keys": ["reference_image_urls"],
                "note": "video_url: continue this clip from its last frame. Describe only what "
                "happens next and call the clip 'the previous video'. The result is only the new "
                "part. For a Muse video also pass source_request_id, so that nothing is uploaded.",
            },
            "description_notes": [
                "The video always has sound. Describe the sound you want, or ask for "
                "'no speech' or 'no music'.",
                "Call images @Image1, @Image2 and so on in the prompt: image_url first, then "
                "reference_image_urls in order.",
                "To edit a clip, pass it in reference_video_urls and state the change, such as "
                "'Edit @Video1: make the jacket red. Keep everything else and the original audio.' "
                "Clips are 4 to 30 seconds, 30 in all. Omit duration to keep the clip's length.",
                "reference_audio_urls are @Audio1 and so on: a voice to speak with or music to use.",
            ],
        }

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        image_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        duration: int | None = None,
        aspect_ratio: str | None = None,
        resolution: str = _VID_DEFAULT_RESOLUTION,
        negative_prompt: str | None = None,
        audio: bool | None = None,
        seed: int | None = None,
        reference_video_urls: list[str] | None = None,
        reference_audio_urls: list[str] | None = None,
        video_url: str | None = None,
        source_request_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Make a video; ``video_url`` or ``source_request_id`` names a clip to continue."""
        del resolution, negative_prompt, audio, seed, kwargs
        clean_prompt = (prompt or "").strip()
        model_id = str(model or "").strip() or self.default_model()
        payload: dict[str, Any] = {
            "model": model_id,
            "prompt": clean_prompt,
            "ratio": aspect_ratio if aspect_ratio in _VIDEO_RATIOS else "",
            "resolution": _VIDEO_RESOLUTIONS[0],
        }

        def fail(error: str, error_type: str, job_id: str = "") -> dict[str, Any]:
            result = _vid_error_response(
                error=error,
                error_type=error_type,
                provider=PROVIDER_NAME,
                model=model_id,
                prompt=clean_prompt,
                aspect_ratio=payload["ratio"] or _VID_DEFAULT_ASPECT,
            )
            if job_id:
                result["job_id"] = job_id
            return result

        if not clean_prompt:
            return fail("prompt is required", "invalid_request")
        api_key, _ = resolve_api_key()
        if not api_key:
            return fail(
                "Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
                "missing_credentials",
            )

        video_id = ""
        uploads = ClipUploads(api_key, self._base_url)
        try:
            self._add_inputs(
                payload,
                uploads,
                first_frame=image_url.strip() if isinstance(image_url, str) else "",
                images=_normalize_refs(reference_image_urls) or [],
                clips=_normalize_refs(reference_video_urls) or [],
                audios=_normalize_refs(reference_audio_urls) or [],
                source=str(video_url or "").strip(),
                source_job=str(source_request_id or "").strip(),
                duration=duration,
                api_key=api_key,
            )
            try:
                job = api_json(
                    "POST",
                    "/videos",
                    payload,
                    api_key=api_key,
                    base_url=self._base_url,
                    timeout=60.0,
                )
            except MetaApiError as exc:
                if exc.status or not exc.transient:
                    raise
                return fail(
                    f"Meta did not answer the video request ({exc.message}). The job may have "
                    "been accepted, so do not submit it again right away",
                    "submit_unconfirmed",
                )
            video_id = str(job.get("id") or "").strip()
            if not video_id:
                return fail("Meta video response missing job id", "api_error")
            job = self._wait(video_id, job, api_key)
            uploads.delete()
            if not job_succeeded(job):
                return fail(job_failure_text(job), "job_failed", video_id)
            clip_job = "previous_video" in payload or "reference_videos" in payload
            return _vid_success_response(
                video=self._save(video_id, api_key),
                model=model_id,
                prompt=clean_prompt,
                modality="video" if clip_job else "image" if "reference_images" in payload else "text",
                aspect_ratio=payload["ratio"],
                duration=payload["duration"],
                provider=PROVIDER_NAME,
                # Hermes passes ``request_id`` back as source_request_id to continue this video.
                extra={
                    "job_id": video_id,
                    "request_id": video_id,
                    "resolution": _VIDEO_RESOLUTIONS[0],
                },
            )
        except MediaJobError as exc:
            return fail(
                f"Muse video job {video_id} {exc.message}. It has used quota and Meta keeps a "
                "finished video for 30 days, so do not submit it again; call muse_video_fetch "
                f"with job_id={video_id!r} to get it",
                exc.error_type or "download_failed",
                video_id,
            )
        except ValueError as exc:
            uploads.delete()
            return fail(f"Muse video generation failed: {exc}", "invalid_request", video_id)
        except Exception as exc:
            if not video_id:
                uploads.delete()
            err_type = "api_error" if isinstance(exc, MetaApiError) else "provider_error"
            return fail(f"Muse video generation failed: {exc}", err_type, video_id)

    def _add_inputs(
        self,
        payload: dict[str, Any],
        uploads: ClipUploads,
        *,
        first_frame: str,
        images: list[str],
        clips: list[str],
        audios: list[str],
        source: str,
        source_job: str,
        duration: Any,
        api_key: str,
    ) -> None:
        """Add the media, the aspect ratio and the duration to a video request.

        Everything is checked before the first upload, and nothing here starts a job.
        """
        if first_frame:
            images = [first_frame, *(i for i in images if i != first_frame)]
        if len(images) > _MAX_VIDEO_REFERENCE_IMAGES:
            raise ValueError(
                f"Muse Video takes at most {_MAX_VIDEO_REFERENCE_IMAGES} images, got {len(images)}"
            )
        if len(clips) > MAX_CLIPS:
            raise ValueError(f"Muse Video takes at most {MAX_CLIPS} clips, got {len(clips)}")
        if any(c.lower().startswith(("http://", "data:")) for c in [*clips, source]):
            raise ValueError("clips must be https:// URLs or local files")

        image_urls = [image_input_to_url(i) for i in images]
        local = {c: probe_clip(c) for c in clips if not c.lower().startswith("https://")}
        if sum(clip.secs for clip in local.values()) > MAX_CLIP_SECS:
            raise ValueError(f"reference clips may be {MAX_CLIP_SECS:g} seconds in all; trim them first")
        source_is_local = bool(source) and not source.lower().startswith("https://")
        source_clip = probe_clip(source) if source_is_local and not source_job else None

        if not payload["ratio"]:
            ratio = self._job_ratio(source_job, api_key) if source_job else ""
            shaped = source_clip or next(iter(local.values()), None)
            if not ratio and source_job and source_is_local:
                # Only a hint: the job id is what Meta gets, so an unreadable copy is no error.
                with contextlib.suppress(OSError, ValueError, RuntimeError):
                    shaped = probe_clip(source)
            if not ratio and shaped:
                ratio = nearest_ratio(shaped.width, shaped.height)
            if not ratio and first_frame:
                ratio = image_ratio(image_urls[0]) or ""
            payload["ratio"] = ratio or _VID_DEFAULT_ASPECT
        if duration is None and len(clips) == 1 and local and not (source or source_job):
            duration = round(local[clips[0]].secs)
        payload["duration"] = 4 if duration is None else max(4, min(30, int(duration)))

        if image_urls:
            payload["reference_images"] = [{"image_url": url} for url in image_urls]
        with tempfile.TemporaryDirectory(prefix="muse-video-") as tmp:
            folder = Path(tmp)
            if audios:
                payload["reference_audios"] = audio_references(audios, folder)
            fitted = {
                name: fit_clip(clip, payload["ratio"], folder / f"clip-{index}.mp4")
                for index, (name, clip) in enumerate(local.items())
            }
            if source_clip:
                fitted[source] = fit_clip(source_clip, payload["ratio"], folder / "source.mp4")
            if clips:
                payload["reference_videos"] = [
                    uploads.add(fitted[c]) if c in fitted else {"video_url": c} for c in clips
                ]
            if source_job:
                payload["previous_video"] = {"video_id": source_job}
            elif source:
                payload["previous_video"] = (
                    uploads.add(fitted[source]) if source_clip else {"video_url": source}
                )

        prompt = payload["prompt"]
        if "previous_video" in payload:
            if not re.search(r"\b(continue|previous video)\b", prompt, re.IGNORECASE):
                payload["prompt"] = f"Continue the previous video. {prompt}"
        elif first_frame and "@Image1" not in prompt:
            # The API has no first-frame field; the prompt says what each image is for.
            payload["prompt"] = f"Open on @Image1. {prompt}"

    def _job_ratio(self, job_id: str, api_key: str) -> str:
        """The aspect ratio of an earlier video, which its continuation has to share."""
        try:
            job = api_json(
                "GET", self._job_path(job_id), api_key=api_key, base_url=self._base_url, timeout=30.0
            )
        except MetaApiError:
            return ""
        ratio = str(job.get("ratio") or "")
        return ratio if ratio in _VIDEO_RATIOS else ""

    @staticmethod
    def _job_path(job_id: str) -> str:
        return f"/videos/{urllib.parse.quote(job_id, safe='')}"

    def recent_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        """The subscription's latest video jobs, newest first."""
        reply = api_json(
            "GET",
            f"/videos?limit={max(1, min(int(limit), 50))}",
            api_key=self._require_key(),
            base_url=self._base_url,
            timeout=30.0,
        )
        jobs = []
        for job in reply.get("data") or ():
            if isinstance(job, dict) and job.get("id"):
                shown = {k: job[k] for k in _VIDEO_JOB_FIELDS if job.get(k) is not None}
                if isinstance(shown.get("prompt"), str):
                    shown["prompt"] = shown["prompt"][:200]
                jobs.append({"job_id": str(job["id"]), **shown})
        return jobs

    @staticmethod
    def _require_key() -> str:
        api_key, _ = resolve_api_key()
        if not api_key:
            raise ValueError(
                "Muse Code subscription key not configured. Run `hermes auth add muse-code`."
            )
        return api_key

    def fetch_job(self, job_id: str) -> str:
        """Wait for a job that was already submitted and return the path of its video."""
        video_id = str(job_id or "").strip()
        if not video_id:
            raise ValueError("job id is required")
        api_key = self._require_key()
        job = self._wait(video_id, {}, api_key)
        if not job_succeeded(job):
            raise MetaApiError(job_failure_text(job))
        return self._save(video_id, api_key)

    def _wait(self, video_id: str, job: dict[str, Any], api_key: str) -> dict[str, Any]:
        return poll_job(
            self._job_path(video_id),
            job,
            api_key=api_key,
            base_url=self._base_url,
            interval_s=self._poll_interval_s,
            deadline_s=self._poll_deadline_s,
        )

    def _save(self, video_id: str, api_key: str) -> str:
        raw = download_with_retry(
            f"{self._job_path(video_id)}/content",
            api_key=api_key,
            base_url=self._base_url,
            backoff_s=self._download_backoff_s,
        )
        if not raw:
            raise MediaJobError("returned empty content", error_type="empty_response")
        return str(_save_bytes_video(raw, prefix="muse-code", extension="mp4"))


def _is_asr_wav(path: Path) -> bool:
    """True when Meta takes the file as it is: mono 16-bit PCM WAV at a supported rate."""
    try:
        with wave.open(str(path), "rb") as wav:
            return (
                wav.getnchannels() == 1
                and wav.getsampwidth() == 2
                and wav.getframerate() in _ASR_WAV_RATES
            )
    except (wave.Error, EOFError, OSError):
        return False


def _quietest_frame(pcm: bytes, start: int, end: int, rate: int) -> int:
    """The middle of the quietest 0.2 seconds between two frames of mono 16-bit audio."""
    samples = array("h", pcm[2 * start : 2 * end])
    if sys.byteorder == "big":
        samples.byteswap()
    span = rate // 5
    # Every eighth sample is plenty to tell speech from a pause.
    spans = range(0, max(1, len(samples) - span + 1), span)
    quiet = min(spans, key=lambda i: sum(map(abs, samples[i : i + span : 8])))
    return start + quiet + span // 2


def _split_wav(raw: bytes) -> list[tuple[int, bytes]]:
    """Cut a mono 16-bit WAV into parts Meta takes, each with its start in milliseconds."""
    with wave.open(io.BytesIO(raw), "rb") as wav:
        rate, frames = wav.getframerate(), wav.getnframes()
        if not frames:
            raise ValueError("the WAV recording is empty")
        if frames > rate * (_MAX_ASR_SECS - _ASR_CUT_WINDOW_SECS) * _MAX_ASR_PARTS:
            hours = (_MAX_ASR_SECS - _ASR_CUT_WINDOW_SECS) * _MAX_ASR_PARTS / 3600
            raise ValueError(f"the recording is longer than {hours:.1f} hours; split it first")
        # The header can outlive an interrupted recording. Check the last declared
        # frame without copying all the samples of a single-part recording.
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != 2:
            raise ValueError("the WAV recording is truncated")
        if frames <= rate * _MAX_ASR_SECS:
            return [(0, raw)]
        wav.rewind()
        pcm = wav.readframes(frames)
    parts, start = [], 0
    while start < frames:
        end = start + rate * _MAX_ASR_SECS
        if end < frames:
            end = _quietest_frame(pcm, end - rate * _ASR_CUT_WINDOW_SECS, end, rate)
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(pcm[2 * start : 2 * end])
        parts.append((start * 1000 // rate, out.getvalue()))
        start = end
    return parts


def _keywords(*values: Any) -> list[str]:
    """Names and terms to listen for, from lists or comma-separated text."""
    words: list[str] = []
    for value in values:
        items = value if isinstance(value, (list, tuple)) else re.split(r"[,\n]", str(value or ""))
        for item in items:
            word = str(item or "").strip()
            # A long item is a sentence (``stt.prompt`` allows them), not a term.
            if word and len(word) <= 60 and word not in words:
                words.append(word)
    return words


def _speaker_transcript(turns: Any) -> str:
    """Write the turns as ``A: ...`` lines, one per change of speaker."""
    lines: list[list[str]] = []
    for turn in turns if isinstance(turns, list) else ():
        text = str(turn.get("transcript") or "").strip() if isinstance(turn, dict) else ""
        if not text:
            continue
        speaker = str(turn.get("speaker") or "?")
        if lines and lines[-1][0] == speaker:
            lines[-1][1] += f" {text}"
        else:
            lines.append([speaker, text])
    return "\n".join(f"{speaker}: {text}" for speaker, text in lines)


def _clock(ms: int) -> str:
    minutes, secs = divmod(ms // 1000, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _language_names(value: Any) -> list[str]:
    """Turn ISO codes or language names into the names ``languageBias`` takes.

    Languages Muse does not support are left out, so it detects the language itself.
    """
    by_name = {name.lower(): name for name in _ASR_LANGUAGES.values()}
    by_name.update(dict.fromkeys(("chinese", "mandarin"), _ASR_LANGUAGES["zh"]))
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    names = []
    for item in items:
        text = str(item or "").strip().lower()
        name = by_name.get(text) or _ASR_LANGUAGES.get(re.split("[-_]", text)[0])
        if name and name not in names:
            names.append(name)
    return names


class MuseCodeTranscriptionProvider(_TranscriptionBase):
    """Meta Muse Voice Transcribe 1.0 backend (POST /v1/asr/transcribe)."""

    _base_url = DEFAULT_BASE_URL
    _retry_backoff_s = 2.0

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return PROVIDER_DISPLAY

    def is_available(self) -> bool:
        return bool(resolve_api_key()[0])

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(item) for item in _STT_MODELS]

    def default_model(self) -> str:
        configured = str(_load_section_config("stt").get("model") or "").strip()
        return configured or _DEFAULT_STT_MODEL

    def _prepare_audio(self, src: Path) -> tuple[bytes, str]:
        """Return ``(bytes, audioEncoding)`` in the one format Meta documents: mono PCM WAV."""
        if _is_asr_wav(src):
            return src.read_bytes(), "WAV"
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raw = src.read_bytes()
            if raw.startswith(b"OggS"):
                # Undocumented, but the only chance for a voice note without ffmpeg.
                return raw, "OGG_OPUS"
            raise RuntimeError(
                "Muse ASR takes mono 16 or 24 kHz PCM WAV; install ffmpeg to convert "
                f"{src.suffix or 'this file'}"
            )
        with tempfile.TemporaryDirectory(prefix="muse-asr-") as tmp:
            out = Path(tmp) / "audio.wav"
            command = [ffmpeg, "-nostdin", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "24000"]
            command += ["-c:a", "pcm_s16le", "-map_metadata", "-1", "-f", "wav", str(out)]
            done = subprocess.run(command, capture_output=True, timeout=300, check=False)
            if done.returncode != 0:
                raise RuntimeError("ffmpeg could not read this file as audio")
            return out.read_bytes(), "WAV"

    def _send_part(
        self, audio: bytes, req_meta: dict[str, Any], api_key: str, where: str
    ) -> dict[str, Any]:
        """Transcribe one part, trying again after a transient error."""
        wav = req_meta["audioEncoding"] == "WAV"
        for attempt in range(1, _ASR_ATTEMPTS + 1):
            try:
                return api_multipart(
                    "/asr/transcribe",
                    [
                        ("request", None, "application/json", json.dumps(req_meta)),
                        (
                            "audio",
                            "audio.wav" if wav else "audio.ogg",
                            "audio/wav" if wav else "audio/ogg",
                            audio,
                        ),
                    ],
                    api_key=api_key,
                    base_url=self._base_url,
                    timeout=120.0,
                )
            except MetaApiError as exc:
                if not exc.transient or attempt == _ASR_ATTEMPTS:
                    raise RuntimeError(f"{where}{exc.message}") from None
                time.sleep(max(exc.retry_after, self._retry_backoff_s * attempt))
        raise AssertionError("unreachable")

    def transcribe(
        self,
        file_path: str,
        *,
        model: str | None = None,
        language: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        api_key, _ = resolve_api_key()
        if not api_key:
            return {
                "success": False,
                "transcript": "",
                "provider": PROVIDER_NAME,
                "error": "Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
            }
        src = Path(str(file_path)).expanduser()
        if not src.is_file():
            return {
                "success": False,
                "transcript": "",
                "provider": PROVIDER_NAME,
                "error": f"Audio file not found: {file_path}",
            }
        model_id = str(model or "").strip() or self.default_model()
        cfg = _load_section_config("stt")
        raw_mode = str(extra.get("mode") or cfg.get("mode") or "").strip().upper()
        try:
            guard_local_read(src)
            audio_bytes, encoding = self._prepare_audio(src)
            parts = _split_wav(audio_bytes) if encoding == "WAV" else [(0, audio_bytes)]
            if any(len(part) > _MAX_ASR_BYTES for _, part in parts):
                raise ValueError("the recording is over the 32 MB Muse ASR takes")
            req_meta: dict[str, Any] = {
                "model": model_id,
                "audioEncoding": encoding,
            }
            languages = _language_names(
                language or cfg.get("language") or _load_top_config("stt").get("language")
            )
            if languages:
                req_meta["languageBias"] = languages
            keywords = _keywords(cfg.get("keywords"), extra.get("prompt"))
            if keywords:
                req_meta["keywords"] = keywords
            if raw_mode in _ALLOWED_STT_MODES:
                req_meta["mode"] = raw_mode

            texts: list[str] = []
            turns: list[Any] = []
            duration_ms = 0
            for number, (start_ms, part) in enumerate(parts, 1):
                where = f"part {number} of {len(parts)}: " if len(parts) > 1 else ""
                resp = self._send_part(part, req_meta, api_key, where)
                text = str(resp.get("transcript") or "")
                if raw_mode == "DIARIZATION":
                    text = _speaker_transcript(resp.get("turns")) or text
                    if number > 1:
                        # Each part is labelled on its own, so "A" may be someone else now.
                        text = f"[{_clock(start_ms)}, speaker letters start again]\n{text}"
                texts.append(text)
                for turn in resp.get("turns") or ():
                    if isinstance(turn, dict) and start_ms:
                        times = {k: turn[k] + start_ms for k in ("startMs", "endMs") if k in turn}
                        turn = {**turn, **times, "part": number}
                    turns.append(turn)
                duration_ms += int(resp.get("audioDurationMs") or 0)
            result: dict[str, Any] = {
                "success": True,
                "transcript": "\n".join(text for text in texts if text),
                "provider": PROVIDER_NAME,
            }
            if turns:
                result["turns"] = turns
            if duration_ms:
                result["audio_duration_ms"] = duration_ms
            return result
        except Exception as exc:
            return {
                "success": False,
                "transcript": "",
                "provider": PROVIDER_NAME,
                "error": f"Muse transcription failed: {exc}",
            }
