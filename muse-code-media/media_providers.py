"""Hermes image generation, video generation, and transcription backends for Muse Code.

Stdlib only. Reads the active profile's Muse Code subscription credential via
``auth_cache.resolve_api_key()`` so no separate login or API key is required.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import wave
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
        "strengths": "720p video with sound (4-30s) from text and up to 20 reference images",
    },
)
# The values POST /v1/videos documents. It names the aspect ratio field ``ratio``.
_VIDEO_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")
_VIDEO_RESOLUTIONS = ("720p",)
_MAX_VIDEO_REFERENCE_IMAGES = 20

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
                image_ref = str(_save_b64_image(b64, prefix="muse-code", extension="webp"))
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
            "accepts_local_image_paths": True,
            "description_notes": [
                "The video always has sound. Describe the sound you want, or ask for "
                "'no speech' or 'no music'.",
                "Call images @Image1, @Image2 and so on in the prompt: image_url first, then "
                "reference_image_urls in order.",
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
        aspect_ratio: str = _VID_DEFAULT_ASPECT,
        resolution: str = _VID_DEFAULT_RESOLUTION,
        negative_prompt: str | None = None,
        audio: bool | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del negative_prompt, audio, seed, kwargs
        clean_prompt = (prompt or "").strip()
        model_id = str(model or "").strip() or self.default_model()
        if not clean_prompt:
            return _vid_error_response(
                error="prompt is required",
                error_type="invalid_request",
                provider=PROVIDER_NAME,
                model=model_id,
                aspect_ratio=aspect_ratio,
            )
        api_key, _ = resolve_api_key()
        if not api_key:
            return _vid_error_response(
                error="Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
                error_type="missing_credentials",
                provider=PROVIDER_NAME,
                model=model_id,
                prompt=clean_prompt,
                aspect_ratio=aspect_ratio,
            )

        ratio = aspect_ratio if aspect_ratio in _VIDEO_RATIOS else "16:9"

        def fail(error: str, error_type: str, job_id: str = "") -> dict[str, Any]:
            result = _vid_error_response(
                error=error,
                error_type=error_type,
                provider=PROVIDER_NAME,
                model=model_id,
                prompt=clean_prompt,
                aspect_ratio=ratio,
            )
            if job_id:
                result["job_id"] = job_id
            return result

        video_id = ""
        try:
            dur = 4 if duration is None else max(4, min(30, int(duration)))
            first_frame = image_url.strip() if isinstance(image_url, str) else ""
            images = [first_frame] if first_frame else []
            images += [r for r in _normalize_refs(reference_image_urls) or () if r not in images]
            if len(images) > _MAX_VIDEO_REFERENCE_IMAGES:
                return fail(
                    f"Muse Video takes at most {_MAX_VIDEO_REFERENCE_IMAGES} images, "
                    f"got {len(images)}",
                    "invalid_request",
                )
            payload: dict[str, Any] = {
                "model": model_id,
                "prompt": clean_prompt,
                "duration": dur,
                "ratio": ratio,
                "resolution": _VIDEO_RESOLUTIONS[0],
            }
            if images:
                payload["reference_images"] = [{"image_url": image_input_to_url(i)} for i in images]
            if first_frame and "@Image1" not in clean_prompt:
                # The API has no first-frame field; the prompt says what each image is for.
                payload["prompt"] = f"Open on @Image1. {clean_prompt}"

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
            if not job_succeeded(job):
                return fail(job_failure_text(job), "job_failed", video_id)
            return _vid_success_response(
                video=self._save(video_id, api_key),
                model=model_id,
                prompt=clean_prompt,
                modality="image" if images else "text",
                aspect_ratio=ratio,
                duration=dur,
                provider=PROVIDER_NAME,
                extra={"job_id": video_id, "resolution": _VIDEO_RESOLUTIONS[0]},
            )
        except MediaJobError as exc:
            return fail(
                f"Muse video job {video_id} {exc.message}. It has used quota and Meta keeps a "
                "finished video for 30 days, so do not submit it again; call muse_video_fetch "
                f"with job_id={video_id!r} to get it",
                exc.error_type or "download_failed",
                video_id,
            )
        except Exception as exc:
            err_type = "api_error" if isinstance(exc, MetaApiError) else "provider_error"
            return fail(f"Muse video generation failed: {exc}", err_type, video_id)

    def fetch_job(self, job_id: str) -> str:
        """Wait for a job that was already submitted and return the path of its video."""
        video_id = str(job_id or "").strip()
        if not video_id:
            raise ValueError("job id is required")
        api_key, _ = resolve_api_key()
        if not api_key:
            raise ValueError(
                "Muse Code subscription key not configured. Run `hermes auth add muse-code`."
            )
        job = self._wait(video_id, {}, api_key)
        if not job_succeeded(job):
            raise MetaApiError(job_failure_text(job))
        return self._save(video_id, api_key)

    def _wait(self, video_id: str, job: dict[str, Any], api_key: str) -> dict[str, Any]:
        return poll_job(
            f"/videos/{urllib.parse.quote(video_id, safe='')}",
            job,
            api_key=api_key,
            base_url=self._base_url,
            interval_s=self._poll_interval_s,
            deadline_s=self._poll_deadline_s,
        )

    def _save(self, video_id: str, api_key: str) -> str:
        raw = download_with_retry(
            f"/videos/{urllib.parse.quote(video_id, safe='')}/content",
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


def _wav_secs(raw: bytes) -> float:
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            return wav.getnframes() / wav.getframerate()
    except (wave.Error, EOFError, ZeroDivisionError):
        return 0.0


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
            if len(audio_bytes) > _MAX_ASR_BYTES or _wav_secs(audio_bytes) > _MAX_ASR_SECS:
                raise ValueError("the recording is longer than the 10 minutes Muse ASR takes")
            req_meta: dict[str, Any] = {
                "model": model_id,
                "audioEncoding": encoding,
            }
            languages = _language_names(
                language or cfg.get("language") or _load_top_config("stt").get("language")
            )
            if languages:
                req_meta["languageBias"] = languages
            if raw_mode in _ALLOWED_STT_MODES:
                req_meta["mode"] = raw_mode
            resp = api_multipart(
                "/asr/transcribe",
                [
                    ("request", None, "application/json", json.dumps(req_meta)),
                    (
                        "audio",
                        "audio.wav" if encoding == "WAV" else "audio.ogg",
                        "audio/wav" if encoding == "WAV" else "audio/ogg",
                        audio_bytes,
                    ),
                ],
                api_key=api_key,
                base_url=self._base_url,
                timeout=120.0,
            )
            result: dict[str, Any] = {
                "success": True,
                "transcript": str(resp.get("transcript") or ""),
                "provider": PROVIDER_NAME,
            }
            if "turns" in resp:
                result["turns"] = resp["turns"]
            if "audioDurationMs" in resp:
                result["audio_duration_ms"] = resp["audioDurationMs"]
            return result
        except Exception as exc:
            return {
                "success": False,
                "transcript": "",
                "provider": PROVIDER_NAME,
                "error": f"Muse transcription failed: {exc}",
            }
