"""Hermes image generation, video generation, and transcription backends for Muse Code.

Stdlib only. Reads the active profile's Muse Code subscription credential via
``auth_cache.resolve_api_key()`` so no separate login or API key is required.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

if __package__:
    from .auth_cache import (
        DEFAULT_BASE_URL,
        MetaApiError,
        api_download_bytes,
        api_json,
        api_multipart,
        generated_cache_dir,
        image_input_to_url,
        resolve_api_key,
    )
else:
    from auth_cache import (
        DEFAULT_BASE_URL,
        MetaApiError,
        api_download_bytes,
        api_json,
        api_multipart,
        generated_cache_dir,
        image_input_to_url,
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
        "speed": "~15-60s",
        "strengths": "Video generation with native audio (4-30s)",
    },
)
_VIDEO_TERMINAL = frozenset({"completed", "succeeded", "failed", "error", "cancelled", "canceled"})

_DEFAULT_STT_MODEL = "muse-voice-transcribe-1.0"
_STT_MODELS = (
    {
        "id": "muse-voice-transcribe-1.0",
        "display": "Muse Voice Transcribe 1.0",
    },
)
_DIRECT_ASR_ENCODINGS = {
    ".wav": ("WAV", "audio/wav"),
    ".ogg": ("OGG_OPUS", "audio/ogg"),
    ".opus": ("OGG_OPUS", "audio/ogg"),
}
_ALLOWED_STT_MODES = frozenset({"PUSH_TO_TALK", "ENDPOINTING", "DIARIZATION"})


def _load_section_config(section: str) -> dict[str, Any]:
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
    if not isinstance(top, dict):
        return {}
    sub = top.get(PROVIDER_NAME)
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
    _poll_interval_s = 4.0
    _poll_deadline_s = 600.0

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
            "aspect_ratios": ["16:9", "9:16", "1:1"],
            "resolutions": ["720p", "1080p"],
            "min_duration": 4,
            "max_duration": 30,
            "supports_audio": True,
            "supports_negative_prompt": False,
            "supports_seed": False,
            "supports_upscale": False,
            "max_reference_images": 10,
            "accepts_local_image_paths": True,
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

        dur = 4 if duration is None else max(4, min(30, int(duration)))
        payload: dict[str, Any] = {
            "model": model_id,
            "prompt": clean_prompt,
            "duration": dur,
        }
        if aspect_ratio:
            payload["aspect_ratio"] = aspect_ratio
        if resolution:
            payload["resolution"] = resolution

        modality = "text"
        try:
            if isinstance(image_url, str) and image_url.strip():
                payload["image_url"] = image_input_to_url(image_url.strip())
                modality = "image"
            if reference_image_urls:
                refs = _normalize_refs(reference_image_urls) or []
                if refs:
                    payload["reference_image_urls"] = [image_input_to_url(r) for r in refs[:10]]
                    modality = "image"

            job = api_json(
                "POST",
                "/videos",
                payload,
                api_key=api_key,
                base_url=self._base_url,
                timeout=60.0,
            )
            video_id = str(job.get("id") or "").strip()
            if not video_id:
                return _vid_error_response(
                    error="Meta video response missing job id",
                    error_type="api_error",
                    provider=PROVIDER_NAME,
                    model=model_id,
                    prompt=clean_prompt,
                    aspect_ratio=aspect_ratio,
                )

            status = str(job.get("status") or "").lower()
            deadline = time.monotonic() + self._poll_deadline_s
            while status not in _VIDEO_TERMINAL:
                if time.monotonic() >= deadline:
                    return _vid_error_response(
                        error=f"video job {video_id} timed out after {int(self._poll_deadline_s)}s",
                        error_type="timeout",
                        provider=PROVIDER_NAME,
                        model=model_id,
                        prompt=clean_prompt,
                        aspect_ratio=aspect_ratio,
                    )
                time.sleep(self._poll_interval_s)
                job = api_json(
                    "GET",
                    f"/videos/{video_id}",
                    api_key=api_key,
                    base_url=self._base_url,
                    timeout=30.0,
                )
                status = str(job.get("status") or "").lower()

            if status not in ("completed", "succeeded"):
                err_obj = job.get("error")
                detail = str(err_obj) if err_obj else f"video job ended with status={status!r}"
                return _vid_error_response(
                    error=detail,
                    error_type="job_failed",
                    provider=PROVIDER_NAME,
                    model=model_id,
                    prompt=clean_prompt,
                    aspect_ratio=aspect_ratio,
                )

            raw, _ = api_download_bytes(
                f"/videos/{video_id}/content",
                api_key=api_key,
                base_url=self._base_url,
                timeout=180.0,
            )
            if not raw:
                return _vid_error_response(
                    error=f"video job {video_id} returned empty content",
                    error_type="empty_response",
                    provider=PROVIDER_NAME,
                    model=model_id,
                    prompt=clean_prompt,
                    aspect_ratio=aspect_ratio,
                )
            video_path = str(_save_bytes_video(raw, prefix="muse-code", extension="mp4"))
            return _vid_success_response(
                video=video_path,
                model=model_id,
                prompt=clean_prompt,
                modality=modality,
                aspect_ratio=aspect_ratio,
                duration=dur,
                provider=PROVIDER_NAME,
                extra={"job_id": video_id},
            )
        except Exception as exc:
            err_type = "api_error" if isinstance(exc, MetaApiError) else "provider_error"
            return _vid_error_response(
                error=f"Muse video generation failed: {exc}",
                error_type=err_type,
                provider=PROVIDER_NAME,
                model=model_id,
                prompt=clean_prompt,
                aspect_ratio=aspect_ratio,
            )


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

    def _prepare_audio(self, src: Path) -> tuple[bytes, str, str, str, Path | None]:
        """Return ``(bytes, filename, content_type, audio_encoding, temp_path)``."""
        direct = _DIRECT_ASR_ENCODINGS.get(src.suffix.lower())
        if direct is not None:
            encoding, content_type = direct
            return src.read_bytes(), src.name, content_type, encoding, None
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(
                f"Unsupported audio format {src.suffix!r} for Muse ASR without ffmpeg installed"
            )
        fd, tmp_name = tempfile.mkstemp(prefix="muse-asr-", suffix=".wav")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            done = subprocess.run(
                [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-f", "wav", tmp_name],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if done.returncode != 0:
                raise RuntimeError("ffmpeg conversion to WAV failed")
            return tmp_path.read_bytes(), tmp_path.name, "audio/wav", "WAV", tmp_path
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def transcribe(
        self,
        file_path: str,
        *,
        model: str | None = None,
        language: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        del language
        api_key, _ = resolve_api_key()
        if not api_key:
            return {
                "success": False,
                "transcript": "",
                "provider": PROVIDER_NAME,
                "error": "Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
            }
        src = Path(str(file_path))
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
        temp_path: Path | None = None
        try:
            audio_bytes, filename, content_type, encoding, temp_path = self._prepare_audio(src)
            req_meta: dict[str, Any] = {
                "model": model_id,
                "audioEncoding": encoding,
            }
            if raw_mode in _ALLOWED_STT_MODES:
                req_meta["mode"] = raw_mode
            resp = api_multipart(
                "/asr/transcribe",
                [
                    ("request", None, "application/json", json.dumps(req_meta)),
                    ("audio", filename, content_type, audio_bytes),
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
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
