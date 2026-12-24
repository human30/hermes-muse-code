"""Hermes tools for Muse Code non-LLM APIs without dedicated Hermes backend ABCs.

Includes:
- ``muse_assetgen_3d``: Meta 3D AssetGen (``assetgen-nano-1.0`` / ``assetgen-pro``)
- ``muse_sam_segment``: SAM 3.1 (``sam-3.1`` via ``/v1/responses``; returns structured
  ``subscription_unsupported`` error when Meta restricts it to PAYG)
- ``muse_realtime_voice_probe``: RFC 6455 WebSocket handshake probe for
  ``muse-realtime-voice-1.0`` and ``muse-voice-transcribe-1.0``
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import socket
import ssl
import struct
import time
import urllib.parse
from pathlib import Path
from typing import Any

if __package__:
    from .auth_cache import (
        API_VERSION,
        DEFAULT_BASE_URL,
        DEFAULT_WS_ORIGIN,
        USER_AGENT,
        MetaApiError,
        api_download_bytes,
        api_json,
        generated_cache_dir,
        image_input_to_url,
        resolve_api_key,
    )
else:
    from auth_cache import (
        API_VERSION,
        DEFAULT_BASE_URL,
        DEFAULT_WS_ORIGIN,
        USER_AGENT,
        MetaApiError,
        api_download_bytes,
        api_json,
        generated_cache_dir,
        image_input_to_url,
        resolve_api_key,
    )

_POLL_INTERVAL_SECS = 3.0
_TERMINAL_3D = frozenset({"completed", "succeeded", "failed", "error", "cancelled", "canceled"})
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_WS_FRAME_BYTES = 64 * 1024
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_3D_FORMATS = frozenset({"glb", "fbx", "usdz"})

_WS_ENDPOINTS = {
    "voice": ("/voice/realtime", "muse-realtime-voice-1.0"),
    "asr": ("/asr/realtime", "muse-voice-transcribe-1.0"),
}

_BASE_URL = DEFAULT_BASE_URL
_WS_ORIGIN = DEFAULT_WS_ORIGIN

ASSETGEN_3D_SCHEMA: dict[str, Any] = {
    "name": "muse_assetgen_3d",
    "description": (
        "Generate a static textured 3D mesh (GLB/FBX/USDZ) from an image using Meta AssetGen "
        "(assetgen-nano-1.0 by default) on the Muse Code subscription."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Local image path, data:image/... URL, or https:// image URL.",
            },
            "model": {
                "type": "string",
                "description": "3D model ID (default: assetgen-nano-1.0).",
            },
            "format": {
                "type": "string",
                "enum": ["glb", "fbx", "usdz"],
                "description": "Optional output format requested from the 3D endpoint.",
            },
            "target_face_count": {
                "type": "integer",
                "description": "Optional target face count.",
            },
            "output_path": {
                "type": "string",
                "description": "Optional file path for saving a single downloaded artifact.",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Maximum polling wait in seconds (15..900, default 300).",
            },
        },
        "required": ["image_path"],
    },
}

SAM_SEGMENT_SCHEMA: dict[str, Any] = {
    "name": "muse_sam_segment",
    "description": (
        "Run SAM 3.1 (sam-3.1) open-vocabulary object detection/segmentation via Meta's "
        "/v1/responses API. Note: currently returns subscription_unsupported on subscription "
        "accounts without PAYG access."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "Concept or object description to detect or segment.",
            },
            "image_url": {
                "type": "string",
                "description": "Local image path, data:image/... URL, or https:// image URL.",
            },
            "model": {
                "type": "string",
                "description": "Model ID (default: sam-3.1).",
            },
        },
        "required": ["prompt", "image_url"],
    },
}

REALTIME_VOICE_PROBE_SCHEMA: dict[str, Any] = {
    "name": "muse_realtime_voice_probe",
    "description": (
        "Open and verify an authenticated RFC 6455 WebSocket handshake against Meta's "
        "muse-realtime-voice-1.0 (/v1/voice/realtime) or muse-voice-transcribe-1.0 "
        "(/v1/asr/realtime) endpoint."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "endpoint": {
                "type": "string",
                "enum": ["voice", "asr"],
                "description": "Target WebSocket endpoint: 'voice' (default) or 'asr'.",
            },
            "model": {
                "type": "string",
                "description": "Optional model override.",
            },
            "timeout_seconds": {
                "type": "number",
                "description": "Handshake timeout in seconds (1..30, default 10).",
            },
        },
    },
}


def check_muse_code_available() -> bool:
    return bool(resolve_api_key()[0])


def _safe_stem(value: str, fallback: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(value or "").strip()).strip("._-")
    return cleaned or fallback


def _extract_artifacts(job: dict[str, Any]) -> list[dict[str, Any]]:
    result = job.get("result")
    objects = result.get("objects") if isinstance(result, dict) else None
    if not isinstance(objects, list):
        return []
    artifacts: list[dict[str, Any]] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        for art in obj.get("artifacts") or ():
            if isinstance(art, dict) and art.get("download_url"):
                artifacts.append(art)
    return artifacts


def handle_assetgen_3d(args: dict[str, Any], **_kw: Any) -> str:
    api_key, _ = resolve_api_key()
    if not api_key:
        return json.dumps(
            {
                "success": False,
                "error_type": "auth_required",
                "error": "Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
            }
        )
    image_path = str(args.get("image_path") or "").strip()
    if not image_path:
        return json.dumps(
            {"success": False, "error_type": "invalid_request", "error": "image_path is required"}
        )
    model = str(args.get("model") or "assetgen-nano-1.0").strip() or "assetgen-nano-1.0"
    fmt = args.get("format")
    face_count = args.get("target_face_count")
    output_path_raw = args.get("output_path")
    try:
        timeout_s = max(15, min(900, int(args.get("timeout_seconds", 300))))
    except (TypeError, ValueError):
        timeout_s = 300

    try:
        image_url = image_input_to_url(image_path)
        payload: dict[str, Any] = {
            "model": model,
            "input": {"image": {"image_url": image_url}},
        }
        if fmt is not None:
            fmt_str = str(fmt).strip().lower()
            if fmt_str not in _ALLOWED_3D_FORMATS:
                return json.dumps(
                    {
                        "success": False,
                        "error_type": "invalid_request",
                        "error": f"Unsupported 3D format: {fmt_str!r}",
                    }
                )
            payload["format"] = fmt_str
        if face_count is not None:
            payload["target_face_count"] = int(face_count)

        job = api_json(
            "POST",
            "/3d/generation",
            payload,
            api_key=api_key,
            base_url=_BASE_URL,
            timeout=60.0,
        )
        job_id = str(job.get("id") or "").strip()
        if not job_id:
            return json.dumps(
                {
                    "success": False,
                    "error_type": "api_error",
                    "error": "Meta 3D response missing job id",
                }
            )
        status = str(job.get("status") or "").lower()
        deadline = time.monotonic() + timeout_s
        while status not in _TERMINAL_3D:
            if time.monotonic() >= deadline:
                return json.dumps(
                    {
                        "success": False,
                        "job_id": job_id,
                        "model": model,
                        "status": status,
                        "error_type": "timeout",
                        "error": f"3D job {job_id} timed out after {timeout_s}s",
                    }
                )
            time.sleep(_POLL_INTERVAL_SECS)
            job = api_json(
                "GET",
                f"/3d/{job_id}",
                api_key=api_key,
                base_url=_BASE_URL,
                timeout=30.0,
            )
            status = str(job.get("status") or "").lower()

        if status not in ("completed", "succeeded"):
            return json.dumps(
                {
                    "success": False,
                    "job_id": job_id,
                    "model": model,
                    "status": status,
                    "error_type": "job_failed",
                    "error": str(job.get("error") or f"3D job ended with status={status!r}"),
                }
            )

        artifacts = _extract_artifacts(job)
        if not artifacts:
            return json.dumps(
                {
                    "success": False,
                    "job_id": job_id,
                    "model": model,
                    "status": status,
                    "error_type": "empty_response",
                    "error": "3D job completed with no downloadable artifacts",
                }
            )

        cache_dir = generated_cache_dir("3d")
        explicit_out = Path(str(output_path_raw)).expanduser() if output_path_raw else None
        saved: list[dict[str, Any]] = []
        for idx, art in enumerate(artifacts):
            dl_url = str(art["download_url"])
            raw, _ = api_download_bytes(dl_url, api_key=api_key, base_url=_BASE_URL, timeout=180.0)
            digest = hashlib.sha256(raw).hexdigest()
            expected_sha = str(art.get("sha256") or "").strip().lower()
            if expected_sha and digest != expected_sha:
                return json.dumps(
                    {
                        "success": False,
                        "job_id": job_id,
                        "model": model,
                        "error_type": "checksum_mismatch",
                        "error": f"SHA-256 mismatch for artifact {art.get('id') or idx}",
                    }
                )
            ext = _safe_stem(str(art.get("format") or "glb").lower(), "glb")
            if explicit_out is not None and len(artifacts) == 1:
                dest = explicit_out
                dest.parent.mkdir(parents=True, exist_ok=True)
            elif explicit_out is not None:
                dest = explicit_out.with_name(f"{explicit_out.stem}_{idx}.{ext}")
                dest.parent.mkdir(parents=True, exist_ok=True)
            else:
                art_name = _safe_stem(str(art.get("id") or f"art_{idx}"), f"art_{idx}")
                dest = cache_dir / f"{_safe_stem(job_id, '3d')}_{art_name}.{ext}"
            dest.write_bytes(raw)
            saved.append(
                {
                    "path": str(dest),
                    "kind": art.get("kind"),
                    "format": ext,
                    "byte_size": len(raw),
                    "sha256": digest,
                }
            )

        return json.dumps(
            {
                "success": True,
                "job_id": job_id,
                "model": job.get("model") or model,
                "status": status,
                "files": saved,
            }
        )
    except MetaApiError as exc:
        err_type = (
            "subscription_unsupported"
            if exc.code == "model_not_available_for_subscription"
            else "api_error"
        )
        return json.dumps(
            {"success": False, "model": model, "error_type": err_type, "error": exc.message}
        )
    except Exception as exc:
        return json.dumps(
            {"success": False, "model": model, "error_type": "tool_error", "error": str(exc)}
        )


def _extract_response_text(resp: dict[str, Any]) -> str:
    direct = resp.get("output_text")
    if isinstance(direct, str) and direct:
        return direct
    parts: list[str] = []
    for item in resp.get("output") or ():
        if not isinstance(item, dict):
            continue
        for block in item.get("content") or ():
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "\n".join(parts)


def handle_sam_segment(args: dict[str, Any], **_kw: Any) -> str:
    api_key, _ = resolve_api_key()
    if not api_key:
        return json.dumps(
            {
                "success": False,
                "error_type": "auth_required",
                "error": "Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
            }
        )
    prompt = str(args.get("prompt") or "").strip()
    raw_image = str(args.get("image_url") or "").strip()
    model = str(args.get("model") or "sam-3.1").strip() or "sam-3.1"
    if not prompt or not raw_image:
        return json.dumps(
            {
                "success": False,
                "error_type": "invalid_request",
                "error": "prompt and image_url are required",
            }
        )

    try:
        resolved_image = image_input_to_url(raw_image)
        resp = api_json(
            "POST",
            "/responses",
            {
                "model": model,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": resolved_image},
                        ],
                    }
                ],
            },
            api_key=api_key,
            base_url=_BASE_URL,
            timeout=90.0,
            extra_headers={"X-Tbh-Contributor-Mode": "0"},
        )
        return json.dumps(
            {
                "success": True,
                "model": resp.get("model") or model,
                "output_text": _extract_response_text(resp),
                "output": resp.get("output") or [],
            }
        )
    except MetaApiError as exc:
        err_type = (
            "subscription_unsupported"
            if exc.code == "model_not_available_for_subscription"
            else "api_error"
        )
        return json.dumps(
            {
                "success": False,
                "model": model,
                "error_type": err_type,
                "code": exc.code,
                "status": exc.status,
                "error": exc.message,
            }
        )
    except Exception as exc:
        return json.dumps(
            {"success": False, "model": model, "error_type": "tool_error", "error": str(exc)}
        )


def _read_initial_text_frame(sock: socket.socket, leftover: bytes) -> str | None:
    """Read at most one small unmasked server text frame if sent immediately."""
    prev_timeout = sock.gettimeout()
    sock.settimeout(1.0)
    data = bytearray(leftover)

    def pull(n: int) -> bytes:
        while len(data) < n:
            chunk = sock.recv(max(4096, n - len(data)))
            if not chunk:
                raise EOFError("closed")
            data.extend(chunk)
        out = bytes(data[:n])
        del data[:n]
        return out

    try:
        b1, b2 = pull(2)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", pull(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", pull(8))[0]
        if length > _MAX_WS_FRAME_BYTES:
            return None
        mask_key = pull(4) if masked else b""
        payload = pull(length)
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        if opcode == 0x1:
            return payload.decode("utf-8", "replace")[:2048]
        return None
    except (OSError, EOFError, struct.error):
        return None
    finally:
        sock.settimeout(prev_timeout)


def handle_realtime_voice_probe(args: dict[str, Any], **_kw: Any) -> str:
    api_key, _ = resolve_api_key()
    if not api_key:
        return json.dumps(
            {
                "success": False,
                "error_type": "auth_required",
                "error": "Muse Code subscription key not configured. Run `hermes auth add muse-code`.",
            }
        )
    endpoint_key = str(args.get("endpoint") or "voice").strip().lower()
    if endpoint_key not in _WS_ENDPOINTS:
        return json.dumps(
            {
                "success": False,
                "error_type": "invalid_request",
                "error": "endpoint must be 'voice' or 'asr'",
            }
        )
    subpath, default_model = _WS_ENDPOINTS[endpoint_key]
    model = str(args.get("model") or default_model).strip() or default_model
    try:
        timeout_s = max(1.0, min(30.0, float(args.get("timeout_seconds", 10.0))))
    except (TypeError, ValueError):
        timeout_s = 10.0

    origin = _WS_ORIGIN.rstrip("/")
    ws_url = f"{origin}{subpath}?model={urllib.parse.quote(model, safe='')}"
    parts = urllib.parse.urlsplit(ws_url)
    host = parts.hostname or ""
    if not host or (
        parts.scheme != "wss" and host not in ("127.0.0.1", "localhost", "::1")
    ):
        return json.dumps(
            {
                "success": False,
                "error_type": "invalid_request",
                "error": "Refusing non-wss WebSocket endpoint",
            }
        )
    port = parts.port or (443 if parts.scheme == "wss" else 80)
    host_header = f"{host}:{port}" if parts.port else host
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = base64.b64encode(
        hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
    ).decode("ascii")

    request_bytes = (
        f"GET {target} HTTP/1.1\r\n"
        f"Host: {host_header}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n"
        f"Authorization: Bearer {api_key}\r\n"
        f"User-Agent: {USER_AGENT}\r\n"
        f"x-api-version: {API_VERSION}\r\n\r\n"
    ).encode("utf-8")

    raw_sock = None
    sock = None
    try:
        raw_sock = socket.create_connection((host, port), timeout=timeout_s)
        if parts.scheme == "wss":
            ctx = ssl.create_default_context()
            sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock
        sock.settimeout(timeout_s)
        sock.sendall(request_bytes)

        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk or len(buf) > 16384:
                break
            buf.extend(chunk)
        head_raw, _, leftover = bytes(buf).partition(b"\r\n\r\n")
        head_lines = head_raw.decode("utf-8", "replace").split("\r\n")
        status_line = head_lines[0] if head_lines else ""
        headers: dict[str, str] = {}
        for line in head_lines[1:]:
            if ":" in line:
                k, _, v = line.partition(":")
                headers[k.strip().lower()] = v.strip()

        parts_status = status_line.split()
        is_101 = len(parts_status) >= 2 and parts_status[1] == "101"
        accept_ok = headers.get("sec-websocket-accept") == expected_accept
        if not is_101 or not accept_ok:
            return json.dumps(
                {
                    "success": False,
                    "endpoint": endpoint_key,
                    "model": model,
                    "ws_url": ws_url,
                    "status_line": status_line,
                    "error_type": "handshake_failed",
                    "error": (
                        "WebSocket upgrade rejected"
                        if not is_101
                        else "Invalid Sec-WebSocket-Accept header"
                    ),
                }
            )

        initial_event = _read_initial_text_frame(sock, leftover)
        try:
            sock.sendall(b"\x88\x80\x00\x00\x00\x00")
        except OSError:
            pass
        return json.dumps(
            {
                "success": True,
                "endpoint": endpoint_key,
                "model": model,
                "ws_url": ws_url,
                "status_line": status_line,
                "initial_event": initial_event,
            }
        )
    except Exception as exc:
        return json.dumps(
            {
                "success": False,
                "endpoint": endpoint_key,
                "model": model,
                "ws_url": ws_url,
                "error_type": "transport_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        elif raw_sock is not None:
            try:
                raw_sock.close()
            except OSError:
                pass
