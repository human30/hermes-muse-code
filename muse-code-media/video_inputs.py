"""Prepare source clips, reference audio and aspect ratios for Muse Video requests.

Stdlib only. Local clips need ``ffmpeg`` and ``ffprobe``, because Meta does not convert
input video: it refuses a clip that is not MP4 or MOV, at one of its output sizes, at
24 frames per second and without rotation metadata.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import shutil
import struct
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any, NamedTuple

if __package__:
    from .auth_cache import MetaApiError, api_json, api_multipart, guard_local_read
else:
    from auth_cache import MetaApiError, api_json, api_multipart, guard_local_read

logger = logging.getLogger(__name__)

# The output size of each ``ratio``. An input clip must have exactly the same size.
RATIO_SIZES = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (720, 720),
    "4:3": (960, 720),
    "3:4": (720, 960),
    "21:9": (1680, 720),
}
MAX_CLIPS = 5
MAX_AUDIOS = 5
MIN_CLIP_SECS = 4.0
MAX_CLIP_SECS = 30.0
_CLIP_FPS = "24/1"
_MAX_CLIP_BYTES = 200 * 1024 * 1024
_MAX_AUDIO_BYTES = 128 * 1024 * 1024
_FFMPEG_TIMEOUT_SECS = 300
# An upload is deleted when its job ends. This covers a job that outlives Hermes.
_UPLOAD_LIFETIME_SECS = 24 * 60 * 60


class Clip(NamedTuple):
    """What ``ffprobe`` says about a local clip; the size is the one a player shows."""

    path: Path
    width: int
    height: int
    secs: float
    ready: bool  # Meta takes the file as it is, given a matching ratio


def nearest_ratio(width: int, height: int) -> str:
    """The Muse Video aspect ratio closest to a picture of this size."""
    shape = math.log(width / height)
    return min(RATIO_SIZES, key=lambda r: abs(math.log(RATIO_SIZES[r][0] / RATIO_SIZES[r][1]) - shape))


def image_size(raw: bytes) -> tuple[int, int] | None:
    """Width and height from the header of a PNG, GIF, JPEG or WebP image."""
    try:
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            size = struct.unpack(">II", raw[16:24])
        elif raw.startswith((b"GIF87a", b"GIF89a")):
            size = struct.unpack("<HH", raw[6:10])
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            size = _webp_size(raw)
        elif raw.startswith(b"\xff\xd8"):
            size = _jpeg_size(raw)
        else:
            return None
    except (struct.error, IndexError):
        return None
    return size if size and min(size) > 0 else None


def _webp_size(raw: bytes) -> tuple[int, int] | None:
    kind = raw[12:16]
    if kind == b"VP8X":
        return (
            int.from_bytes(raw[24:27], "little") + 1,
            int.from_bytes(raw[27:30], "little") + 1,
        )
    if kind == b"VP8L":
        bits = int.from_bytes(raw[21:25], "little")
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
    if kind == b"VP8 ":
        width, height = struct.unpack("<HH", raw[26:30])
        return width & 0x3FFF, height & 0x3FFF
    return None


def _jpeg_size(raw: bytes) -> tuple[int, int] | None:
    pos, turned = 2, False
    while raw[pos] == 0xFF:
        marker = raw[pos + 1]
        length = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        if marker == 0xE1 and raw[pos + 4 : pos + 10] == b"Exif\x00\x00":
            turned = _exif_turned(raw[pos + 10 : pos + 2 + length])
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", raw[pos + 5 : pos + 9])
            return (height, width) if turned else (width, height)
        pos += 2 + length
    return None


def _exif_turned(tiff: bytes) -> bool:
    """True when the camera stored the photo on its side, as phones do for portrait photos."""
    try:
        order = {b"II": "<", b"MM": ">"}[tiff[:2]]
        start = struct.unpack(order + "I", tiff[4:8])[0]
        count = struct.unpack(order + "H", tiff[start : start + 2])[0]
        for entry in range(start + 2, start + 2 + 12 * count, 12):
            tag, _, _, value = struct.unpack(order + "HHIH", tiff[entry : entry + 10])
            if tag == 0x0112:
                return value in (5, 6, 7, 8)
    except (KeyError, struct.error):
        pass
    return False


def image_ratio(image_url: str) -> str | None:
    """The aspect ratio of a ``data:`` image, or ``None`` when its size cannot be read."""
    header, _, payload = image_url.partition(",")
    if not header.startswith("data:image/") or ";base64" not in header:
        return None
    try:
        # A photo's EXIF block can put the size far into the file, but not past 1 MiB.
        size = image_size(base64.b64decode(payload[: 4 * 350_000]))
    except ValueError:
        return None
    return nearest_ratio(*size) if size else None


def _is_video_file(path: Path) -> bool:
    with path.open("rb") as fh:
        head = fh.read(12)
    return (
        head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
        or head.startswith(b"\x1a\x45\xdf\xa3")  # WebM and Matroska
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
    )


def _run(command: list[str], failure: str) -> bytes:
    try:
        done = subprocess.run(
            command, capture_output=True, timeout=_FFMPEG_TIMEOUT_SECS, check=False
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{failure}: it took longer than {_FFMPEG_TIMEOUT_SECS}s") from None
    if done.returncode != 0:
        raise RuntimeError(failure)
    return done.stdout


def probe_clip(value: str) -> Clip:
    """Check a local clip and measure it."""
    path = Path(value).expanduser()
    guard_local_read(path)
    if not path.is_file():
        raise ValueError(f"video file not found: {value}")
    if not _is_video_file(path):
        raise ValueError(f"not a video file, so it was not sent: {value}")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not shutil.which("ffmpeg"):
        raise RuntimeError(
            "Muse Video takes clips at an exact size and frame rate; install ffmpeg to prepare "
            "local ones, or pass the job id of an earlier Muse video as source_request_id"
        )
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries"]
    command += ["stream=width,height,r_frame_rate:stream_side_data=rotation:stream_tags=rotate:format=duration,format_name"]
    info = json.loads(_run([*command, "-of", "json", str(path)], "could not read the video file"))
    if not info.get("streams"):
        raise ValueError(f"the file has no video in it: {value}")
    stream, container = info["streams"][0], info.get("format") or {}
    width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    secs = float(container.get("duration") or 0)
    if min(width, height) <= 0 or secs < MIN_CLIP_SECS:
        raise ValueError(f"Muse Video takes clips of at least {MIN_CLIP_SECS:g} seconds: {value}")
    turns = [s["rotation"] for s in stream.get("side_data_list") or () if "rotation" in s]
    turn = int(float((turns or [(stream.get("tags") or {}).get("rotate") or 0])[0]))
    if turn % 180:
        width, height = height, width
    return Clip(
        path=path,
        width=width,
        height=height,
        secs=secs,
        ready=not turn
        and stream.get("r_frame_rate") == _CLIP_FPS
        and "mp4" in str(container.get("format_name"))
        and path.stat().st_size <= _MAX_CLIP_BYTES,
    )


def fit_clip(clip: Clip, ratio: str, out: Path) -> Path:
    """Return the clip as Meta takes it, converted to ``out`` when needed.

    The picture is cropped rather than given black bars, which the new video would keep.
    Of a clip over 30 seconds the end is kept, since a continuation starts there.
    """
    width, height = RATIO_SIZES[ratio]
    if clip.ready and (clip.width, clip.height) == (width, height) and clip.secs <= MAX_CLIP_SECS:
        return clip.path
    fit = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    command = [str(shutil.which("ffmpeg")), "-nostdin", "-y"]
    if clip.secs > MAX_CLIP_SECS:
        command += ["-sseof", f"-{MAX_CLIP_SECS:g}"]
    command += ["-i", str(clip.path), "-map", "0:v:0", "-map", "0:a:0?", "-t", f"{MAX_CLIP_SECS:g}"]
    command += ["-vf", f"{fit},setsar=1,fps=24", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]
    command += ["-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart", str(out)]
    _run(command, "ffmpeg could not convert the clip")
    return out


def audio_input_to_url(value: str, out: Path) -> tuple[str, int]:
    """Turn reference audio into an ``audio_url`` and the number of bytes it adds."""
    text = value.strip()
    lower = text.lower()
    if lower.startswith("https://"):
        return text, 0
    if lower.startswith("data:audio/"):
        return text, len(text) * 3 // 4
    if lower.startswith(("http://", "data:")):
        raise ValueError("reference audio must be an https:// URL, an audio data: URL or a local file")
    path = Path(text).expanduser()
    guard_local_read(path)
    if not path.is_file():
        raise ValueError(f"audio file not found: {text}")
    with path.open("rb") as fh:
        head = fh.read(12)
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        mime = "audio/wav"
    elif head.startswith((b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        mime = "audio/mpeg"
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Muse Video takes WAV or MP3 audio; install ffmpeg to convert other files")
        command = [ffmpeg, "-nostdin", "-y", "-i", str(path), "-vn", "-c:a", "pcm_s16le"]
        _run([*command, "-map_metadata", "-1", "-f", "wav", str(out)], "ffmpeg could not read the audio file")
        path, mime = out, "audio/wav"
    if path.stat().st_size > _MAX_AUDIO_BYTES:
        raise ValueError("reference audio may be 128 MiB in all")
    raw = path.read_bytes()
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}", len(raw)


def audio_references(values: list[str], folder: Path) -> list[dict[str, str]]:
    """The ``reference_audios`` list for these files and URLs."""
    if len(values) > MAX_AUDIOS:
        raise ValueError(f"Muse Video takes at most {MAX_AUDIOS} audio clips, got {len(values)}")
    items = [audio_input_to_url(v, folder / f"audio-{i}.wav") for i, v in enumerate(values)]
    if sum(size for _, size in items) > _MAX_AUDIO_BYTES:
        raise ValueError("reference audio may be 128 MiB in all")
    return [{"audio_url": url} for url, _ in items]


class ClipUploads:
    """Clips sent to Meta's Files API for one job, and deleted when it ends."""

    def __init__(self, api_key: str, base_url: str) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._ids: list[str] = []

    def add(self, path: Path) -> dict[str, str]:
        """Upload a clip and return the object that names it in a video request."""
        reply: dict[str, Any] = api_multipart(
            "/files",
            [
                ("purpose", None, None, "user_data"),
                ("expires_after[anchor]", None, None, "created_at"),
                ("expires_after[seconds]", None, None, str(_UPLOAD_LIFETIME_SECS)),
                ("file", "clip.mp4", "video/mp4", path.read_bytes()),
            ],
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=300.0,
        )
        file_id = str(reply.get("id") or "").strip()
        if not file_id:
            raise MetaApiError("Meta file upload response missing the file id")
        self._ids.append(file_id)
        return {"file_id": file_id}

    def delete(self) -> None:
        """Remove the uploads; one that cannot be removed expires within a day."""
        while self._ids:
            path = f"/files/{urllib.parse.quote(self._ids.pop(), safe='')}"
            try:
                api_json("DELETE", path, api_key=self._api_key, base_url=self._base_url, timeout=15.0)
            except MetaApiError as exc:
                logger.debug("Could not delete an uploaded clip: %s", exc.message)
