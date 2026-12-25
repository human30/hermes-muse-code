"""Offline unit tests for the companion muse-code-media sub-plugin."""

import base64
import hashlib
import importlib.util
import json
import os
import socket
import sys
import threading
import types
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parent.parent
MEDIA_DIR = REPO / "muse-code-media"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _load_media_pkg(monkeypatch, pkg_name="_hermes_test_muse_code_media"):
    for name in list(sys.modules):
        if name == pkg_name or name.startswith(pkg_name + "."):
            sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        MEDIA_DIR / "__init__.py",
        submodule_search_locations=[str(MEDIA_DIR)],
    )
    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(MEDIA_DIR)]
    sys.modules[pkg_name] = pkg
    spec.loader.exec_module(pkg)
    auth = sys.modules[f"{pkg_name}.auth_cache"]
    providers = sys.modules[f"{pkg_name}.media_providers"]
    tools = sys.modules[f"{pkg_name}.media_tools"]
    return pkg, auth, providers, tools


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("MUSE_CODE_SUB_TOKEN", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MUSE_CODE_SUB_CREDENTIALS", str(tmp_path / "muse-code-sub.json"))


def _write_cache(tmp_path: Path, key: str = "synthetic-media-key"):
    cache = tmp_path / "muse-code-sub.json"
    cache.write_text(json.dumps({"apiKey": key}))
    cache.chmod(0o600)
    return cache


def _tiny_png_file(path: Path) -> Path:
    # Minimal valid 1x1 PNG header + data
    data = (
        b"\x89PNG\r\n\x1a\n"
        b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
        b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    path.write_bytes(data)
    return path


def _tiny_wav_file(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 320)
    return path


class _FakeMetaServer:
    def __init__(self, handler_fn):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _dispatch(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                record = {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
                outer.requests.append(record)
                handler_fn(record, self)

            do_GET = _dispatch
            do_POST = _dispatch

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def _send_json(handler, payload, status=200):
    raw = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def _send_bytes(handler, raw: bytes, content_type="application/octet-stream", status=200):
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def test_auth_cache_resolution_isolation_and_windows_home(tmp_path, monkeypatch):
    _, auth, _, _ = _load_media_pkg(monkeypatch, "_test_media_auth")
    assert auth.resolve_api_key() == ("", "muse-code-sub")

    _write_cache(tmp_path, "synthetic-cached")
    assert auth.resolve_api_key() == ("synthetic-cached", "muse-code-sub")

    monkeypatch.setenv("MUSE_CODE_SUB_TOKEN", "synthetic-explicit")
    assert auth.resolve_api_key() == ("synthetic-explicit", "MUSE_CODE_SUB_TOKEN")

    home = tmp_path / "u"
    monkeypatch.delenv("HERMES_HOME", raising=False)
    assert auth.default_hermes_home({}, platform="win32", user_home=home) == (
        home / "AppData" / "Local" / "hermes"
    )
    local_app = tmp_path / "LA"
    assert auth.default_hermes_home(
        {"LOCALAPPDATA": str(local_app), "HERMES_DATA_DIR_SUFFIX": "-alt"},
        platform="win32",
        user_home=home,
    ) == (local_app / "hermes-alt")

    # Routed profile cannot read launch profile cache or env
    secondary = tmp_path / "secondary"
    secondary.mkdir()
    constants = types.ModuleType("hermes_constants")
    constants.get_hermes_home = lambda: secondary
    constants.get_hermes_home_override = lambda: str(secondary)
    scope = types.ModuleType("agent.secret_scope")
    scope.serves_routed_profile = lambda: True
    scope.current_secret_scope_home = lambda: str(secondary)
    scope.current_secret_scope = lambda: {}
    with patch.dict(sys.modules, {"hermes_constants": constants, "agent.secret_scope": scope}):
        assert auth.resolve_api_key() == ("", "muse-code-sub")


def test_image_download_upgrades_meta_http_and_rejects_foreign_host(monkeypatch):
    _, auth, _, _ = _load_media_pkg(monkeypatch, "_test_media_url")
    assert auth._resolve_target_url(
        "http://api.meta.ai/v1/3d/job_1/artifacts/a/content",
        "https://api.meta.ai/v1",
    ) == "https://api.meta.ai/v1/3d/job_1/artifacts/a/content"
    with pytest.raises(auth.MetaApiError, match="different host"):
        auth._resolve_target_url("https://evil.example/a", "https://api.meta.ai/v1")
    with pytest.raises(auth.MetaApiError, match="non-https"):
        auth._resolve_target_url("http://evil.example/a", "https://api.meta.ai/v1")


def test_image_gen_text_and_edit_paths(tmp_path, monkeypatch):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_img")
    b64_img = base64.b64encode(b"RIFF\x04\x00\x00\x00WEBP").decode("ascii")

    def respond(record, handler):
        if record["path"] in ("/v1/images/generations", "/v1/images/edits"):
            _send_json(handler, {"data": [{"b64_json": b64_img}]})
        else:
            _send_json(handler, {"error": {"message": "unexpected"}}, status=404)

    server = _FakeMetaServer(respond)
    try:
        gen = providers.MuseCodeImageGenProvider()
        gen._base_url = server.base_url
        assert gen.name == "muse-code"
        assert gen.is_available() is True
        assert [m["id"] for m in gen.list_models()] == ["muse-image-2.0", "muse-image-1.0"]

        out = gen.generate("a red dot", aspect_ratio="square")
        assert out["success"] is True
        assert out["modality"] == "text"
        assert out["model"] == "muse-image-2.0"
        assert Path(out["image"]).is_file()
        sent0 = json.loads(server.requests[0]["body"])
        assert server.requests[0]["path"] == "/v1/images/generations"
        assert sent0["size"] == "1024x1024"

        src_png = _tiny_png_file(tmp_path / "src.png")
        refs = [str(src_png)] + [f"https://example.com/r{i}.png" for i in range(12)]
        edit = gen.generate("make blue", image_url=str(src_png), reference_image_urls=refs)
        assert edit["success"] is True
        assert edit["modality"] == "image"
        assert edit["reference_count"] == 10
        sent1 = json.loads(server.requests[1]["body"])
        assert server.requests[1]["path"] == "/v1/images/edits"
        assert len(sent1["images"]) == 10
        assert sent1["images"][0]["image_url"].startswith("data:image/png;base64,")
    finally:
        server.close()


def test_video_gen_poll_download_and_failure(tmp_path, monkeypatch):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_vid")
    state = {"polls": 0, "mode": "ok"}

    def respond(record, handler):
        if record["method"] == "POST" and record["path"] == "/v1/videos":
            _send_json(handler, {"id": "vid_123", "status": "queued"})
        elif record["method"] == "GET" and record["path"] == "/v1/videos/vid_123":
            state["polls"] += 1
            if state["mode"] == "fail":
                _send_json(handler, {"id": "vid_123", "status": "failed", "error": "boom"})
            elif state["polls"] < 2:
                _send_json(handler, {"id": "vid_123", "status": "processing"})
            else:
                _send_json(handler, {"id": "vid_123", "status": "completed"})
        elif record["method"] == "GET" and record["path"] == "/v1/videos/vid_123/content":
            _send_bytes(handler, b"\x00\x00\x00\x18ftypisom", "video/mp4")
        else:
            _send_json(handler, {"error": {"message": "unexpected"}}, status=404)

    server = _FakeMetaServer(respond)
    try:
        vid = providers.MuseCodeVideoGenProvider()
        vid._base_url = server.base_url
        vid._poll_interval_s = 0.01
        res = vid.generate("orbit", duration=99)
        assert res["success"] is True
        assert res["duration"] == 30
        assert res["job_id"] == "vid_123"
        assert Path(res["video"]).read_bytes().startswith(b"\x00\x00\x00\x18ftypisom")
        assert json.loads(server.requests[0]["body"])["duration"] == 30

        state["mode"] = "fail"
        state["polls"] = 0
        bad = vid.generate("orbit")
        assert bad["success"] is False
        assert bad["error_type"] == "job_failed"
    finally:
        server.close()


def test_transcription_wav_ogg_and_error_envelope(tmp_path, monkeypatch):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_stt")
    captured = []

    def respond(record, handler):
        captured.append(record["body"])
        _send_json(handler, {"transcript": "hello muse", "audioDurationMs": 240, "turns": []})

    server = _FakeMetaServer(respond)
    try:
        stt = providers.MuseCodeTranscriptionProvider()
        stt._base_url = server.base_url
        wav = _tiny_wav_file(tmp_path / "sample.wav")
        res_wav = stt.transcribe(str(wav), mode="DIARIZATION")
        assert res_wav["success"] is True
        assert res_wav["transcript"] == "hello muse"
        assert res_wav["provider"] == "muse-code"
        assert b'"audioEncoding": "WAV"' in captured[0]
        assert b'"mode": "DIARIZATION"' in captured[0]

        ogg = tmp_path / "sample.ogg"
        ogg.write_bytes(b"OggS\x00\x02fake")
        monkeypatch.setattr(providers.shutil, "which", lambda name: None)
        res_ogg = stt.transcribe(str(ogg))
        assert res_ogg["success"] is True
        assert b'"audioEncoding": "OGG_OPUS"' in captured[1]

        missing = stt.transcribe(str(tmp_path / "missing.wav"))
        assert missing["success"] is False
        assert missing["transcript"] == ""
        assert missing["provider"] == "muse-code"
    finally:
        server.close()


def test_assetgen_3d_tool_checksum_and_foreign_host_refusal(tmp_path, monkeypatch):
    _write_cache(tmp_path)
    _, _, _, tools = _load_media_pkg(monkeypatch, "_test_media_3d")
    mesh = b"glTF\x02\x00\x00\x00fake-mesh"
    mesh_sha = hashlib.sha256(mesh).hexdigest()
    state = {"sha": mesh_sha, "dl_host": None}

    def respond(record, handler):
        if record["method"] == "POST" and record["path"] == "/v1/3d/generation":
            _send_json(handler, {"id": "3d_job_1", "status": "queued"})
        elif record["method"] == "GET" and record["path"] == "/v1/3d/3d_job_1":
            dl_base = state["dl_host"] or server.base_url
            _send_json(
                handler,
                {
                    "id": "3d_job_1",
                    "model": "assetgen-nano-1.0",
                    "status": "completed",
                    "result": {
                        "objects": [
                            {
                                "id": "obj_1",
                                "artifacts": [
                                    {
                                        "id": "art_1",
                                        "kind": "mesh",
                                        "format": "glb",
                                        "sha256": state["sha"],
                                        "download_url": f"{dl_base}/3d/3d_job_1/artifacts/art_1/content",
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        elif record["method"] == "GET" and record["path"].endswith("/content"):
            _send_bytes(handler, mesh, "model/gltf-binary")
        else:
            _send_json(handler, {"error": {"message": "unexpected"}}, status=404)

    server = _FakeMetaServer(respond)
    try:
        tools._BASE_URL = server.base_url
        tools._POLL_INTERVAL_SECS = 0.01
        src_png = _tiny_png_file(tmp_path / "obj.png")
        out = json.loads(tools.handle_assetgen_3d({"image_path": str(src_png), "format": "glb"}))
        assert out["success"] is True
        saved = Path(out["files"][0]["path"])
        assert saved.read_bytes() == mesh
        assert out["files"][0]["sha256"] == mesh_sha

        state["sha"] = "0" * 64
        bad_sha = json.loads(tools.handle_assetgen_3d({"image_path": str(src_png)}))
        assert bad_sha["success"] is False
        assert bad_sha["error_type"] == "checksum_mismatch"

        state["sha"] = mesh_sha
        state["dl_host"] = "https://foreign.example/v1"
        bad_host = json.loads(tools.handle_assetgen_3d({"image_path": str(src_png)}))
        assert bad_host["success"] is False
        assert bad_host["error_type"] == "api_error"
    finally:
        server.close()


def test_sam_segment_success_and_subscription_unsupported(tmp_path, monkeypatch):
    _write_cache(tmp_path)
    _, _, _, tools = _load_media_pkg(monkeypatch, "_test_media_sam")
    mode = {"unsupported": False}

    def respond(record, handler):
        assert record["headers"].get("x-tbh-contributor-mode") == "0"
        if mode["unsupported"]:
            _send_json(
                handler,
                {
                    "error": {
                        "code": "model_not_available_for_subscription",
                        "message": "This model is not available for subscription accounts.",
                        "type": "invalid_request_error",
                    }
                },
                status=400,
            )
        else:
            _send_json(
                handler,
                {
                    "model": "sam-3.1",
                    "output_text": '{"masks": []}',
                    "output": [{"type": "message", "content": [{"type": "text", "text": "ok"}]}],
                },
            )

    server = _FakeMetaServer(respond)
    try:
        tools._BASE_URL = server.base_url
        src_png = _tiny_png_file(tmp_path / "scene.png")
        ok = json.loads(tools.handle_sam_segment({"prompt": "cat", "image_url": str(src_png)}))
        assert ok["success"] is True
        assert ok["model"] == "sam-3.1"
        assert ok["output_text"] == '{"masks": []}'

        mode["unsupported"] = True
        denied = json.loads(tools.handle_sam_segment({"prompt": "cat", "image_url": str(src_png)}))
        assert denied["success"] is False
        assert denied["error_type"] == "subscription_unsupported"
        assert denied["code"] == "model_not_available_for_subscription"
    finally:
        server.close()


def test_realtime_voice_probe_rfc6455_handshake_and_rejection(tmp_path, monkeypatch):
    _write_cache(tmp_path)
    _, _, _, tools = _load_media_pkg(monkeypatch, "_test_media_ws")
    # RFC 6455 Section 1.3 canonical test vector
    expected_vec = base64.b64encode(
        hashlib.sha1(("dGhlIHNhbXBsZSBub25jZQ==" + tools._WS_GUID).encode("ascii")).digest()
    ).decode("ascii")
    assert expected_vec == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    mode = {"reject": False}

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def serve():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(2.0)
                raw = conn.recv(4096).decode("utf-8", "replace")
                if mode["reject"]:
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    continue
                ws_key = ""
                for line in raw.split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        ws_key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(
                    hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
                ).decode("ascii")
                msg = b'{"type":"session.created"}'
                frame = bytes([0x81, len(msg)]) + msg
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                    + frame
                )
                try:
                    conn.recv(64)
                except OSError:
                    pass

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        tools._WS_ORIGIN = f"ws://127.0.0.1:{port}/v1"
        ok = json.loads(tools.handle_realtime_voice_probe({"endpoint": "voice"}))
        assert ok["success"] is True
        assert "101" in ok["status_line"]
        assert ok["initial_event"] == '{"type":"session.created"}'

        mode["reject"] = True
        bad = json.loads(tools.handle_realtime_voice_probe({"endpoint": "asr"}))
        assert bad["success"] is False
        assert bad["error_type"] == "handshake_failed"
    finally:
        stop.set()
        srv.close()
        worker.join(timeout=2)


def test_register_is_probe_safe_and_matches_manifest_tools(monkeypatch):
    pkg, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_reg")
    pkg.register(None)
    pkg.register(object())

    recorded = {"tools": [], "img": [], "vid": [], "stt": []}

    class Ctx:
        def register_image_gen_provider(self, p):
            recorded["img"].append(p.name)

        def register_video_gen_provider(self, p):
            recorded["vid"].append(p.name)

        def register_transcription_provider(self, p):
            recorded["stt"].append(p.name)

        def register_tool(self, *, name, **kwargs):
            recorded["tools"].append(name)

    pkg.register(Ctx())
    assert recorded["tools"] == [
        "muse_assetgen_3d",
        "muse_sam_segment",
        "muse_video_fetch",
        "muse_realtime_voice_probe",
    ]
    manifest = (MEDIA_DIR / "plugin.yaml").read_text(encoding="utf-8")
    for tool_name in recorded["tools"]:
        assert f"- {tool_name}" in manifest
    if providers._HAS_IMAGE_GEN:
        assert recorded["img"] == ["muse-code"]
    if providers._HAS_VIDEO_GEN:
        assert recorded["vid"] == ["muse-code"]
    if providers._HAS_TRANSCRIPTION:
        assert recorded["stt"] == ["muse-code"]
    assert os.environ.get("MUSE_CODE_SUB_TOKEN") is None


PRIVATE_KEY = b"-----BEGIN OPENSSH PRIVATE KEY-----\nc3ludGhldGlj\n-----END OPENSSH PRIVATE KEY-----\n"


class _ScriptedApi:
    """Answer each path from its own list; the last answer repeats."""

    def __init__(self, **scripts):
        self.scripts = {key: list(value) for key, value in scripts.items()}
        self.server = _FakeMetaServer(self._respond)
        self.requests = self.server.requests
        self.base_url = self.server.base_url

    def _respond(self, record, handler):
        path = record["path"].removeprefix("/v1/")
        if record["method"] == "POST":
            key = "submit"
        else:
            key = "content" if path.endswith("/content") else "status"
        script = self.scripts[key]
        answer = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(answer, bytes):
            _send_bytes(handler, answer)
        elif isinstance(answer, int):
            _send_json(handler, {"error": {"message": f"upstream {answer}"}}, status=answer)
        else:
            _send_json(handler, answer)

    def sent(self, method="POST"):
        return [r for r in self.requests if r["method"] == method]


@pytest.fixture
def scripted():
    apis = []

    def start(**scripts):
        apis.append(_ScriptedApi(**scripts))
        return apis[-1]

    yield start
    for api in apis:
        api.server.close()


def _video_provider(providers, api):
    vid = providers.MuseCodeVideoGenProvider()
    vid._base_url = api.base_url
    vid._poll_interval_s = 0.01
    vid._download_backoff_s = 0.01
    return vid


QUEUED = {"id": "vid_1", "status": "queued"}
DONE = {"id": "vid_1", "status": "completed"}


def test_every_media_request_opts_out_of_training(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, tools = _load_media_pkg(monkeypatch, "_test_media_consent")
    png = str(_tiny_png_file(tmp_path / "a.png"))
    b64 = base64.b64encode(b"RIFF\x04\x00\x00\x00WEBP").decode("ascii")
    api = scripted(
        submit=[{**QUEUED, "transcript": "hi", "data": [{"b64_json": b64}]}],
        status=[{**DONE, "result": {"objects": [{"artifacts": [{"download_url": "/a/content"}]}]}}],
        content=[b"bytes"],
    )
    for cls in (providers.MuseCodeImageGenProvider, providers.MuseCodeTranscriptionProvider):
        monkeypatch.setattr(cls, "_base_url", api.base_url)
    monkeypatch.setattr(tools, "_BASE_URL", api.base_url)
    monkeypatch.setattr(tools, "_POLL_INTERVAL_SECS", 0.01)

    image = providers.MuseCodeImageGenProvider()
    assert image.generate("dot")["success"] is True
    assert image.generate("dot", image_url=png)["success"] is True
    assert _video_provider(providers, api).generate("orbit")["success"] is True
    wav = str(_tiny_wav_file(tmp_path / "a.wav"))
    assert providers.MuseCodeTranscriptionProvider().transcribe(wav)["success"] is True
    assert json.loads(tools.handle_assetgen_3d({"image_path": png}))["success"] is True
    assert json.loads(tools.handle_sam_segment({"prompt": "x", "image_url": png}))["success"] is True

    assert {r["path"] for r in api.sent()} == {
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/videos",
        "/v1/asr/transcribe",
        "/v1/3d/generation",
        "/v1/responses",
    }
    assert {r["headers"].get("x-tbh-contributor-mode") for r in api.requests} == {"0"}


def test_secrets_are_never_sent_as_images_or_audio(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, tools = _load_media_pkg(monkeypatch, "_test_media_secrets")
    api = scripted(submit=[{}])
    for cls in (
        providers.MuseCodeImageGenProvider,
        providers.MuseCodeVideoGenProvider,
        providers.MuseCodeTranscriptionProvider,
    ):
        monkeypatch.setattr(cls, "_base_url", api.base_url)
    monkeypatch.setattr(tools, "_BASE_URL", api.base_url)
    monkeypatch.setattr(providers.shutil, "which", lambda name: None)

    for name in ("id_ed25519", "photo.png", "voice.wav", "voice.ogg"):
        secret = tmp_path / name
        secret.write_bytes(PRIVATE_KEY)
        path = str(secret)
        image = providers.MuseCodeImageGenProvider().generate("x", image_url=path)
        video = providers.MuseCodeVideoGenProvider().generate("x", reference_image_urls=[path])
        speech = providers.MuseCodeTranscriptionProvider().transcribe(path)
        mesh = json.loads(tools.handle_assetgen_3d({"image_path": path}))
        sam = json.loads(tools.handle_sam_segment({"prompt": "x", "image_url": path}))
        assert not any(r["success"] for r in (image, video, speech, mesh, sam))
        assert "not sent" in image["error"]
    assert api.requests == []


def test_hermes_file_guards_are_honored(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, tools = _load_media_pkg(monkeypatch, "_test_media_guard")
    safety = types.ModuleType("agent.file_safety")

    def refuse_read(path):
        raise ValueError(f"read denied: {path}")

    safety.raise_if_read_blocked = refuse_read
    safety.get_write_denied_error = lambda path: "write denied" if "protected" in path else None
    safety.is_write_denied = lambda path: False
    monkeypatch.setitem(sys.modules, "agent.file_safety", safety)
    api = scripted(submit=[{}])
    monkeypatch.setattr(tools, "_BASE_URL", api.base_url)
    monkeypatch.setattr(providers.MuseCodeTranscriptionProvider, "_base_url", api.base_url)

    png = str(_tiny_png_file(tmp_path / "a.png"))
    blocked = json.loads(tools.handle_assetgen_3d({"image_path": png}))
    assert "read denied" in blocked["error"]
    wav = str(_tiny_wav_file(tmp_path / "a.wav"))
    assert "read denied" in providers.MuseCodeTranscriptionProvider().transcribe(wav)["error"]
    # The destination is checked before a job costs quota.
    out = {"image_path": "https://example.com/a.png", "output_path": str(tmp_path / "protected")}
    assert "write denied" in json.loads(tools.handle_assetgen_3d(out))["error"]
    assert api.requests == []


def test_3d_output_always_gets_a_mesh_extension(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, _, tools = _load_media_pkg(monkeypatch, "_test_media_3d_path")
    assert tools._artifact_path(Path("/x/car.glb"), "glb", None) == Path("/x/car.glb")
    assert tools._artifact_path(Path("/x/car.v2"), "glb", None) == Path("/x/car.v2.glb")
    assert tools._artifact_path(Path("/x/car.glb"), "glb", 1) == Path("/x/car_1.glb")

    done = {**DONE, "result": {"objects": [{"artifacts": [{"download_url": "/a/content"}]}]}}
    api = scripted(submit=[QUEUED], status=[done], content=[b"mesh"])
    monkeypatch.setattr(tools, "_BASE_URL", api.base_url)
    monkeypatch.setattr(tools, "_POLL_INTERVAL_SECS", 0.01)
    keys = tmp_path / "authorized_keys"
    keys.write_text("ssh-ed25519 mine\n")
    args = {"image_path": "https://example.com/a.png", "output_path": str(keys)}
    result = json.loads(tools.handle_assetgen_3d(args))
    assert result["files"][0]["path"] == str(tmp_path / "authorized_keys.glb")
    assert keys.read_text() == "ssh-ed25519 mine\n"


def test_video_request_uses_the_documented_fields(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_vid_fields")
    api = scripted(submit=[QUEUED], status=[DONE], content=[b"mp4"])
    vid = _video_provider(providers, api)
    caps = vid.capabilities()
    assert caps["aspect_ratios"] == ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
    assert caps["resolutions"] == ["720p"]
    assert caps["max_reference_images"] == 20

    first, ref = "https://example.com/first.png", "https://example.com/ref.png"
    result = vid.generate(
        "she waves",
        image_url=first,
        reference_image_urls=[ref, first],
        aspect_ratio="9:16",
        resolution="1080p",
        duration=6,
    )
    assert json.loads(api.sent()[0]["body"]) == {
        "model": "muse-video-2.0",
        "prompt": "Open on @Image1. she waves",
        "duration": 6,
        "ratio": "9:16",
        "resolution": "720p",
        "reference_images": [{"image_url": first}, {"image_url": ref}],
    }
    assert (result["resolution"], result["aspect_ratio"]) == ("720p", "9:16")

    vid.generate("@Image1 turns into @Image2", image_url=first, reference_image_urls=[ref])
    assert json.loads(api.sent()[1]["body"])["prompt"] == "@Image1 turns into @Image2"
    vid.generate("a map", reference_image_urls=[ref])
    assert json.loads(api.sent()[2]["body"])["prompt"] == "a map"
    too_many = vid.generate("x", reference_image_urls=[f"https://example.com/{i}" for i in range(21)])
    assert too_many["error_type"] == "invalid_request"
    assert len(api.sent()) == 3


def test_video_survives_transient_errors(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_vid_retry")
    api = scripted(submit=[QUEUED], status=[502, 429, QUEUED, DONE], content=[503, b"mp4"])
    result = _video_provider(providers, api).generate("orbit")
    assert result["success"] is True
    assert Path(result["video"]).read_bytes() == b"mp4"
    assert len(api.sent()) == 1


@pytest.mark.parametrize(
    ("status", "content", "error_type"),
    [([502], [b""], "timeout"), ([403], [b""], "download_failed"), ([DONE], [500], "download_failed")],
    ids=["never-finishes", "check-refused", "download-fails"],
)
def test_lost_video_can_be_fetched_by_its_job_id(
    tmp_path, monkeypatch, scripted, status, content, error_type
):
    _write_cache(tmp_path)
    _, _, providers, tools = _load_media_pkg(monkeypatch, "_test_media_vid_lost")
    api = scripted(submit=[QUEUED], status=status, content=content)
    vid = _video_provider(providers, api)
    vid._poll_deadline_s = 0.05
    result = vid.generate("orbit")
    assert result["error_type"] == error_type
    assert result["job_id"] == "vid_1"
    assert "do not submit it again" in result["error"]
    assert "muse_video_fetch" in result["error"]

    later = scripted(status=[DONE], content=[b"mp4"])
    monkeypatch.setattr(tools, "_BASE_URL", later.base_url)
    fetched = json.loads(tools.handle_video_fetch({"job_id": "vid_1"}))
    assert Path(fetched["video"]).read_bytes() == b"mp4"
    assert later.sent() == []
    assert json.loads(tools.handle_video_fetch({}))["success"] is False


def test_failed_video_reports_metas_advice(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_vid_failed")
    error = {"code": "service_overloaded", "message": "Busy", "retryable": True}
    api = scripted(submit=[QUEUED], status=[{"status": "failed", "error": error}])
    result = _video_provider(providers, api).generate("orbit")
    assert result["error_type"] == "job_failed"
    assert result["error"] == "Busy (service_overloaded). Submitting it again may work"


def test_3d_job_is_resumed_instead_of_resubmitted(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, auth, _, tools = _load_media_pkg(monkeypatch, "_test_media_3d_resume")
    done = {**DONE, "result": {"objects": [{"artifacts": [{"download_url": "/a/content"}]}]}}
    api = scripted(submit=[QUEUED], status=[401], content=[b"mesh"])
    monkeypatch.setattr(tools, "_BASE_URL", api.base_url)
    monkeypatch.setattr(tools, "_POLL_INTERVAL_SECS", 0.01)
    lost = json.loads(tools.handle_assetgen_3d({"image_path": "https://example.com/a.png"}))
    assert lost["job_id"] == "vid_1" and "job_id='vid_1'" in lost["error"]

    api.scripts["status"] = [503, done]
    resumed = json.loads(tools.handle_assetgen_3d({"job_id": "vid_1"}))
    assert resumed["success"] is True
    assert len(api.sent()) == 1


def test_image_edit_sends_the_requested_size(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_edit_size")
    b64 = base64.b64encode(b"RIFF\x04\x00\x00\x00WEBP").decode("ascii")
    api = scripted(submit=[{"data": [{"b64_json": b64}]}])
    image = providers.MuseCodeImageGenProvider()
    image._base_url = api.base_url
    image.generate("x", aspect_ratio="portrait", image_url="https://example.com/a.png")
    assert json.loads(api.sent()[0]["body"])["size"] == "1024x1536"


def _write_wav(path, rate=16000, channels=1, width=2, secs=0.1):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(b"\x00" * int(rate * secs) * channels * width)
    return path


def test_transcription_converts_to_the_documented_format(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_stt_convert")
    api = scripted(submit=[{"transcript": "hi"}])
    stt = providers.MuseCodeTranscriptionProvider()
    stt._base_url = api.base_url
    converted = []

    def fake_ffmpeg(command, **kwargs):
        converted.append(Path(command[command.index("-i") + 1]).name)
        _write_wav(command[-1], rate=24000)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(providers.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(providers.subprocess, "run", fake_ffmpeg)
    assert stt.transcribe(str(_write_wav(tmp_path / "ok.wav", rate=24000)))["success"] is True
    assert converted == []
    _write_wav(tmp_path / "stereo.wav", channels=2)
    _write_wav(tmp_path / "cd.wav", rate=44100)
    _write_wav(tmp_path / "eight.wav", width=1)
    (tmp_path / "note.ogg").write_bytes(b"OggS\x00\x02fake")
    for name in ("stereo.wav", "cd.wav", "eight.wav", "note.ogg"):
        assert stt.transcribe(str(tmp_path / name))["success"] is True
        assert b'"audioEncoding": "WAV"' in api.sent()[-1]["body"]
    assert converted == ["stereo.wav", "cd.wav", "eight.wav", "note.ogg"]

    monkeypatch.setattr(providers.shutil, "which", lambda name: None)
    assert "install ffmpeg" in stt.transcribe(str(tmp_path / "cd.wav"))["error"]
    before = len(api.sent())
    long_clip = stt.transcribe(str(_write_wav(tmp_path / "long.wav", secs=601)))
    assert "10 minutes" in long_clip["error"]
    assert len(api.sent()) == before


def test_transcription_passes_the_language(tmp_path, monkeypatch, scripted):
    _write_cache(tmp_path)
    _, _, providers, _ = _load_media_pkg(monkeypatch, "_test_media_stt_lang")
    names = providers._language_names
    assert names("ko") == ["Korean"]
    assert names("zh-CN") == names("Chinese") == ["Mandarin Chinese"]
    assert names("korean, en_US, ko") == ["Korean", "English"]
    assert names(None) == names("auto") == names("xx") == []

    api = scripted(submit=[{"transcript": "hi"}])
    stt = providers.MuseCodeTranscriptionProvider()
    stt._base_url = api.base_url
    wav = str(_tiny_wav_file(tmp_path / "a.wav"))
    stt.transcribe(wav, language="ko")
    assert b'"languageBias": ["Korean"]' in api.sent()[0]["body"]
    stt.transcribe(wav)
    assert b"languageBias" not in api.sent()[1]["body"]
