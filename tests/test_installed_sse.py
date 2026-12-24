"""Drive the loopback SSE relay into the real SDK and Hermes assembler."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_live_assembler_rejects_premature_eof_and_preserves_incomplete(tmp_path):
    source = os.getenv("HERMES_TEST_SOURCE")
    if not source and os.getenv("HERMES_REQUIRE_INSTALLED") != "1":
        pytest.skip("requires installed Hermes runtime")
    assert source
    repo = Path(__file__).resolve().parents[1]
    env = {k: os.environ[k] for k in ("PATH", "LANG", "TMPDIR") if k in os.environ}
    pythonpath = os.pathsep.join(
        p for p in (source, str(repo), os.environ.get("PYTHONPATH", "")) if p
    )
    env.update(HOME=str(tmp_path), HERMES_HOME=str(tmp_path), PYTHONPATH=pythonpath)
    script = r'''
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.codex_runtime import _consume_codex_event_stream
from openai import OpenAI
from run_agent import _StreamErrorEvent
import muse_adapter

connect = socket.socket.connect

def loopback_only(sock, address):
    assert address[0] == "127.0.0.1", "non-loopback transport in integration test"
    return connect(sock, address)

socket.socket.connect = loopback_only

def frame(event):
    return ("event: " + event["type"] + "\ndata: " + json.dumps(event) + "\n\n").encode()

def delta():
    return {"type": "response.output_text.delta", "delta": "synthetic partial text", "item_id": "msg_one", "output_index": 0, "content_index": 0, "sequence_number": 1}

class Upstream(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode = body["input"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(frame(delta()))
        if mode == "early DONE":
            self.wfile.write(b"data: [DONE]\n\n")
        if mode == "tool EOF":
            self.wfile.write(frame({"type": "response.output_item.added", "output_index": 1, "sequence_number": 2,
                "item": {"type": "function_call", "name": "synthetic_function", "id": "fc_one", "call_id": "call_one", "arguments": ""}}))
            self.wfile.write(frame({"type": "response.function_call_arguments.delta", "item_id": "fc_one", "output_index": 1,
                "sequence_number": 3, "delta": '{"x":'}))
        if mode == "incomplete":
            self.wfile.write(frame({"type": "response.incomplete", "sequence_number": 2, "response": {
                "id": "resp_one", "object": "response", "model": "synthetic", "created_at": 0, "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"}, "output": [], "parallel_tool_calls": False,
                "tool_choice": "auto", "tools": [], "error": None, "temperature": 1, "top_p": 1}}))

with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    adapter = muse_adapter.start_adapter(upstream=f"http://127.0.0.1:{upstream.server_port}", ports=(0,))
    try:
        with OpenAI(base_url=adapter.base_url, api_key="synthetic", max_retries=0, timeout=3) as client:
            for mode in ("text EOF", "tool EOF", "early DONE", "incomplete"):
                try:
                    with client.responses.create(model="muse-ember-1.1", input=mode, stream=True) as events:
                        result = _consume_codex_event_stream(events, model="synthetic")
                except _StreamErrorEvent as error:
                    assert mode != "incomplete" and error.code == "upstream_stream_truncated", (mode, error.code)
                else:
                    assert mode == "incomplete" and result.status == "incomplete", (mode, result.status)
    finally:
        adapter.close()
        upstream.shutdown()
        thread.join(timeout=2)
'''
    run = subprocess.run([os.environ.get("HERMES_TEST_PYTHON", sys.executable), "-c", script], env=env, capture_output=True, text=True, timeout=35, check=False)
    assert run.returncode == 0, run.stderr
