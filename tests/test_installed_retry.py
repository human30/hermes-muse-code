"""Check ordinary SDK retry semantics against a synthetic loopback origin."""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


def test_sdk_rate_limit_retry_preserves_the_prepared_body(monkeypatch):
    if not os.getenv("HERMES_TEST_SOURCE") and os.getenv("HERMES_REQUIRE_INSTALLED") != "1":
        pytest.skip("requires installed Hermes SDK")
    from openai import OpenAI

    here = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(here))
    import muse_adapter

    # Other unit tests load this module under a separate name. Keep this test
    # independent of a previous import from another checkout.
    assert Path(sys.modules["muse_adapter"].__file__).resolve().parent == here
    captured = []
    modes = []

    class Origin(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            modes.append(self.headers.get_all("X-Tbh-Contributor-Mode"))
            captured.append(self.rfile.read(int(self.headers["Content-Length"])))
            limited = len(captured) % 2 == 1
            status = 429 if limited else 200
            body = b'{"error":{"message":"synthetic limit"}}' if limited else b'{"id":"synthetic","object":"response"}'
            self.send_response(status)
            if limited:
                self.send_header("Retry-After", "0.01")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("localhost", 0), Origin) as origin:
        worker = threading.Thread(target=origin.serve_forever, daemon=True)
        worker.start()
        relay = muse_adapter.start_adapter(upstream=f"http://localhost:{origin.server_port}", ports=(0,),
                                           prompt_cache_retention="in_memory")
        try:
            with OpenAI(base_url=relay.base_url, api_key="synthetic", max_retries=1, timeout=3) as sdk:
                for override, expected, store in [({}, "in_memory", False),
                                                    ({"prompt_cache_retention": "24h"}, "24h", False),
                                                    ({"prompt_cache_retention": None}, None, True)]:
                    before = len(captured)
                    result = sdk.responses.create(model="muse-ember-1.1", input="test", store=store, extra_body=override)
                    assert result.id == "synthetic"
                    first, second = captured[before:]
                    assert modes[before:] == [["0"], ["0"]]
                    assert first == second
                    sent = json.loads(second)
                    assert sent["prompt_cache_retention"] == expected
                    assert sent["store"] is store
        finally:
            relay.close()
            origin.shutdown()
            worker.join(timeout=2)
