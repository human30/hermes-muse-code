"""Hermetic tests for the Muse Code loopback wire adapter.

No network: the proxy tests point the adapter at a local ``http.server`` fake
upstream, and the unit tests never touch a socket.
"""

import http.client
import http.server
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ADAPTER_FILE = REPO / "muse_adapter.py"


def _load():
    name = "_hermes_test_muse_adapter"
    spec = importlib.util.spec_from_file_location(name, ADAPTER_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


adapter = _load()


@pytest.fixture(autouse=True)
def _isolated_adapter():
    """Every test starts and leaves no process-wide adapter behind."""
    adapter.stop_adapter()
    yield
    adapter.stop_adapter()


def tool(name, **extra):
    return {
        "type": "function",
        "name": name,
        "description": f"Tool {name}.",
        "parameters": {"type": "object", "properties": {}},
        **extra,
    }


# -- wire rules -----------------------------------------------------------


def test_contract_version_upstream_and_collision_set_are_pinned():
    assert adapter.ADAPTER_VERSION == 5
    assert adapter.DEFAULT_UPSTREAM == "https://api.meta.ai"
    assert adapter.DEFAULT_PORTS == (43219, 43220, 43221, 43222)
    for name in (
        "read_file",
        "write_file",
        "edit_file",
        "bash",
        "web_search",
        "web_fetch",
        "workflow",
        "search",
        "write_todos",
        "tool_search",
        "subagent_send_message",
        "subagent_cancel",
    ):
        assert name in adapter.COLLIDING_TOOL_NAMES
    assert "get_weather" not in adapter.COLLIDING_TOOL_NAMES
    assert len(adapter.COLLIDING_TOOL_NAMES) == 40
    assert adapter.is_adapted_path("/v1/responses")
    assert adapter.is_adapted_path("/v1/chat/completions")
    assert not adapter.is_adapted_path("/v1/models")


def test_only_colliding_flat_function_tools_are_aliased():
    plan = adapter.plan_tool_aliases(
        [
            tool("bash"),
            tool("get_weather"),
            tool("read_file"),
            {"type": "namespace", "name": "muse", "tools": [tool("bash")]},
            {"type": "web_search"},
        ]
    )
    assert list(plan.aliases.items()) == [
        ("bash", "client_bash"),
        ("read_file", "client_read_file"),
    ]
    assert plan.reverse["client_bash"] == "bash"
    assert "read_file" not in plan.aliases.values()


def test_the_all_mode_aliases_every_flat_function_tool():
    plan = adapter.plan_tool_aliases(
        [tool("read"), tool("bash"), {"type": "web_search"}, tool("get_weather")],
        all_tools=True,
    )
    assert list(plan.aliases) == ["read", "bash", "get_weather"]


def test_an_alias_that_already_exists_gets_a_stable_suffix():
    plan = adapter.plan_tool_aliases([tool("bash"), tool("client_bash")])
    assert plan.aliases["bash"] == "client_bash_2"
    assert plan.reverse["client_bash_2"] == "bash"


def test_the_request_rewrite_aliases_tools_history_and_forced_choice():
    original = {
        "model": "muse-spark-1.3",
        "tools": [tool("bash"), tool("get_weather")],
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
        ],
        "tool_choice": {"type": "function", "name": "bash"},
        "reasoning_effort": "low",
        "max_output_tokens": 8,
        "unknown_field": {"kept": True},
    }
    adapted = adapter.transform_request_body(original)
    body = adapted.body
    assert [entry["name"] for entry in body["tools"]] == ["client_bash", "get_weather"]
    assert body["input"][1]["name"] == "client_bash"
    assert "name" not in body["input"][2]
    assert body["tool_choice"] == "auto"
    assert body["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in body
    assert body["max_output_tokens"] == 16
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["unknown_field"] == {"kept": True}
    assert original["tools"][0]["name"] == "bash"
    assert len(adapted.notes) == 5


def test_a_request_without_collisions_only_gets_the_parameter_normalisation():
    adapted = adapter.transform_request_body(
        {
            "model": "muse-spark-1.3",
            "tools": [tool("get_weather")],
            "tool_choice": "auto",
            "max_output_tokens": 64,
            "include": ["reasoning.encrypted_content"],
        }
    )
    assert [entry["name"] for entry in adapted.body["tools"]] == ["get_weather"]
    assert adapted.body["tool_choice"] == "auto"
    assert adapted.body["max_output_tokens"] == 64
    assert adapted.body["include"] == ["reasoning.encrypted_content"]
    assert adapted.notes == ()


def test_an_explicit_reasoning_effort_wins_and_is_not_overwritten():
    body = adapter.transform_request_body(
        {"reasoning_effort": "low", "reasoning": {"effort": "high", "summary": "auto"}}
    ).body
    assert body["reasoning"] == {"effort": "high", "summary": "auto"}
    assert "reasoning_effort" not in body


def test_the_json_response_transform_restores_names_and_leaves_other_items_alone():
    body = {
        "tools": [tool("client_bash"), tool("get_weather")],
        "output": [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "x"},
            {
                "type": "function_call",
                "id": "fc_1",
                "name": "client_bash",
                "arguments": '{"command":"ls"}',
            },
            {"type": "message", "role": "assistant", "content": []},
        ],
    }
    out = adapter.transform_response_body(body, {"client_bash": "bash"})
    assert out is body
    assert body["output"][1]["name"] == "bash"
    assert body["output"][0]["encrypted_content"] == "x"
    assert body["tools"][0]["name"] == "bash"
    assert body["tools"][1]["name"] == "get_weather"


def _sse_line(event):
    return f"data: {json.dumps(event)}"


def test_sse_restores_names_everywhere_and_repairs_empty_arguments():
    restorer = adapter.SseRestorer({"client_bash": "bash"})
    events = [
        {
            "type": "response.created",
            "response": {
                "tools": [tool("client_bash", description="Runs a command.")],
                "output": [],
            },
        },
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "id": "fc_1", "name": "client_bash", "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "delta": '{"command":"ls"}',
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "name": "client_bash",
            "arguments": '{"command":"ls"}',
        },
        {
            "type": "response.output_item.done",
            "item": {"type": "function_call", "id": "fc_1", "name": "client_bash", "arguments": ""},
        },
        {
            "type": "response.completed",
            "response": {
                "tools": [tool("client_bash", description="Runs a command.")],
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "name": "client_bash",
                        "arguments": "",
                    }
                ],
            },
        },
    ]
    output = "\n".join(restorer.feed(_sse_line(event)) for event in events)
    assert "client_bash" not in output
    assert '"name":"bash"' in output
    assert '"arguments":"{\\"command\\":\\"ls\\"}"' in output


def test_streamed_arguments_keep_parallel_calls_separate_across_snapshots():
    restorer = adapter.SseRestorer({})
    for _ in range(2048):
        for item_id, piece in (("a", "가"), ("b", "b")):
            restorer.feed(_sse_line({"type": "response.function_call_arguments.delta",
                                     "item_id": item_id, "delta": piece}))
    first = {"type": "function_call", "id": "a", "arguments": ""}
    second = {"type": "function_call", "id": "b", "arguments": ""}
    done = restorer.feed(_sse_line({"type": "response.output_item.done", "item": first}))
    assert json.loads(done[5:])["item"]["arguments"] == "가" * 2048
    final = restorer.feed(_sse_line({"type": "response.completed", "response": {"output": [second, first]}}))
    assert [i["arguments"] for i in json.loads(final[5:])["response"]["output"]] == ["b" * 2048, "가" * 2048]


def test_sse_leaves_other_lines_and_crlf_untouched():
    restorer = adapter.SseRestorer({})
    assert restorer.feed("event: response.created") == "event: response.created"
    assert restorer.feed("data: [DONE]") == "data: [DONE]"
    assert restorer.feed("data: not-json") == "data: not-json"
    restored = restorer.feed(_sse_line({"type": "response.created", "response": {}}) + "\r")
    assert restored.endswith("\r")
    assert restored.startswith("data: ")


# -- proxy ----------------------------------------------------------------


class _FakeUpstream:
    """Local stdlib HTTP server standing in for api.meta.ai."""

    def __init__(self, respond):
        self.requests = []
        upstream = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, format, *args):  # noqa: A002 - stdlib signature
                return

            def do_GET(self):  # noqa: N802 - stdlib handler naming
                upstream._record(self, b"")

            def do_POST(self):  # noqa: N802 - stdlib handler naming
                length = int(self.headers.get("Content-Length") or 0)
                upstream._record(self, self.rfile.read(length))

        self._respond = respond
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.origin = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _record(self, handler, body):
        record = {
            "method": handler.command,
            "path": handler.path,
            "headers": {name.lower(): value for name, value in handler.headers.items()},
            "body": body,
        }
        self.requests.append(record)
        self._respond(record, handler)

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _send_json(handler, payload, status=200):
    data = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _send_sse(handler, events):
    data = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    handler.wfile.write(data)


def _post(url, payload, headers=None):
    # Ordinary SDK inference always supplies a model. Negative consent tests
    # below submit their own raw bytes rather than using this fixture.
    payload = {"model": "muse-ember-1.1", **payload}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer LLM|sentinel",
            **(headers or {}),
        },
    )
    return urllib.request.urlopen(request, timeout=10)


@pytest.mark.parametrize("passthrough", [False, True])
def test_consent_is_request_local_and_fail_closed(passthrough):
    header = "X-Tbh-Contributor-Mode"
    observed = []

    def respond(_record, handler):
        observed.append(handler.headers.get_all(header))
        _send_json(handler, {"ok": True})

    upstream = _FakeUpstream(respond)
    relay = adapter.start_adapter(upstream=upstream.origin, ports=(0,), passthrough=passthrough)
    try:
        for path in ("/responses", "/chat/completions", "/embeddings"):
            for model, stale, expected in (("muse-ember-1.1", "1", "0"),
                                            ("muse-spark-1.3-contributor", "0", "1"),
                                            ("muse-spark-1.3", "1", "0"),
                                            ("muse-spark-1.2-contributor", "0", "1"),
                                            ("muse-spark-1.2", "1", "0"),
                                            ("muse-wonder-1.0", "1", "0")):
                with _post(relay.base_url + path, {"model": model}, {header: stale}) as response:
                    assert response.status == 200
                assert observed[-1] == [expected]
        with urllib.request.urlopen(urllib.request.Request(relay.base_url + "/models", headers={header: "1"})):
            assert observed[-1] is None
        count = len(observed)
        for raw, path in [(b'{}', '/responses'), (b'[]', '/responses'), (b'{', '/responses'),
                          (b'{"model":null}', '/responses'), (b'{"model":" "}', '/responses'),
                          (b'{"model":"muse-ember-1.1","model":"muse-x-contributor"}', '/responses'),
                          (b'{"model":"muse-ember-1.1"}', '/unknown')]:
            request = urllib.request.Request(relay.base_url + path, data=raw, headers={header: "1"})
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=5)
            assert error.value.code == 400
            error.value.close()
        assert len(observed) == count
    finally:
        relay.close()
        upstream.close()


def test_first_request_keeps_64_char_names_and_rejects_oversized_unsupported_shapes():
    upstream = _FakeUpstream(lambda _record, handler: _send_json(handler, {"ok": True}))
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with _post(running.base_url + "/responses", {"tools": [tool("x" * 64)]}) as response:
            assert response.status == 200
        for url, name in (
            ("/chat/completions", tool("x" * 65)),
            ("/responses", {"type": "function", "function": {"name": "x" * 65}}),
        ):
            with pytest.raises(urllib.error.HTTPError) as error:
                _post(running.base_url + url, {"tools": [name]})
            assert error.value.code == 400
            error.value.close()
        assert len(upstream.requests) == 1
        assert json.loads(upstream.requests[0]["body"])["tools"][0]["name"] == "x" * 64
    finally:
        running.close()
        upstream.close()


def test_responses_length_aliases_stay_stable_and_request_local():
    long_a, long_b = "mcp_server__" + "x" * 64 + "a", "mcp_server__" + "x" * 64 + "b"
    declared = [tool(long_a), tool(long_b)]

    def prepare(tools):
        return adapter._prepare_normal_request({"tools": tools}, responses=True, prompt_cache_retention=None)

    base_plan = prepare(declared).plan.aliases
    reserved = base_plan[long_a]
    collision_tools = [*declared, tool(reserved)]
    collided = prepare(collision_tools).plan
    assert collided.aliases == prepare(list(reversed(collision_tools))).plan.aliases
    assert collided.aliases[long_a].endswith("_2")
    assert len(set(collided.aliases.values()) | {reserved}) == 3
    assert all(len(name) <= 64 for name in collided.reverse)
    assert prepare(declared).plan.aliases == base_plan
    assert [t["name"] for t in declared] == [long_a, long_b]


def test_length_alias_roundtrips_responses_definitions_history_deltas_and_final_calls():
    long_name = "mcp_demo_server__" + "operation_" * 8
    long_history_only = "mcp_demo_server__" + "retired_tool_" * 8

    def respond(record, handler):
        sent = json.loads(record["body"])
        wire_name = sent["tools"][0]["name"]
        call = {"type": "function_call", "id": "fn", "name": wire_name, "arguments": ""}
        _send_sse(handler, [
            {"type": "response.output_item.added", "item": call},
            {"type": "response.function_call_arguments.delta", "item_id": "fn", "name": wire_name, "delta": "{}"},
            {"type": "response.output_item.done", "item": call},
            {"type": "response.completed", "response": {"tools": sent["tools"], "output": [call]}},
        ])

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        req = {"tools": [tool(long_name)], "input": [
            {"type": "function_call", "name": long_name},
            {"type": "function_call", "name": long_history_only},
        ]}
        with _post(running.base_url + "/responses", req) as response:
            added, delta, done, final = _events_of(response.read())
        sent = json.loads(upstream.requests[0]["body"])
        assert len(sent["tools"][0]["name"]) <= 64
        assert sent["input"][0]["name"] == sent["tools"][0]["name"]
        assert len(sent["input"][1]["name"]) <= 64 and sent["input"][1]["name"] != long_history_only
        assert added["item"]["name"] == delta["name"] == done["item"]["name"] == long_name
        assert final["response"]["tools"][0]["name"] == final["response"]["output"][0]["name"] == long_name
        assert done["item"]["arguments"] == "{}"
    finally:
        running.close()
        upstream.close()


def test_length_normalized_request_does_not_enter_legacy_refusal_retry():
    upstream = _FakeUpstream(lambda _record, handler: _send_json(handler, {"error": {"code": "client_attestation_denied"}}, status=403))
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(running.base_url + "/responses", {"tools": [tool("x" * 65), tool("synthetic_short")]})
        with error.value as response:
            assert response.code == 403
            assert json.load(response)["error"]["code"] == "client_attestation_denied"
        assert len(upstream.requests) == 1
    finally:
        running.close()
        upstream.close()


def test_first_sse_event_arrives_before_upstream_finishes():
    sentinel = 'data: {"delta":"한"}\n\n'.encode()
    release = threading.Event()

    def respond(_record, handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        split = sentinel.index("한".encode()) + 1
        handler.wfile.write(sentinel[:split])
        handler.wfile.flush()
        handler.wfile.write(sentinel[split:])
        handler.wfile.flush()
        release.wait(timeout=15)

    upstream = _FakeUpstream(respond)
    running = None
    try:
        running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
        with _post(running.base_url + "/responses", {"stream": True}) as response:
            assert json.loads(response.readline().decode().split(":", 1)[1]) == {"delta": "한"}
            assert not release.is_set()
    finally:
        release.set()
        if running is not None:
            running.close()
        upstream.close()


def test_proxy_rewrites_the_request_and_restores_the_streamed_answer():
    events = [
        {"type": "response.created", "response": {"tools": [], "output": []}},
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "id": "fc_1", "name": "client_bash", "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "delta": '{"command":"ls"}',
        },
        {
            "type": "response.output_item.done",
            "item": {"type": "function_call", "id": "fc_1", "name": "client_bash", "arguments": ""},
        },
        {"type": "response.completed", "response": {"tools": [], "output": []}},
    ]
    upstream = _FakeUpstream(lambda record, handler: _send_sse(handler, events))
    log_lines = []
    running = adapter.start_adapter(
        upstream=upstream.origin, ports=(0,), log=log_lines.append
    )
    try:
        with _post(
            f"{running.base_url}/responses",
            {
                "model": "muse-spark-1.3",
                "tools": [tool("bash")],
                "tool_choice": "required",
                "stream": True,
            },
        ) as response:
            assert response.status == 200
            assert "text/event-stream" in response.headers.get("Content-Type", "")
            text = response.read().decode()
    finally:
        running.close()
        upstream.close()

    assert "client_bash" not in text
    assert '"name":"bash"' in text
    assert '"arguments":"{\\"command\\":\\"ls\\"}"' in text

    assert len(upstream.requests) == 1
    forwarded = upstream.requests[0]
    assert forwarded["path"] == "/v1/responses"
    body = json.loads(forwarded["body"])
    assert body["tools"][0]["name"] == "client_bash"
    assert body["tool_choice"] == "auto"
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["stream"] is True
    assert forwarded["headers"]["authorization"] == "Bearer LLM|sentinel"
    assert forwarded["headers"]["x-api-version"] == "1.0.0"
    assert forwarded["headers"]["accept-encoding"] == "identity"
    # Diagnostics never carry credential material or payloads.
    assert all("sentinel" not in line for line in log_lines)
    assert all("command" not in line for line in log_lines)


def test_proxy_restores_json_answers_and_relays_other_paths():
    catalog = {"object": "list", "data": [{"id": "muse-spark-1.3"}]}

    def respond(record, handler):
        if record["method"] == "GET":
            _send_json(handler, catalog)
            return
        _send_json(
            handler,
            {
                "tools": [tool("client_read_file")],
                "output": [
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "x"},
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "name": "client_read_file",
                        "arguments": '{"path":"a"}',
                    },
                ],
            },
        )

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with _post(
            f"{running.base_url}/responses",
            {"model": "muse-spark-1.3", "tools": [tool("read_file")]},
        ) as response:
            body = json.load(response)
        assert body["output"][1]["name"] == "read_file"
        assert body["tools"][0]["name"] == "read_file"
        assert body["output"][0]["encrypted_content"] == "x"

        request = urllib.request.Request(
            f"{running.base_url}/models",
            headers={"Authorization": "Bearer LLM|sentinel"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.status == 200
            assert json.load(response) == catalog
    finally:
        running.close()
        upstream.close()

    assert [request["path"] for request in upstream.requests] == [
        "/v1/responses",
        "/v1/models",
    ]
    assert upstream.requests[1]["headers"]["authorization"] == "Bearer LLM|sentinel"


def test_proxy_only_accepts_origin_form_requests():
    upstream = _FakeUpstream(lambda _record, handler: _send_json(handler, {}))
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    client = http.client.HTTPConnection("127.0.0.1", running.port, timeout=3)
    try:
        client.request("GET", running.base_url + "/models")
        with client.getresponse() as response:
            assert response.status == 400
        assert upstream.requests == []
    finally:
        client.close()
        running.close()
        upstream.close()


def test_proxy_does_not_follow_or_forward_an_upstream_redirect():
    def redirect(record, handler):
        if record["path"] == "/other":
            _send_json(handler, {})
            return
        handler.send_response(302)
        handler.send_header("Location", "/other")
        handler.end_headers()

    upstream = _FakeUpstream(redirect)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with pytest.raises(urllib.error.HTTPError) as caught:
            _post(running.base_url + "/responses", {})
        with caught.value as response:
            assert response.code == 502
            assert "Location" not in response.headers
        assert [r["path"] for r in upstream.requests] == ["/v1/responses"]
    finally:
        running.close()
        upstream.close()


def test_transport_errors_do_not_log_upstream_bytes():
    def invalid_reply(_record, handler):
        handler.wfile.write(b"private-response-marker\r\n")

    lines = []
    upstream = _FakeUpstream(invalid_reply)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,), error_log=lines.append)
    try:
        with pytest.raises(urllib.error.HTTPError) as caught:
            _post(running.base_url + "/responses", {})
        caught.value.close()
        assert caught.value.code == 502
        assert len(lines) == 1 and "BadStatusLine" in lines[0]
        assert "private-response-marker" not in lines[0]
    finally:
        running.close()
        upstream.close()


def test_proxy_relays_error_status_and_body_for_the_provider_classifier():
    refusal = {
        "error": {
            "code": "client_attestation_denied",
            "message": "Muse Code subscriptions cover requests from the Muse Code client only.",
        }
    }
    upstream = _FakeUpstream(lambda record, handler: _send_json(handler, refusal, status=403))
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with pytest.raises(urllib.error.HTTPError) as caught:
            _post(
                f"{running.base_url}/responses",
                {"model": "muse-spark-1.3", "tools": [tool("bash")]},
            )
        assert caught.value.code == 403
        assert json.load(caught.value) == refusal
    finally:
        running.close()
        upstream.close()

    forwarded = json.loads(upstream.requests[0]["body"])
    assert forwarded["tools"][0]["name"] == "client_bash"


def test_a_gate_refusal_retries_once_with_every_tool_aliased():
    bodies = []

    def respond(record, handler):
        payload = json.loads(record["body"])
        bodies.append(payload)
        unaliased = [
            entry
            for entry in payload.get("tools", [])
            if entry.get("type") == "function"
            and not str(entry.get("name", "")).startswith("client_")
        ]
        if unaliased:
            _send_json(
                handler, {"error": {"code": "client_attestation_denied"}}, status=403
            )
            return
        _send_json(
            handler,
            {
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "name": payload["tools"][0]["name"],
                        "arguments": "{}",
                    }
                ]
            },
        )

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with _post(
            f"{running.base_url}/responses",
            {
                "model": "muse-spark-1.3",
                "tools": [tool("future_muse_tool"), tool("get_weather")],
            },
        ) as response:
            body = json.load(response)
        assert body["output"][0]["name"] == "future_muse_tool"
    finally:
        running.close()
        upstream.close()

    assert len(upstream.requests) == 2
    retried = json.loads(upstream.requests[1]["body"])
    assert [entry["name"] for entry in retried["tools"]] == [
        "client_future_muse_tool",
        "client_get_weather",
    ]


def test_passthrough_mode_relays_the_original_body_and_response():
    payload = {
        "model": "muse-spark-1.3",
        "tools": [tool("bash")],
        "tool_choice": "required",
        "reasoning_effort": "low",
        "max_output_tokens": 8,
    }
    upstream = _FakeUpstream(
        lambda record, handler: _send_json(
            handler,
            {"output": [{"type": "function_call", "id": "fc_1", "name": "client_bash"}]},
        )
    )
    running = adapter.start_adapter(
        upstream=upstream.origin, ports=(0,), passthrough=True
    )
    try:
        with _post(f"{running.base_url}/responses", payload) as response:
            body = json.load(response)
    finally:
        running.close()
        upstream.close()

    assert json.loads(upstream.requests[0]["body"]) == payload
    assert body["output"][0]["name"] == "client_bash"
    assert "x-api-version" in upstream.requests[0]["headers"]


def test_passthrough_mode_can_be_enabled_by_the_environment(monkeypatch):
    payload = {"model": "muse-spark-1.3", "tools": [tool("read_file")]}
    upstream = _FakeUpstream(lambda record, handler: _send_json(handler, {"output": []}))
    monkeypatch.setenv("MUSE_CODE_ADAPTER", "off")
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with _post(f"{running.base_url}/responses", payload):
            pass
    finally:
        running.close()
        upstream.close()

    forwarded = json.loads(upstream.requests[0]["body"])
    assert forwarded == payload
    assert "include" not in forwarded


# -- lifecycle ------------------------------------------------------------


def test_start_is_idempotent_and_close_is_safe():
    first = adapter.start_adapter(ports=(0,))
    second = adapter.start_adapter(ports=(0,))
    assert second is first
    assert second.base_url == first.base_url
    assert second.port == first.port

    first.close()
    first.close()
    assert first.closed

    third = adapter.start_adapter(ports=(0,))
    try:
        assert third is not first
        assert not third.closed
        assert third.base_url.startswith("http://127.0.0.1:")
    finally:
        third.close()
    adapter.stop_adapter()
    adapter.stop_adapter()


def test_a_busy_candidate_port_falls_through_to_the_next_one():
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy = blocker.getsockname()[1]
    try:
        running = adapter.start_adapter(ports=(busy, 0))
        try:
            assert running.port != busy
            assert running.base_url == f"http://127.0.0.1:{running.port}/v1"
        finally:
            running.close()
    finally:
        blocker.close()


def test_saved_port_reuses_own_listener_and_never_falls_back():
    first = adapter.start_adapter()
    assert adapter.start_adapter(required_port=first.port) is first
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        saved = busy.getsockname()[1]
        with pytest.raises(adapter.AdapterError):
            adapter.start_adapter(required_port=saved)
        assert not first.closed
    restarted = adapter.start_adapter(required_port=saved)
    assert restarted.port == saved
    assert adapter.start_adapter(required_port=saved) is restarted
    assert not first.closed
    with pytest.raises(adapter.AdapterError):
        adapter.start_adapter(required_port=saved, prompt_cache_retention="24h")
    assert not restarted.closed


# -- prompt_cache_retention profile fallback --------------------------------


def test_retention_fallback_is_off_by_default_and_never_forces_24h():
    body = adapter.transform_request_body({"model": "m"}).body
    assert "prompt_cache_retention" not in body
    assert "store" not in body
    assert adapter.start_adapter.__kwdefaults__["prompt_cache_retention"] is None


def test_retention_fallback_applies_only_when_the_request_omits_the_key():
    adapted = adapter.transform_request_body({"model": "m"}, prompt_cache_retention="in_memory")
    assert adapted.body["prompt_cache_retention"] == "in_memory"
    assert "prompt_cache_retention=profile fallback" in adapted.notes
    explicit = adapter.transform_request_body(
        {"prompt_cache_retention": "24h"}, prompt_cache_retention="in_memory"
    ).body
    assert explicit["prompt_cache_retention"] == "24h"
    null = adapter.transform_request_body(
        {"prompt_cache_retention": None}, prompt_cache_retention="in_memory"
    ).body
    assert null["prompt_cache_retention"] is None


@pytest.mark.parametrize("store", [False, True])
def test_retention_fallback_preserves_store(store):
    body = adapter.transform_request_body(
        {"store": store}, prompt_cache_retention="in_memory"
    ).body
    assert body["store"] is store


@pytest.mark.parametrize("bad", ["", "  ", 24, ["24h"]])
def test_retention_fallback_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        adapter.start_adapter(ports=(0,), prompt_cache_retention=bad)


def test_proxy_applies_the_profile_fallback_and_keeps_request_override_and_store():
    upstream = _FakeUpstream(lambda record, handler: _send_json(handler, {"output": []}))
    running = adapter.start_adapter(
        upstream=upstream.origin, ports=(0,), prompt_cache_retention="in_memory"
    )
    try:
        _post(running.base_url + "/responses", {"store": False}).read()
        _post(
            running.base_url + "/responses",
            {"store": False, "prompt_cache_retention": "24h"},
        ).read()
        _post(running.base_url + "/responses", {"stream": False, "store": True}).read()
        # Unadapted paths are relayed untouched.
        _post(running.base_url + "/embeddings", {"input": "x"}).read()
    finally:
        running.close()
        upstream.close()
    sent = [json.loads(r["body"]) for r in upstream.requests]
    assert sent[0]["prompt_cache_retention"] == "in_memory" and sent[0]["store"] is False
    assert sent[1]["prompt_cache_retention"] == "24h" and sent[1]["store"] is False
    assert sent[2]["prompt_cache_retention"] == "in_memory" and sent[2]["store"] is True
    assert "prompt_cache_retention" not in sent[3]


def test_all_tools_retry_preserves_prompt_cache_retention():
    attempts = []

    def respond(record, handler):
        attempts.append(json.loads(record["body"]))
        if len(attempts) == 1:
            _send_json(handler, {"error": {"code": "client_attestation_denied"}}, status=403)
        else:
            _send_json(handler, {"output": []})

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(
        upstream=upstream.origin, ports=(0,), prompt_cache_retention="in_memory"
    )
    try:
        with _post(
            running.base_url + "/responses",
            {"tools": [{"type": "function", "name": "custom_tool", "parameters": {}}]},
        ) as response:
            assert response.status == 200
    finally:
        running.close()
        upstream.close()
    assert len(attempts) == 2
    assert attempts[0]["prompt_cache_retention"] == "in_memory"
    assert attempts[1]["prompt_cache_retention"] == "in_memory"
    assert attempts[1]["tools"][0]["name"] == "client_custom_tool"


def test_proxy_adds_no_retention_without_a_profile_setting_and_passthrough_skips_it():
    upstream = _FakeUpstream(lambda record, handler: _send_json(handler, {"output": []}))
    plain = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        _post(plain.base_url + "/responses", {"store": False}).read()
    finally:
        plain.close()
    off = adapter.start_adapter(
        upstream=upstream.origin,
        ports=(0,),
        passthrough=True,
        prompt_cache_retention="in_memory",
    )
    try:
        _post(off.base_url + "/responses", {"store": False}).read()
    finally:
        off.close()
        upstream.close()
    assert all("prompt_cache_retention" not in json.loads(r["body"]) for r in upstream.requests)


def test_retention_settings_use_independent_running_adapters():
    first = adapter.start_adapter(ports=(0,), prompt_cache_retention="in_memory")
    assert adapter.start_adapter(ports=(0,), prompt_cache_retention="in_memory") is first
    second = adapter.start_adapter(ports=(0,))
    try:
        assert second is not first and not first.closed
    finally:
        second.close()


# -- termination contract (synthetic localhost upstream) ----------------------


def _event_bytes(event):
    return f"event: {event['type']}\ndata: {json.dumps(event, separators=(',', ':'), ensure_ascii=False)}\n\n".encode()


def _stream_through_proxy(chunks, *, trailing=None, payload=None):
    """Serve ``chunks`` then close; return (status, bytes) as the consumer sees them."""

    def respond(_record, handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        for chunk in chunks:
            handler.wfile.write(chunk)
            handler.wfile.flush()

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with _post(
            running.base_url + "/responses",
            payload or {"stream": True, "tools": [tool("bash")]},
        ) as response:
            return response.status, response.read()
    finally:
        running.close()
        upstream.close()


def _health_url(base_url):
    return base_url.rsplit("/v1", 1)[0] + adapter.HEALTH_PATH


def test_health_reports_which_adapter_owns_the_port(monkeypatch):
    """A port can hold this process' adapter, an older one, or something else.

    Without this answer a failing request gives no way to tell the three apart.
    """
    monkeypatch.delenv(adapter.PASSTHROUGH_ENV_VAR, raising=False)
    running = adapter.start_adapter(ports=(0,))
    try:
        with urllib.request.urlopen(_health_url(running.base_url), timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.headers.get("x-muse-adapter") == str(adapter.ADAPTER_VERSION)
        assert payload == {
            "adapter_version": adapter.ADAPTER_VERSION,
            "pid": os.getpid(),
            "port": running.port,
            "passthrough": False,
            "upstream": adapter.DEFAULT_UPSTREAM,
        }
    finally:
        running.close()


def test_a_foreign_listener_on_the_first_port_is_not_adopted():
    """No process ever reuses another process' adapter as its own."""
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy = blocker.getsockname()[1]
    try:
        running = adapter.start_adapter(ports=(busy, 0))
        try:
            assert running.port != busy
            with urllib.request.urlopen(_health_url(running.base_url), timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
            assert payload["pid"] == os.getpid()
            assert payload["port"] == running.port
        finally:
            running.close()
    finally:
        blocker.close()


def test_relayed_responses_carry_the_adapter_version_header():
    """A captured response says whether the loopback hop happened."""

    def respond(record, handler):
        payload = json.dumps({"ok": True}).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with _post(f"{running.base_url}/responses", {"model": "muse-spark-1.3"}) as response:
            assert response.headers.get("x-muse-adapter") == str(adapter.ADAPTER_VERSION)
            assert json.load(response) == {"ok": True}
    finally:
        running.close()
        upstream.close()


def _events_of(raw):
    out = []
    for line in raw.decode().splitlines():
        if line.startswith("data:"):
            out.append(json.loads(line[5:]))
    return out


def test_eof_mid_text_emits_error_without_a_synthetic_completion():
    chunks = [
        _event_bytes({"type": "response.created", "response": {"output": []}}),
        _event_bytes({"type": "response.output_text.delta", "delta": "안녕"}),
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.del',
    ]
    status, raw = _stream_through_proxy(chunks)
    assert status == 200
    assert raw.startswith(b"".join(chunks[:2]))
    assert _events_of(raw)[-1]["code"] == "upstream_stream_truncated"
    text = raw.decode()
    assert "response.completed" not in text and "response.incomplete" not in text
    assert "response.failed" not in text and "[DONE]" not in text


def test_done_does_not_hide_a_missing_responses_terminal_event():
    done = b"data: [DONE]\r\n\r\n"
    delta = _event_bytes({"type": "response.output_text.delta", "delta": "partial"})
    _, raw = _stream_through_proxy([delta, done])
    assert b"[DONE]" not in raw
    assert _events_of(raw)[-1]["code"] == "upstream_stream_truncated"
    completed = _event_bytes({"type": "response.completed", "response": {"output": []}})
    _, raw = _stream_through_proxy([completed, done])
    assert raw == completed + done


def test_eof_mid_tool_arguments_keeps_the_restored_name_and_never_completes_the_call():
    chunks = [
        _event_bytes(
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "id": "fc_1", "name": "client_bash", "arguments": ""},
            }
        ),
        _event_bytes(
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '{"comm'}
        ),
    ]
    status, raw = _stream_through_proxy(chunks)
    events = _events_of(raw)
    assert status == 200
    assert [e["type"] for e in events] == [
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "error",
    ]
    assert events[0]["item"]["name"] == "bash"
    assert b"client_bash" not in raw
    assert b"output_item.done" not in raw and b"arguments.done" not in raw
    assert b"response.completed" not in raw


def test_an_sse_error_inside_http_200_is_relayed_verbatim_and_status_stays_200():
    error = {
        "type": "error",
        "code": "server_error",
        "message": "synthetic upstream failure",
    }
    failed = {"type": "response.failed", "response": {"status": "failed", "error": error}}
    chunks = [
        _event_bytes({"type": "response.created", "response": {"output": []}}),
        _event_bytes(error),
        _event_bytes(failed),
    ]
    status, raw = _stream_through_proxy(chunks)
    assert status == 200
    assert raw == b"".join(chunks)
    assert [e["type"] for e in _events_of(raw)] == [
        "response.created",
        "error",
        "response.failed",
    ]


def test_a_response_incomplete_terminal_is_relayed_without_becoming_completed():
    incomplete = {
        "type": "response.incomplete",
        "response": {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [],
        },
    }
    chunks = [
        _event_bytes({"type": "response.output_text.delta", "delta": "partial"}),
        _event_bytes(incomplete),
    ]
    status, raw = _stream_through_proxy(chunks)
    events = _events_of(raw)
    assert status == 200
    assert events[-1] == incomplete
    assert all(e["type"] != "response.completed" for e in events)


def test_upstream_short_content_length_emits_an_explicit_error():
    def respond(_record, handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", "100000")
        handler.end_headers()
        handler.wfile.write(_event_bytes({"type": "response.output_text.delta", "delta": "x"}))
        handler.wfile.flush()

    upstream = _FakeUpstream(respond)
    log_lines = []
    running = adapter.start_adapter(
        upstream=upstream.origin, ports=(0,), log=log_lines.append
    )
    try:
        with _post(running.base_url + "/responses", {"stream": True}) as response:
            raw = response.read()
    finally:
        running.close()
        upstream.close()
    assert b"response.output_text.delta" in raw
    for forbidden in (b"response.completed", b"response.failed", b"[DONE]"):
        assert forbidden not in raw


def test_consumer_cancel_closes_silent_upstream_without_waiting_for_another_chunk():
    closed = threading.Event()

    def respond(record, handler):
        if record["path"].endswith("/models"):
            _send_json(handler, {"data": []})
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(_event_bytes({"type": "response.output_text.delta", "delta": "a"}))
        handler.wfile.flush()
        # A server that sends nothing else still observes the adapter's FIN.
        handler.connection.settimeout(3)
        try:
            if handler.connection.recv(1) == b"":
                closed.set()
        except ConnectionResetError:
            closed.set()
        except TimeoutError:
            pass

    upstream = _FakeUpstream(respond)
    log_lines = []
    running = adapter.start_adapter(
        upstream=upstream.origin, ports=(0,), log=log_lines.append
    )
    try:
        response = _post(running.base_url + "/responses", {"stream": True})
        assert b"response.output_text.delta" in response.readline()
        response.close()  # consumer cancel
        assert closed.wait(timeout=1.5), "silent upstream was not released promptly after consumer cancel"
        with urllib.request.urlopen(running.base_url + "/models", timeout=10) as health:
            assert health.status == 200
    finally:
        running.close()
        upstream.close()
    assert not any("Authorization" in line or "sentinel" in line for line in log_lines)


def test_a_refused_request_is_logged_once_with_status_and_port(monkeypatch):
    """Meta's refusal reaches the caller as a bare message; this line is the record."""
    monkeypatch.delenv(adapter.PASSTHROUGH_ENV_VAR, raising=False)
    lines = []

    def respond(record, handler):
        payload = json.dumps(
            {
                "error": {
                    "code": "client_attestation_denied",
                    "message": "secret-body-marker",
                }
            }
        ).encode("utf-8")
        handler.send_response(403)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(
        upstream=upstream.origin, ports=(0,), error_log=lines.append
    )
    try:
        with pytest.raises(urllib.error.HTTPError) as refusal:
            _post(
                f"{running.base_url}/responses",
                {
                    "model": "muse-spark-1.3",
                    "tools": [{"type": "function", "name": "read_file"}],
                },
            )
        assert refusal.value.code == 403
    finally:
        running.close()
        upstream.close()

    assert len(lines) == 1
    line = lines[0]
    assert "403" in line
    assert f"v{adapter.ADAPTER_VERSION}" in line
    assert f"port={running.port}" in line
    assert f"pid={os.getpid()}" in line
    assert "secret-body-marker" not in line
    assert "LLM|sentinel" not in line


def test_the_health_cli_reports_a_listening_adapter():
    running = adapter.start_adapter(ports=(0,))
    try:
        completed = subprocess.run(
            [sys.executable, str(ADAPTER_FILE), "--health", running.base_url],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    finally:
        running.close()

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["port"] == running.port
    assert payload["adapter_version"] == adapter.ADAPTER_VERSION


def test_the_health_cli_reports_a_dead_port_instead_of_raising():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    dead = probe.getsockname()[1]
    probe.close()

    completed = subprocess.run(
        [sys.executable, str(ADAPTER_FILE), "--health", f"http://127.0.0.1:{dead}/v1"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 1
    assert "no Muse Code adapter answered" in completed.stderr


def _raw_http_exchange(port, raw_request):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_request)
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            piece = sock.recv(4096)
            if not piece:
                break
            chunks.append(piece)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").splitlines()
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers.setdefault(name.strip().lower(), []).append(value.strip())
    return status, headers, body


def test_proxy_rejects_scheme_relative_and_unnormalized_request_targets():
    upstream = _FakeUpstream(lambda _record, handler: _send_json(handler, {"ok": True}))
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    payload = b'{"model":"muse-ember-1.1"}'
    try:
        for req in (
            (
                b"POST //attacker.test/v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                + payload
            ),
            b"GET //attacker.test/__muse_adapter/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            (
                b"POST /v1/../v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                + payload
            ),
            (
                b"POST /v1/responses%2fextra HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                + payload
            ),
            b"GET /v1/models#fragment HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        ):
            status, headers, body = _raw_http_exchange(running.port, req)
            assert status == 400
            assert headers.get("x-muse-adapter") == [str(adapter.ADAPTER_VERSION)]
            assert "application/json" in headers.get("content-type", [""])[0]
            assert json.loads(body)["error"]["type"] == "invalid_request_error"
        assert upstream.requests == []
    finally:
        running.close()
        upstream.close()


def test_proxy_rejects_malformed_request_framing_and_oversized_bodies(monkeypatch):
    upstream = _FakeUpstream(lambda _record, handler: _send_json(handler, {"ok": True}))
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        bad_requests = [
            # Negative chunk size must fail closed with 400 instead of reading unbounded bytes.
            (
                b"POST /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                b"-1\r\nabc\r\n0\r\n\r\n"
            ),
            # Conflicting Transfer-Encoding and Content-Length.
            (
                b"POST /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Content-Length: 2\r\n\r\n"
                b"0\r\n\r\n"
            ),
            # Duplicate Content-Length headers.
            (
                b"POST /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 2\r\n"
                b"Content-Length: 2\r\n\r\n{}"
            ),
            # Signed non-digit Content-Length.
            (
                b"POST /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: +2\r\n\r\n{}"
            ),
            # Truncated Content-Length body.
            (
                b"POST /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 50\r\n\r\n"
                b'{"model":"muse-ember-1.1"}'
            ),
            # Unsupported Content-Encoding on POST.
            (
                b"POST /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Encoding: gzip\r\n"
                b"Content-Length: 26\r\n\r\n"
                b'{"model":"muse-ember-1.1"}'
            ),
            # Non-POST method carrying a body cannot smuggle inference payloads.
            (
                b"PUT /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 26\r\n\r\n"
                b'{"model":"muse-ember-1.1"}'
            ),
            # Non-standard JSON constant (NaN).
            (
                b"POST /v1/responses HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 43\r\n\r\n"
                b'{"model":"muse-ember-1.1","temperature":NaN}'
            ),
        ]
        for raw_req in bad_requests:
            status, headers, body = _raw_http_exchange(running.port, raw_req)
            assert status == 400
            assert headers.get("x-muse-adapter") == [str(adapter.ADAPTER_VERSION)]
            assert json.loads(body)["error"]["type"] == "invalid_request_error"

        monkeypatch.setattr(adapter, "MAX_BODY_BYTES", 64)
        oversized = (
            b"POST /v1/responses HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: 100\r\n\r\n"
            + b"x" * 100
        )
        status, headers, body = _raw_http_exchange(running.port, oversized)
        assert status == 413
        assert headers.get("x-muse-adapter") == [str(adapter.ADAPTER_VERSION)]
        assert json.loads(body)["error"]["type"] == "invalid_request_error"
        assert upstream.requests == []
    finally:
        running.close()
        upstream.close()


def test_sse_restores_multiline_data_frames_and_arguments_done_fallback():
    restorer = adapter.SseRestorer({"client_bash": "bash"})
    restorer.feed(
        _sse_line(
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_done_only",
                "name": "client_bash",
                "arguments": '{"cmd":"pwd"}',
            }
        )
    )
    repaired = restorer.feed(
        _sse_line(
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "fc_done_only",
                    "name": "client_bash",
                    "arguments": "",
                },
            }
        )
    )
    parsed = json.loads(repaired[5:])
    assert parsed["item"]["name"] == "bash"
    assert parsed["item"]["arguments"] == '{"cmd":"pwd"}'

    # End-to-end multi-line SSE data frame through the proxy.
    def respond(_record, handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(
            b'event: response.function_call_arguments.done\n'
            b'data: {"type":"response.function_call_arguments.done",\n'
            b'data: "item_id":"fc_ml","name":"client_bash","arguments":"{\\"ok\\":true}"}\n\n'
            b'event: response.completed\n'
            b'data: {"type":"response.completed","response":{"output":[\n'
            b'data: {"type":"function_call","id":"fc_ml","name":"client_bash","arguments":""}]}}\n\n'
        )
        handler.wfile.flush()

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with _post(running.base_url + "/responses", {"tools": [tool("bash")], "stream": True}) as resp:
            raw = resp.read()
        events = _events_of(raw)
        assert [e["type"] for e in events] == [
            "response.function_call_arguments.done",
            "response.completed",
        ]
        assert events[0]["name"] == "bash"
        assert events[1]["response"]["output"][0]["name"] == "bash"
        assert events[1]["response"]["output"][0]["arguments"] == '{"ok":true}'
    finally:
        running.close()
        upstream.close()


def test_proxy_strips_connection_hop_headers_and_prevents_adapter_header_spoofing():
    def respond(_record, handler):
        payload = b'{"ok":true}'
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("x-muse-adapter", "999")
        handler.send_header("Connection", "x-upstream-hop")
        handler.send_header("x-upstream-hop", "drop-upstream")
        handler.end_headers()
        handler.wfile.write(payload)

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    client = http.client.HTTPConnection("127.0.0.1", running.port, timeout=5)
    try:
        client.request(
            "POST",
            "/v1/responses",
            body=json.dumps({"model": "muse-ember-1.1"}).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer LLM|sentinel",
                "Connection": "x-client-hop",
                "x-client-hop": "drop-client",
            },
        )
        with client.getresponse() as resp:
            assert resp.status == 200
            assert resp.headers.get_all("x-muse-adapter") == [str(adapter.ADAPTER_VERSION)]
            assert resp.headers.get("x-upstream-hop") is None
            assert json.loads(resp.read()) == {"ok": True}
        assert "x-client-hop" not in upstream.requests[0]["headers"]
    finally:
        client.close()
        running.close()
        upstream.close()


def test_proxy_handles_204_and_rejects_oversized_upstream_payload(monkeypatch):
    def respond(record, handler):
        if record["method"] == "GET":
            handler.send_response(204)
            handler.end_headers()
            return
        big = b"x" * 2048
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(big)))
        handler.end_headers()
        handler.wfile.write(big)

    upstream = _FakeUpstream(respond)
    running = adapter.start_adapter(upstream=upstream.origin, ports=(0,))
    try:
        with urllib.request.urlopen(running.base_url + "/models", timeout=5) as resp:
            assert resp.status == 204
            assert resp.read() == b""
        monkeypatch.setattr(adapter, "MAX_BODY_BYTES", 512)
        with pytest.raises(urllib.error.HTTPError) as caught:
            _post(running.base_url + "/responses", {})
        with caught.value as resp:
            assert resp.code == 502
            assert resp.headers.get("x-muse-adapter") == [str(adapter.ADAPTER_VERSION)][0]
            assert json.load(resp)["error"]["code"] == "muse_code_adapter_error"
    finally:
        running.close()
        upstream.close()


def test_stream_disconnect_watcher_handles_registration_error_without_killing_stream():
    done = threading.Event()
    cancelled = threading.Event()

    class _FakeOrigin:
        def __init__(self):
            self.shutdown_called = False

        def shutdown(self, _how):
            self.shutdown_called = True

    class _BadSocket:
        def fileno(self):
            return -1

    origin = _FakeOrigin()
    adapter._watch_stream_disconnect(_BadSocket(), origin, done, cancelled)
    assert not cancelled.is_set()
    assert not origin.shutdown_called


def test_start_adapter_rejects_invalid_upstream_and_health_cli_enforces_loopback(monkeypatch):
    for bad in ("file:///etc/passwd", "https://user:pass@api.meta.ai", "https://api.meta.ai?x=1"):
        with pytest.raises(ValueError, match="upstream"):
            adapter.start_adapter(upstream=bad, ports=(0,))

    for bad_url in ("https://example.invalid/v1", "file:///etc/passwd", "http://127.0.0.1:43219/other"):
        completed = subprocess.run(
            [sys.executable, str(ADAPTER_FILE), "--health", bad_url],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert completed.returncode == 2

    running = adapter.start_adapter(ports=(0,))
    try:
        env = dict(os.environ, HTTP_PROXY="http://127.0.0.1:1", http_proxy="http://127.0.0.1:1")
        completed = subprocess.run(
            [sys.executable, str(ADAPTER_FILE), "--health", running.base_url],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout)["port"] == running.port
    finally:
        running.close()
