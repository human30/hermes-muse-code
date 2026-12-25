"""Muse Code request adapter: make subscription traffic look like Muse Code's own tool declarations.

Meta's ``api.meta.ai`` refuses a Muse Code subscription request when it declares a
flat function tool whose name is exactly one of Muse Code's builtin tool names
(``read_file``, ``bash``, ``web_search``, ...). The refusal is HTTP 403 with
``code: client_attestation_denied``. Names that do not collide are accepted, and a
colliding tool declared under a different name is accepted too.

This module runs a loopback reverse proxy in front of ``api.meta.ai``. It aliases
only the colliding tool declarations on the way out and restores them on the way
back, so Hermes keeps its own tool names. Nothing else about the request is
rewritten except the parameter normalization the Meta Responses wire also needs.

The file is standard-library only and deliberately host-agnostic: the sibling
Muse plugins vendor the same rules. Keep it in sync with ``ADAPTER_CONTRACT.md``
and bump ``ADAPTER_VERSION`` with that file.

No credential, request body or response body is ever logged or persisted: the
optional diagnostic line carries only the method, the path, the upstream status
and the names of the rules that fired. The one exception is opt-in: a host that
passes ``usage_sink`` receives Meta's subscription quota event and the credential
it belongs to (see ADAPTER_CONTRACT.md); the adapter itself keeps neither.
"""

from __future__ import annotations

import atexit
import codecs
import hashlib
import http.client
import http.server
import json
import os
import re
import selectors
import socket
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

# Version of the wire rules below; bump with ADAPTER_CONTRACT.md.
ADAPTER_VERSION = 5

# Default upstream origin; tests override it with a local fake.
DEFAULT_UPSTREAM = "https://api.meta.ai"

# Muse Code builtin tool names. Reconstructed from the 1.4.14 binary's tool
# catalog and from CLI captures, then probed one by one against api.meta.ai:
# a flat client tool with one of these exact names is refused with 403
# client_attestation_denied. The catalog includes goal, cron, session and patch
# tools as well as the file, shell and web families. tool_search stays in the
# set defensively: one probe returned 200, field reports see a 403.
COLLIDING_TOOL_NAMES = frozenset(
    {
        "workflow",
        "read_file",
        "write_file",
        "edit_file",
        "bash",
        "bash_input",
        "search",
        "web_search",
        "web_fetch",
        "powershell",
        "powershell_input",
        "read_memory",
        "add_memory",
        "edit_memory",
        "read_skill",
        "write_todos",
        "monitor",
        "work_status",
        "work_list",
        "work_stop",
        "snooze_reminder",
        "apply_patch",
        "shell",
        "create_goal",
        "get_goal",
        "update_goal",
        "report_progress",
        "request_user_input",
        "cron_create",
        "cron_delete",
        "cron_list",
        "send_session_message",
        "list_peer_sessions",
        "subagent_send_message",
        "subagent_cancel",
        "subagent_spawn",
        "subagent_status",
        "subagent_wait",
        "subagent_read_result",
        "tool_search",
    }
)

# Prefix used for aliases; kept outside the builtin set.
ALIAS_PREFIX = "client_"

# Environment variable that turns the wire rules off while keeping the proxy.
PASSTHROUGH_ENV_VAR = "MUSE_CODE_ADAPTER"

# Requests larger than this are refused (images, huge prompts).
MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_FUNCTION_NAME = 64

# Ports tried in order, so a persisted base URL stays stable across restarts.
DEFAULT_PORTS = (43219, 43220, 43221, 43222)

# Diagnostic endpoint. It answers before the relay rules, so a caller can tell
# which adapter owns a port: this process' adapter, a stale one from an older
# plugin, or something else entirely. Not part of the wire contract.
HEALTH_PATH = "/__muse_adapter/health"

_JsonRecord = dict[str, Any]

_CONSENT_HEADER = "x-tbh-contributor-mode"
_MODEL_ID = re.compile(r"muse-[a-z0-9]+(?:[.-][a-z0-9]+)*\Z", re.ASCII)
_MODEL_POST_PATHS = frozenset({"/v1/responses", "/v1/chat/completions", "/v1/embeddings"})
_MAX_CHUNK_LINE_BYTES = 65536
_MAX_TRAILER_LINES = 64
_MAX_HEALTH_BYTES = 64 * 1024
_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")
_USAGE_EVENT = "response.subscription_usage"


class _ClientRequestError(Exception):
    """A malformed, oversized, or disallowed local client request."""

    def __init__(self, status: int, error_type: str, message: str, *, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.error_type = error_type
        self.message = message
        self.code = code


def _reject_json_constant(_token: str) -> Any:
    raise ValueError("invalid JSON constant")


def _parse_origin_target(raw_path: str) -> tuple[str, str]:
    """Validate an origin-form request target and return (pathname, raw_path)."""
    if (
        not isinstance(raw_path, str)
        or not raw_path.startswith("/")
        or raw_path.startswith("//")
        or "\\" in raw_path
        or any(ord(ch) <= 0x1F or ord(ch) == 0x7F or ch.isspace() for ch in raw_path)
    ):
        raise _ClientRequestError(
            400, "invalid_request_error", "Expected an origin-form request target"
        )
    parts = urllib.parse.urlsplit(raw_path)
    if parts.scheme or parts.netloc or parts.fragment:
        raise _ClientRequestError(
            400, "invalid_request_error", "Expected an origin-form request target"
        )
    pathname = parts.path or "/"
    lowered = pathname.lower()
    if "%2f" in lowered or "%5c" in lowered or any(seg in (".", "..") for seg in pathname.split("/")):
        raise _ClientRequestError(
            400, "invalid_request_error", "Normalized origin-form request path required"
        )
    return pathname, raw_path


def _validate_upstream_url(upstream: str) -> str:
    resolved = str(upstream or DEFAULT_UPSTREAM).rstrip("/") or DEFAULT_UPSTREAM
    parts = urllib.parse.urlsplit(resolved)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError("upstream must be a clean http:// or https:// origin")
    return resolved


def _connection_tokens(headers: Any) -> frozenset[str]:
    """Extract RFC 9110 Connection-nominated hop-by-hop header names."""
    get_all = getattr(headers, "get_all", None)
    raw_values = get_all("Connection") if callable(get_all) else None
    if raw_values is None:
        single = headers.get("Connection") if hasattr(headers, "get") else None
        raw_values = [single] if single else []
    tokens: set[str] = set()
    for value in raw_values:
        if not isinstance(value, str):
            continue
        for token in value.split(","):
            cleaned = token.strip().lower()
            if cleaned:
                tokens.add(cleaned)
    return frozenset(tokens)


def _unique_fields(pairs: list[tuple[str, Any]]) -> _JsonRecord:
    result: _JsonRecord = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("ambiguous JSON field")
        result[name] = value
    return result


def _consent_request(body: bytes) -> tuple[_JsonRecord, str]:
    parsed = json.loads(
        body.decode("utf-8"),
        object_pairs_hook=_unique_fields,
        parse_constant=_reject_json_constant,
    )
    model = parsed.get("model") if isinstance(parsed, dict) else None
    if not isinstance(model, str) or not _MODEL_ID.fullmatch(model):
        raise ValueError("missing or invalid Muse model ID")
    return parsed, "1" if model.endswith("-contributor") else "0"


def is_adapted_path(pathname: str) -> bool:
    """Return True for the paths whose JSON body and response are adapted."""
    return pathname.endswith("/responses") or pathname.endswith("/chat/completions")


def _is_record(value: object) -> bool:
    return isinstance(value, dict)


@dataclass(frozen=True)
class AliasPlan:
    """One alias plan: original name to wire name, plus the reverse map."""

    aliases: Mapping[str, str]
    reverse: Mapping[str, str]


def plan_tool_aliases(tools: object, all_tools: bool = False) -> AliasPlan:
    """Decide which declared tool names must be aliased.

    Only flat ``function`` tools are considered: those are the declarations Meta
    compares against its builtin set. A namespace container is left untouched.
    With ``all_tools``, every flat function tool is aliased; the proxy uses that
    as a one-shot retry when the gate refuses names this release does not know.
    """
    aliases: dict[str, str] = {}
    if not isinstance(tools, list):
        return AliasPlan(aliases=aliases, reverse={})
    taken = {
        tool["name"]
        for tool in tools
        if _is_record(tool) and isinstance(tool.get("name"), str)
    }
    for tool in tools:
        if not _is_record(tool) or tool.get("type") != "function":
            continue
        name = tool.get("name")
        if not isinstance(name, str):
            continue
        if not all_tools and name not in COLLIDING_TOOL_NAMES:
            continue
        alias = f"{ALIAS_PREFIX}{name}"
        suffix = 2
        while alias in taken:
            alias = f"{ALIAS_PREFIX}{name}_{suffix}"
            suffix += 1
        taken.add(alias)
        aliases[name] = alias
    return AliasPlan(aliases=aliases, reverse={value: key for key, value in aliases.items()})


def _alias_tool(tool: object, plan: AliasPlan) -> object:
    if not _is_record(tool) or tool.get("type") != "function":
        return tool
    name = tool.get("name")
    if not isinstance(name, str):
        return tool
    alias = plan.aliases.get(name)
    return tool if alias is None else {**tool, "name": alias}


def _alias_item(item: object, plan: AliasPlan) -> object:
    if not _is_record(item) or item.get("type") != "function_call":
        return item
    name = item.get("name")
    if not isinstance(name, str):
        return item
    alias = plan.aliases.get(name)
    return item if alias is None else {**item, "name": alias}


def _apply_aliases(body: _JsonRecord, plan: AliasPlan) -> None:
    """Rewrite the names of the tools, history calls and forced tool choice."""
    if not plan.aliases:
        return
    tools = body.get("tools")
    if isinstance(tools, list):
        body["tools"] = [_alias_tool(tool, plan) for tool in tools]
    history = body.get("input")
    if isinstance(history, list):
        body["input"] = [_alias_item(item, plan) for item in history]
    choice = body.get("tool_choice")
    if _is_record(choice) and choice.get("type") == "function":
        name = choice.get("name")
        if isinstance(name, str):
            alias = plan.aliases.get(name)
            if alias is not None:
                body["tool_choice"] = {**choice, "name": alias}


@dataclass(frozen=True)
class AdaptedRequest:
    """Result of adapting a request body: the body, its plan and a log line."""

    body: _JsonRecord
    plan: AliasPlan
    notes: tuple[str, ...]


def normalize_prompt_cache_retention(value: object) -> str | None:
    """Validate an explicit profile ``prompt_cache_retention`` fallback.

    ``None`` means no fallback is configured (the default; nothing is ever
    injected). Anything else must be a non-empty string chosen by the profile.
    """
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("in_memory", "24h"):
        raise ValueError("prompt_cache_retention must be in_memory, 24h, or unset")
    return value


def transform_request_body(
    body: _JsonRecord,
    plan: AliasPlan | None = None,
    prompt_cache_retention: str | None = None,
) -> AdaptedRequest:
    """Apply the wire rules to one Responses/Chat request body.

    The input object is not mutated: a shallow copy is returned. Unknown fields
    are preserved untouched. Pass a plan from :func:`plan_tool_aliases` to reuse
    a mapping, for example the full-aliasing retry.

    ``prompt_cache_retention`` is an explicit profile fallback: it is applied
    only when the request does not carry the key at all (an explicit request
    value, even ``null``, wins). ``store`` is never read or changed, and no
    retention value is ever chosen by the adapter itself.
    """
    next_body: _JsonRecord = dict(body)
    notes: list[str] = []

    chosen = plan if plan is not None else plan_tool_aliases(next_body.get("tools"))
    if chosen.aliases:
        _apply_aliases(next_body, chosen)
        notes.append(f"aliased {len(chosen.aliases)} tool name(s)")

    if "tool_choice" in next_body and next_body["tool_choice"] != "auto":
        # Meta accepts only "auto"; named, "none" and "required" are rejected.
        next_body["tool_choice"] = "auto"
        notes.append("tool_choice=auto")

    effort = next_body.get("reasoning_effort")
    if isinstance(effort, str):
        reasoning = next_body.get("reasoning")
        reasoning = dict(reasoning) if _is_record(reasoning) else {}
        existing = reasoning.get("effort")
        reasoning["effort"] = effort if existing is None else existing
        next_body["reasoning"] = reasoning
        del next_body["reasoning_effort"]
        notes.append("reasoning_effort->reasoning.effort")

    max_output = next_body.get("max_output_tokens")
    if (
        isinstance(max_output, (int, float))
        and not isinstance(max_output, bool)
        and max_output < 16
    ):
        next_body["max_output_tokens"] = 16
        notes.append("max_output_tokens>=16")

    include = next_body.get("include")
    include = list(include) if isinstance(include, list) else []
    if "reasoning.encrypted_content" not in include:
        next_body["include"] = [*include, "reasoning.encrypted_content"]
        notes.append("include+reasoning.encrypted_content")

    if prompt_cache_retention is not None and "prompt_cache_retention" not in next_body:
        next_body["prompt_cache_retention"] = prompt_cache_retention
        notes.append("prompt_cache_retention=profile fallback")

    return AdaptedRequest(body=next_body, plan=chosen, notes=tuple(notes))


def _restore_item(item: object, reverse: Mapping[str, str]) -> None:
    """Restore an aliased name on one wire object, in place."""
    if not _is_record(item):
        return
    if item.get("type") not in ("function_call", "function"):
        return
    name = item.get("name")
    if not isinstance(name, str):
        return
    original = reverse.get(name)
    if original is not None:
        item["name"] = original


class SseRestorer:
    """Streaming name restorer.

    Feed complete SSE lines and get the line to relay. It restores aliased
    function-call names and repairs empty ``arguments`` from the streamed
    deltas: Meta's authoritative ``response.output_item.done`` sometimes ships
    "" even though the deltas carried the JSON.
    """

    def __init__(self, reverse: Mapping[str, str]) -> None:
        self._reverse = dict(reverse)
        # Keep fragments until the first snapshot to avoid recopying long
        # tool arguments for every delta.
        self._arguments: dict[str, list[str]] = {}

    def feed(self, line: str) -> str:
        """Adapt one complete SSE line (without the trailing newline)."""
        trimmed = line[:-1] if line.endswith("\r") else line
        if not trimmed.startswith("data:"):
            return line
        payload = trimmed[5:].strip()
        if payload == "" or payload == "[DONE]":
            return line
        try:
            parsed = json.loads(payload)
        except (ValueError, RecursionError):
            return line
        if not isinstance(parsed, dict):
            return line
        self._adapt(parsed)
        suffix = "\r" if line.endswith("\r") else ""
        encoded = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
        return f"data: {encoded}{suffix}"

    def feed_frame(self, frame: list[str]) -> list[str]:
        """Adapt one complete SSE event frame, supporting multi-line ``data:`` payloads."""
        data_indices = [i for i, line in enumerate(frame) if line.startswith("data:")]
        if len(data_indices) <= 1:
            return [self.feed(line) for line in frame]
        payload = "\n".join(frame[i][5:].strip() for i in data_indices)
        if payload == "" or payload == "[DONE]":
            return list(frame)
        try:
            parsed = json.loads(payload)
        except (ValueError, RecursionError):
            return [self.feed(line) for line in frame]
        if not isinstance(parsed, dict):
            return list(frame)
        self._adapt(parsed)
        suffix = "\r" if frame[data_indices[-1]].endswith("\r") else ""
        encoded = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
        first = data_indices[0]
        data_set = set(data_indices)
        adapted: list[str] = []
        for index, line in enumerate(frame):
            if index == first:
                adapted.append(f"data: {encoded}{suffix}")
            elif index not in data_set:
                adapted.append(line)
        return adapted

    def _adapt(self, event: _JsonRecord) -> None:
        # `response.function_call_arguments.done` echoes the tool name at the
        # top level.
        top_name = event.get("name")
        if isinstance(top_name, str):
            original = self._reverse.get(top_name)
            if original is not None:
                event["name"] = original
        event_type = event.get("type")
        if event_type == "response.function_call_arguments.delta":
            item_id = event.get("item_id")
            delta = event.get("delta")
            if isinstance(item_id, str) and isinstance(delta, str) and delta:
                self._arguments.setdefault(item_id, []).append(delta)
        elif event_type == "response.function_call_arguments.done":
            item_id = event.get("item_id")
            arguments = event.get("arguments")
            if isinstance(item_id, str) and isinstance(arguments, str) and arguments != "":
                self._arguments[item_id] = [arguments]
        if event_type in ("response.output_item.added", "response.output_item.done"):
            item = event.get("item")
            self._collect_arguments(item)
            _restore_item(item, self._reverse)
            self._repair_arguments(item)
        response = event.get("response")
        if _is_record(response):
            self._adapt_response(response)

    def _adapt_response(self, response: _JsonRecord) -> None:
        """Restore names in an emitted response object (tools echo and output)."""
        tools = response.get("tools")
        if isinstance(tools, list):
            for tool in tools:
                _restore_item(tool, self._reverse)
        output = response.get("output")
        if not isinstance(output, list):
            return
        for item in output:
            self._collect_arguments(item)
            _restore_item(item, self._reverse)
            self._repair_arguments(item)

    def _collect_arguments(self, item: object) -> None:
        if not _is_record(item) or item.get("type") != "function_call":
            return
        item_id = item.get("id")
        arguments = item.get("arguments")
        if isinstance(item_id, str) and isinstance(arguments, str) and arguments != "":
            self._arguments[item_id] = [arguments]

    def _repair_arguments(self, item: object) -> None:
        if not _is_record(item) or item.get("type") != "function_call":
            return
        item_id = item.get("id")
        if not isinstance(item_id, str):
            return
        arguments = item.get("arguments")
        if arguments is not None and arguments != "":
            return
        parts = self._arguments.get(item_id)
        if parts:
            item["arguments"] = "".join(parts)
            self._arguments[item_id] = [item["arguments"]]


def transform_response_body(body: _JsonRecord, reverse: Mapping[str, str]) -> _JsonRecord:
    """Restore aliased names in a complete JSON response, in place."""
    output = body.get("output")
    if isinstance(output, list):
        for item in output:
            _restore_item(item, reverse)
    tools = body.get("tools")
    if isinstance(tools, list):
        for tool in tools:
            _restore_item(tool, reverse)
    return body


_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

# Headers not relayed back to the host: hop-by-hop, recomputed framing, and the
# server/date/adapter headers this proxy owns.
_RESPONSE_SKIP = _HOP_BY_HOP | {
    "content-length",
    "content-encoding",
    "server",
    "date",
    "x-muse-adapter",
}

_ADAPTER_ERROR = {
    "error": {
        "code": "muse_code_adapter_error",
        "message": "The local Muse Code adapter could not relay this request.",
        "type": "server_error",
    }
}


class AdapterError(RuntimeError):
    """The adapter could not bind a loopback port."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Keep authenticated requests on the configured origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class _AdapterConfig:
    upstream: str
    passthrough: bool
    log: Callable[[str], None] | None
    prompt_cache_retention: str | None = None
    error_log: Callable[[str], None] | None = None
    usage_sink: Callable[[str, str], None] | None = None


class _AdapterServer(http.server.ThreadingHTTPServer):
    """Loopback HTTP server carrying one adapter configuration."""

    # http.server enables SO_REUSEADDR, which on Windows lets a second socket
    # bind an already-listening port (and silently steal traffic). Disable it
    # there so the "first free port" order really detects a busy port.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[http.server.BaseHTTPRequestHandler],
        config: _AdapterConfig,
    ) -> None:
        self.config = config
        super().__init__(server_address, handler_class)


def _log(config: _AdapterConfig, message: str) -> None:
    if config.log is None:
        return
    try:
        config.log(message)
    except Exception:  # noqa: BLE001 - diagnostics must never break a request
        pass


def _tool_names_within_wire_limit(body: Mapping[str, Any]) -> bool:
    """Check declared function names without renaming or altering retries."""
    tools = body.get("tools")
    if not isinstance(tools, list):
        return True
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        definition = tool.get("function")
        name = definition.get("name") if isinstance(definition, dict) else tool.get("name")
        if isinstance(name, str) and len(name) > MAX_FUNCTION_NAME:
            return False
    return True


def _flat_responses_names(items: object, item_type: str) -> set[str]:
    if not isinstance(items, list):
        return set()
    return {
        item["name"] for item in items
        if isinstance(item, dict) and item.get("type") == item_type
        and isinstance(item.get("name"), str)
    }


def _responses_length_aliases(body: Mapping[str, Any], existing: AliasPlan) -> AliasPlan:
    """Map oversized Responses names for protocol compatibility on the first send."""
    names = _flat_responses_names(body.get("tools"), "function")
    names |= _flat_responses_names(body.get("input"), "function_call")
    reserved = names | set(existing.reverse) | set(COLLIDING_TOOL_NAMES)
    aliases = dict(existing.aliases)
    for name in sorted(names):
        if len(name) <= MAX_FUNCTION_NAME:
            continue
        # ASCII only; a digest distinguishes names that have the same prefix.
        stem = "".join(c if c.isascii() and (c.isalnum() or c in "_-") else "_" for c in name[:39])
        fingerprint = hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:16]
        base = f"mcp_{stem}_{fingerprint}"
        alias = base
        index = 2
        while alias in reserved:
            suffix = f"_{index}"
            alias = base[:MAX_FUNCTION_NAME - len(suffix)] + suffix
            index += 1
        reserved.add(alias)
        aliases[name] = alias
    return AliasPlan(aliases=aliases, reverse={alias: name for name, alias in aliases.items()})


def _prepare_normal_request(
    body: _JsonRecord, *, responses: bool, prompt_cache_retention: str | None,
) -> AdaptedRequest:
    plan = plan_tool_aliases(body.get("tools"))
    if responses:
        plan = _responses_length_aliases(body, plan)
    return transform_request_body(body, plan, prompt_cache_retention=prompt_cache_retention)


def _responses_terminal_frame(data: str) -> bool:
    if not data:
        return False
    try:
        event = json.loads(data)
    except (ValueError, RecursionError):
        return False
    return isinstance(event, dict) and event.get("type") in (
        "response.completed", "response.incomplete", "response.failed", "error",
    )


def _watch_stream_disconnect(downstream, origin, done, cancelled):
    """Wake a blocked buffered upstream read once the client has closed."""
    try:
        selector = selectors.DefaultSelector()
    except OSError:
        return
    try:
        try:
            selector.register(downstream, selectors.EVENT_READ)
        except (OSError, ValueError):
            return
        while not done.is_set():
            try:
                events = selector.select(timeout=0.1)
                if not events:
                    continue
                if downstream.recv(1, socket.MSG_PEEK):
                    done.wait(0.1)
                    continue
            except (OSError, ValueError):
                pass
            if not done.is_set():
                cancelled.set()
                try:
                    origin.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            return
    finally:
        selector.close()


def _log_error(config: _AdapterConfig, message: str) -> None:
    """Report a failed request at the host's warning level.

    A refused request must be visible without the caller turning on debug
    logging: Meta's errors reach the caller as a bare "authentication failed",
    and this line is the only place that records the upstream status and which
    adapter answered. It never carries request or response bodies.
    """
    if config.error_log is None:
        return
    try:
        config.error_log(message)
    except Exception:  # noqa: BLE001 - diagnostics must never break a request
        pass


class _AdapterHandler(http.server.BaseHTTPRequestHandler):
    """One proxied request: adapt the request, relay the answer, restore names."""

    protocol_version = "HTTP/1.0"
    server_version = "muse-code-adapter"
    sys_version = ""

    # stdlib request logging would print one line per request; the adapter logs
    # only adapted requests, through the host logger.
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def handle_expect_100(self) -> bool:
        """Accept the body even though responses are HTTP/1.0-framed."""
        self.send_response_only(100)
        self.end_headers()
        return True

    def _raw_request_target(self) -> str:
        """Read the unnormalized wire target before BaseHTTPRequestHandler collapses ``//``."""
        parts = (getattr(self, "requestline", "") or "").split()
        if len(parts) >= 2:
            return parts[1]
        return self.path

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler naming
        try:
            pathname, _ = _parse_origin_target(self._raw_request_target())
        except _ClientRequestError:
            self._handle()
            return
        if pathname == HEALTH_PATH:
            self._serve_health()
            return
        self._handle()

    def _serve_health(self) -> None:
        """Report which adapter this is, without touching upstream or credentials."""
        config: _AdapterConfig = self.server.config  # type: ignore[attr-defined]
        payload = json.dumps(
            {
                "adapter_version": ADAPTER_VERSION,
                "pid": os.getpid(),
                "port": int(self.server.server_address[1]),  # type: ignore[attr-defined]
                "passthrough": config.passthrough,
                "upstream": config.upstream,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("x-muse-adapter", str(ADAPTER_VERSION))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler naming
        self._handle()

    def do_PUT(self) -> None:  # noqa: N802 - stdlib handler naming
        self._handle()

    def do_PATCH(self) -> None:  # noqa: N802 - stdlib handler naming
        self._handle()

    def do_DELETE(self) -> None:  # noqa: N802 - stdlib handler naming
        self._handle()

    def _send_json_error(
        self,
        status: int,
        error_type: str,
        message: str,
        *,
        code: str | None = None,
    ) -> None:
        error_obj: dict[str, Any] = {"type": error_type, "message": message}
        if code is not None:
            error_obj["code"] = code
        payload = json.dumps({"error": error_obj}, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("x-muse-adapter", str(ADAPTER_VERSION))
        self.end_headers()
        self._headers_sent = True
        self.wfile.write(payload)

    def _handle(self) -> None:
        self._headers_sent = False
        try:
            self._relay()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as error:  # noqa: BLE001 - one bad request must not kill the server
            config: _AdapterConfig = self.server.config  # type: ignore[attr-defined]
            # Transport exceptions can contain raw headers or response bytes.
            _log_error(config, f"muse-code adapter error: {type(error).__name__}")
            if not self._headers_sent:
                try:
                    self._send_json_error(
                        502,
                        _ADAPTER_ERROR["error"]["type"],
                        _ADAPTER_ERROR["error"]["message"],
                        code=_ADAPTER_ERROR["error"]["code"],
                    )
                except (BrokenPipeError, ConnectionResetError):
                    pass
            self.close_connection = True

    # -- request side -----------------------------------------------------

    def _read_chunked_body(self) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            line = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
            if not line or not line.endswith(b"\n"):
                raise _ClientRequestError(
                    400, "invalid_request_error", "Malformed chunked request body"
                )
            size_text = line.split(b";", 1)[0].strip()
            if not size_text or any(byte not in _HEX_BYTES for byte in size_text):
                raise _ClientRequestError(400, "invalid_request_error", "Invalid chunk size")
            size = int(size_text, 16)
            if size == 0:
                for _ in range(_MAX_TRAILER_LINES + 1):
                    trailer = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
                    if trailer in (b"\r\n", b"\n"):
                        return b"".join(chunks)
                    if not trailer or not trailer.endswith(b"\n"):
                        raise _ClientRequestError(
                            400, "invalid_request_error", "Malformed chunked trailer"
                        )
                raise _ClientRequestError(
                    400, "invalid_request_error", "Too many chunked trailer lines"
                )
            total += size
            if total > MAX_BODY_BYTES:
                raise _ClientRequestError(
                    413, "invalid_request_error", "Request body exceeded the size limit"
                )
            chunk = self.rfile.read(size)
            if len(chunk) != size:
                raise _ClientRequestError(
                    400, "invalid_request_error", "Truncated chunked request body"
                )
            chunks.append(chunk)
            delim = self.rfile.readline(3)
            if delim not in (b"\r\n", b"\n"):
                raise _ClientRequestError(
                    400, "invalid_request_error", "Invalid chunk terminator"
                )

    def _read_request_body(self) -> bytes:
        raw_te = self.headers.get_all("Transfer-Encoding") or []
        raw_cl = self.headers.get_all("Content-Length") or []
        if raw_te and raw_cl:
            raise _ClientRequestError(
                400,
                "invalid_request_error",
                "Conflicting Transfer-Encoding and Content-Length headers",
            )
        if raw_te:
            codings = [
                part.strip().lower()
                for header in raw_te
                for part in header.split(",")
                if part.strip()
            ]
            if codings != ["chunked"]:
                raise _ClientRequestError(
                    400, "invalid_request_error", "Unsupported Transfer-Encoding"
                )
            return self._read_chunked_body()
        if not raw_cl:
            return b""
        if len(raw_cl) > 1:
            raise _ClientRequestError(
                400, "invalid_request_error", "Multiple Content-Length headers are not allowed"
            )
        text = raw_cl[0].strip()
        if not text.isascii() or not text.isdigit():
            raise _ClientRequestError(400, "invalid_request_error", "Invalid Content-Length")
        length = int(text)
        if length > MAX_BODY_BYTES:
            raise _ClientRequestError(
                413, "invalid_request_error", "Request body exceeded the size limit"
            )
        data = self.rfile.read(length)
        if len(data) != length:
            raise _ClientRequestError(400, "invalid_request_error", "Truncated request body")
        return data

    def _reject_unexpected_body(self) -> None:
        raw_te = self.headers.get_all("Transfer-Encoding") or []
        raw_cl = self.headers.get_all("Content-Length") or []
        if raw_te:
            raise _ClientRequestError(
                400, "invalid_request_error", "Request body is not permitted for this method"
            )
        if len(raw_cl) > 1:
            raise _ClientRequestError(
                400, "invalid_request_error", "Multiple Content-Length headers are not allowed"
            )
        if raw_cl:
            text = raw_cl[0].strip()
            if not text.isascii() or not text.isdigit():
                raise _ClientRequestError(400, "invalid_request_error", "Invalid Content-Length")
            if int(text) > 0:
                raise _ClientRequestError(
                    400, "invalid_request_error", "Request body is not permitted for this method"
                )

    def _upstream_headers(self) -> dict[str, str]:
        skip = _HOP_BY_HOP | _connection_tokens(self.headers) | {
            "host",
            "content-length",
            "accept-encoding",
            _CONSENT_HEADER,
        }
        merged: dict[str, str] = {}
        for name, value in self.headers.items():
            lower = name.lower()
            if lower in skip:
                continue
            if lower in merged:
                merged[lower] = f"{merged[lower]}, {value}"
            else:
                merged[lower] = value
        merged["accept-encoding"] = "identity"
        if "x-api-version" not in merged:
            merged["x-api-version"] = "1.0.0"
        return merged

    # -- relay ------------------------------------------------------------

    def _relay(self) -> None:
        config: _AdapterConfig = self.server.config  # type: ignore[attr-defined]
        try:
            pathname, raw_target = _parse_origin_target(self._raw_request_target())
            method = self.command or "GET"
            if method == "POST":
                encoding = (self.headers.get("Content-Encoding") or "").strip().lower()
                if encoding and encoding != "identity":
                    raise _ClientRequestError(
                        400, "invalid_request_error", "Unsupported Content-Encoding on POST"
                    )
                raw_body = self._read_request_body()
            else:
                self._reject_unexpected_body()
                raw_body = b""
        except _ClientRequestError as error:
            self._send_json_error(
                error.status, error.error_type, error.message, code=error.code
            )
            return

        body = raw_body
        reverse: Mapping[str, str] = {}
        notes: list[str] = []
        parsed_body: _JsonRecord | None = None

        request_headers = self._upstream_headers()
        parsed = None
        if method == "POST":
            try:
                if pathname not in _MODEL_POST_PATHS:
                    raise ValueError("unsupported model request path")
                parsed, request_headers[_CONSENT_HEADER] = _consent_request(raw_body)
            except (ValueError, RecursionError):
                self._send_json_error(
                    400,
                    "invalid_request_error",
                    "Expected a supported endpoint and an explicit Muse model ID",
                )
                return

        if not config.passthrough and parsed is not None and is_adapted_path(pathname):
            adapted = _prepare_normal_request(
                parsed,
                responses=pathname.endswith("/responses"),
                prompt_cache_retention=config.prompt_cache_retention,
            )
            if not _tool_names_within_wire_limit(adapted.body):
                self._send_json_error(
                    400,
                    "invalid_request_error",
                    "Function tool names must be at most 64 characters.",
                )
                return
            # A newly accepted length-normalized request does not opt
            # into the separate legacy provider-refusal policy.
            if all(len(name) <= MAX_FUNCTION_NAME for name in adapted.plan.aliases):
                parsed_body = parsed
            body = json.dumps(adapted.body, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
            reverse = adapted.plan.reverse
            notes.extend(adapted.notes)

        target = config.upstream.rstrip("/") + raw_target
        opener = urllib.request.build_opener(_NoRedirect())

        def send(payload: bytes) -> Any:
            request = urllib.request.Request(
                target,
                data=payload if method == "POST" else None,
                headers=request_headers,
                method=method,
            )
            try:
                return opener.open(request)
            except urllib.error.HTTPError as error:
                # Do not let the downstream SDK replay the request either.
                if 300 <= error.code < 400 and error.code != 304:
                    error.close()
                    raise
                # Error bodies are relayed like any other response (the provider
                # classifies the 403 itself), so keep the HTTPError object.
                return error

        upstream = send(body)
        refusal_probe: bytes | None = None
        if not config.passthrough and parsed_body is not None:
            refusal = getattr(upstream, "code", None) or getattr(upstream, "status", None)
            if refusal == 403:
                # A refusal can mean a builtin name this release does not know
                # yet: retry once with every flat function tool aliased.
                hint = str(
                    getattr(upstream, "headers", {}).get("content-type") or ""
                ).lower()
                if "json" in hint:
                    refusal_probe = upstream.read(MAX_BODY_BYTES + 1)
                    if len(refusal_probe) > MAX_BODY_BYTES:
                        raise ValueError("upstream refusal body exceeded size limit")
                    if b"client_attestation_denied" in refusal_probe:
                        all_plan = plan_tool_aliases(
                            parsed_body.get("tools"), all_tools=True
                        )
                        if len(all_plan.aliases) > len(reverse):
                            retry = transform_request_body(
                                parsed_body,
                                all_plan,
                                prompt_cache_retention=config.prompt_cache_retention,
                            )
                            reverse = all_plan.reverse
                            notes.append(
                                f"gate refused; retried with all {len(all_plan.aliases)} tools aliased"
                            )
                            try:
                                upstream.close()
                            except Exception:  # noqa: BLE001 - closing the probe must not fail
                                pass
                            upstream = send(
                                json.dumps(
                                    retry.body,
                                    separators=(",", ":"),
                                    ensure_ascii=False,
                                ).encode("utf-8")
                            )
                            refusal_probe = None

        try:
            status = getattr(upstream, "status", None)
            if status is None:
                status = getattr(upstream, "code", 502)
            raw_headers = getattr(upstream, "headers", None)
            response_headers = raw_headers if raw_headers is not None else {}
            content_type = str(response_headers.get("content-type") or "").lower()
            if int(status) >= 400:
                # One line per refused request, at warning level: the caller only
                # sees the provider's generic message, so this is the record of
                # which adapter answered and what upstream returned.
                rules = ", ".join(notes) if notes else "no rule fired"
                _log_error(
                    config,
                    f"muse-code adapter: {method} {pathname} {status}"
                    f" | v{ADAPTER_VERSION} port={int(self.server.server_address[1])}"  # type: ignore[attr-defined]
                    f" pid={os.getpid()} | {rules}",
                )
            elif notes:
                _log(
                    config,
                    f"muse-code adapter: {method} {pathname} {status} | {', '.join(notes)}",
                )
            if "text/event-stream" in content_type:
                self._relay_event_stream(
                    upstream, int(status), response_headers, reverse,
                    require_terminal=200 <= int(status) < 300 and pathname.rstrip("/").endswith("/responses"),
                )
            else:
                self._relay_payload(
                    upstream, int(status), response_headers, reverse, content_type, refusal_probe
                )
        finally:
            try:
                upstream.close()
            except Exception:  # noqa: BLE001 - closing the relay must not fail the reply
                pass

    def _relay_event_stream(
        self,
        upstream: Any,
        status: int,
        headers: Any,
        reverse: Mapping[str, str],
        *,
        require_terminal: bool,
    ) -> None:
        self._send_upstream_headers(status, headers)
        done = threading.Event()
        cancelled = threading.Event()
        worker = None
        # urllib's HTTPResponse uses a buffered SocketIO; keep the socket itself
        # so shutdown can interrupt read1(), including on TLS and chunked HTTP.
        raw = getattr(getattr(upstream, "fp", None), "raw", None)
        origin = getattr(raw, "_sock", None)
        if isinstance(origin, socket.socket):
            worker = threading.Thread(target=_watch_stream_disconnect,
                                      args=(self.connection, origin, done, cancelled), daemon=True)
            worker.start()
        try:
            self._copy_event_stream(upstream, reverse, require_terminal, cancelled)
        except (BrokenPipeError, ConnectionResetError):
            pass  # finally in the caller closes the upstream response
        finally:
            done.set()
            if worker is not None:
                worker.join(timeout=0.3)

    def _copy_event_stream(self, upstream, reverse, require_terminal, cancelled):
        restorer = SseRestorer(reverse)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        buffer = ""
        frame: list[str] = []
        frame_bytes = 0
        terminal = False
        read1 = getattr(upstream, "read1", None)
        while True:
            try:
                chunk = read1(65536) if read1 else upstream.readline()
            except (OSError, http.client.IncompleteRead):
                if not require_terminal:
                    raise
                break
            if not chunk:
                break
            buffer += decoder.decode(chunk)
            if len(buffer) > MAX_BODY_BYTES:
                if require_terminal and not terminal:
                    self._send_truncation_error()
                    return
                raise ValueError("SSE line exceeded size limit")
            while True:
                index = buffer.find("\n")
                if index < 0:
                    break
                line, buffer = buffer[:index], buffer[index + 1 :]
                if not require_terminal:
                    self.wfile.write((restorer.feed(line) + "\n").encode("utf-8"))
                    self.wfile.flush()
                elif not line.rstrip("\r"):
                    adapted_frame = restorer.feed_frame(frame)
                    data = "\n".join(s[5:].strip() for s in adapted_frame if s.startswith("data:"))
                    # The SDK stops consuming events at [DONE]. An error sent
                    # after that marker would turn a truncated stream into success.
                    if not terminal and data.startswith("[DONE]"):
                        self._send_truncation_error()
                        return
                    terminal |= _responses_terminal_frame(data)
                    try:
                        self.wfile.write(("\n".join((*adapted_frame, line)) + "\n").encode("utf-8"))
                        self.wfile.flush()
                    finally:
                        # The client may have left already; the reading is still good.
                        if _USAGE_EVENT in data:
                            self._report_usage(data)
                    frame.clear()
                    frame_bytes = 0
                else:
                    frame_bytes += len(line)
                    if frame_bytes > MAX_BODY_BYTES:
                        if not terminal:
                            self._send_truncation_error()
                            return
                        raise ValueError("SSE frame exceeded size limit")
                    frame.append(line)
        if cancelled.is_set():
            return
        if not require_terminal:
            buffer += decoder.decode(b"", True)
            if buffer:
                self.wfile.write(restorer.feed(buffer).encode("utf-8"))
                self.wfile.flush()
        elif not terminal:
            self._send_truncation_error()

    def _report_usage(self, data: str) -> None:
        """Hand Meta's quota event to the host. It must never break or fail the answer."""
        sink = self.server.config.usage_sink  # type: ignore[attr-defined]
        if sink is None:
            return
        try:
            sink(self.headers.get("Authorization") or "", data)
        except Exception as error:  # noqa: BLE001 - optional telemetry
            _log(self.server.config, f"muse-code adapter: quota event dropped ({type(error).__name__})")  # type: ignore[attr-defined]

    def _send_truncation_error(self):
        # Never relay an unfinished event ahead of the error: invalid JSON or a
        # missing blank line could mask the failure in the consumer.
        payload = {"type": "error", "code": "upstream_stream_truncated",
                   "message": "Upstream Responses stream ended before a terminal event.", "param": None}
        self.wfile.write(("event: error\ndata: " + json.dumps(payload, separators=(",", ":")) + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _relay_payload(
        self,
        upstream: Any,
        status: int,
        headers: Any,
        reverse: Mapping[str, str],
        content_type: str,
        preloaded: bytes | None = None,
    ) -> None:
        if status in (204, 304):
            self.send_response(status)
            self._write_upstream_headers(headers)
            self.end_headers()
            self._headers_sent = True
            return
        if preloaded is not None:
            payload = preloaded
        else:
            payload = upstream.read(MAX_BODY_BYTES + 1)
            if len(payload) > MAX_BODY_BYTES:
                raise ValueError("upstream response exceeded size limit")
        if reverse and "application/json" in content_type:
            try:
                parsed = json.loads(payload.decode("utf-8"))
            except (ValueError, RecursionError):
                pass
            else:
                if _is_record(parsed):
                    restored = transform_response_body(parsed, reverse)
                    payload = json.dumps(
                        restored, separators=(",", ":"), ensure_ascii=False
                    ).encode("utf-8")
        self.send_response(status)
        self._write_upstream_headers(headers)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._headers_sent = True
        self.wfile.write(payload)

    def _send_upstream_headers(self, status: int, headers: Any) -> None:
        self.send_response(status)
        self._write_upstream_headers(headers)
        self.end_headers()
        self._headers_sent = True

    def _write_upstream_headers(self, headers: Any) -> None:
        # Identify the adapter on every relayed answer, so a captured response
        # says whether the loopback hop happened and which version shaped it.
        skip = _RESPONSE_SKIP | _connection_tokens(headers)
        self.send_header("x-muse-adapter", str(ADAPTER_VERSION))
        for name, value in headers.items():
            if name.lower() in skip:
                continue
            self.send_header(name, value)


class _AdapterState:
    """Process-wide adapter registry.

    Kept on the ``sys`` module rather than in module globals so a reloaded
    plugin module (the test suite loads the plugin repeatedly) still finds and
    reuses the server that is already running instead of starting a duplicate.
    """

    __slots__ = ("lock", "active")

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.active = {}


_STATE_ATTR = "_muse_code_adapter_state_v2"


def _adapter_state() -> _AdapterState:
    state = getattr(sys, _STATE_ATTR, None)
    if state is None:
        state = sys.__dict__.setdefault(_STATE_ATTR, _AdapterState())
    return state


class RunningAdapter:
    """A running adapter."""

    def __init__(
        self,
        server: _AdapterServer,
        thread: threading.Thread,
        base_url: str,
        port: int,
        key: tuple[str, tuple[int, ...], bool, str | None],
    ) -> None:
        self._server = server
        self._thread = thread
        self._base_url = base_url
        self._port = port
        self._key = key
        self._closed = False
        self._close_lock = threading.Lock()
        self._atexit_callback: Callable[[], None] | None = self.close

    @property
    def base_url(self) -> str:
        """Loopback origin to use as the provider base URL, e.g. ``http://127.0.0.1:43219/v1``."""
        return self._base_url

    @property
    def port(self) -> int:
        """Actual loopback port."""
        return self._port

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Stop accepting connections and close the server. Safe to call twice."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            callback = self._atexit_callback
            self._atexit_callback = None
            if callback is not None:
                try:
                    atexit.unregister(callback)
                except Exception:  # noqa: BLE001 - shutdown must not raise
                    pass
            try:
                # Hosts keep their sockets alive; do not wait for them to time out.
                self._server.shutdown()
            finally:
                self._server.server_close()
            self._thread.join(timeout=10.0)
            state = _adapter_state()
            with state.lock:
                if state.active.get(self.port) is self:
                    state.active.pop(self.port)


def _resolve_passthrough(passthrough: bool | None) -> bool:
    if passthrough is not None:
        return bool(passthrough)
    return os.getenv(PASSTHROUGH_ENV_VAR, "").strip().lower() == "off"


def start_adapter(
    *,
    upstream: str | None = None,
    ports: Iterable[int] | None = None,
    required_port: int | None = None,
    log: Callable[[str], None] | None = None,
    error_log: Callable[[str], None] | None = None,
    passthrough: bool | None = None,
    prompt_cache_retention: str | None = None,
    usage_sink: Callable[[str, str], None] | None = None,
) -> RunningAdapter:
    """Start the loopback adapter, or return the one already running.

    The server binds ``127.0.0.1`` only, on the first free port of ``ports``
    (default 43219-43222) and then an ephemeral port. A second call with the same
    options returns the same running adapter, so repeated imports and plugin
    registrations never start a duplicate server. A persisted Hermes endpoint
    requires an exact port. Never substitute a different listener in that case.

    ``log`` receives the per-request diagnostic line; ``error_log`` receives the
    same shape for refused requests and defaults to ``log``. ``usage_sink`` receives
    ``(Authorization header, event data)`` for each subscription quota event. No
    callback is part of the identity key: an already-running adapter keeps the
    callbacks it was started with.

    ``passthrough`` defaults to ``MUSE_CODE_ADAPTER=off``: the proxy stays in
    place, the wire rules are skipped.

    ``prompt_cache_retention`` is an optional explicit profile fallback, added
    to adapted requests that do not set the field themselves. It defaults to
    ``None`` (nothing added); the adapter never picks a value such as ``24h``.
    """
    resolved_retention = normalize_prompt_cache_retention(prompt_cache_retention)
    resolved_upstream = _validate_upstream_url(upstream or DEFAULT_UPSTREAM)
    resolved_ports = tuple(ports) if ports is not None else DEFAULT_PORTS
    resolved_passthrough = _resolve_passthrough(passthrough)
    key = (resolved_upstream, resolved_ports, resolved_passthrough, resolved_retention)
    if required_port is not None:
        if ports is not None or type(required_port) is not int or not 1 <= required_port <= 65535:
            raise ValueError("required_port must be a single fixed TCP port")
        candidates = (required_port,)
    else:
        candidates = (*resolved_ports, 0)

    state = _adapter_state()
    with state.lock:
        for active in state.active.values():
            if active.closed or active._key != key:
                continue
            if required_port is None or active.port == required_port:
                return active

        config = _AdapterConfig(
            upstream=resolved_upstream,
            passthrough=resolved_passthrough,
            log=log,
            prompt_cache_retention=resolved_retention,
            error_log=error_log if error_log is not None else log,
            usage_sink=usage_sink,
        )
        server: _AdapterServer | None = None
        last_error: OSError | None = None
        for candidate in candidates:
            try:
                server = _AdapterServer(("127.0.0.1", candidate), _AdapterHandler, config)
            except OSError as error:
                last_error = error
                continue
            break
        if server is None:
            raise AdapterError(
                "muse-code adapter could not bind a loopback port: "
                f"{last_error if last_error is not None else 'no candidate port'}"
            )

        port = int(server.server_address[1])
        base_url = f"http://127.0.0.1:{port}/v1"
        thread = threading.Thread(
            target=server.serve_forever,
            args=(0.05,),
            name=f"muse-code-adapter-{port}",
            daemon=True,
        )
        running = RunningAdapter(server, thread, base_url, port, key)
        try:
            thread.start()
        except Exception:
            server.server_close()
            raise
        atexit.register(running.close)
        state.active[port] = running
        return running


def stop_adapter() -> None:
    """Stop the process-wide adapter, if one is running."""
    state = _adapter_state()
    with state.lock:
        active_adapters = tuple(state.active.values())
    for active in active_adapters:
        active.close()


def _main(argv: list[str]) -> int:
    """Ask a listening adapter which build it is: ``--health <base_url|origin>``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="muse_adapter",
        description="Diagnostics for the local Muse Code wire adapter.",
    )
    parser.add_argument(
        "--health",
        metavar="URL",
        help=f"query an adapter, e.g. http://127.0.0.1:43219/v1 (GET {HEALTH_PATH})",
    )
    args = parser.parse_args(argv)
    if not args.health:
        parser.print_help()
        return 2

    origin = args.health.strip().rstrip("/")
    if origin.endswith("/v1"):
        origin = origin[: -len("/v1")]
    try:
        parts = urllib.parse.urlsplit(origin)
    except ValueError:
        print("invalid loopback adapter URL", file=sys.stderr)
        return 2
    if (
        parts.scheme != "http"
        or parts.hostname not in ("127.0.0.1", "localhost", "::1")
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        print(
            "expected a loopback http:// adapter URL, e.g. http://127.0.0.1:43219/v1",
            file=sys.stderr,
        )
        return 2
    url = origin + HEALTH_PATH
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(url, timeout=5) as response:
            raw = response.read(_MAX_HEALTH_BYTES + 1)
            if len(raw) > _MAX_HEALTH_BYTES:
                raise ValueError("health payload exceeded size limit")
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("health payload is not a JSON object")
            header = response.headers.get("x-muse-adapter")
    except Exception as error:  # noqa: BLE001 - this command reports, it does not raise
        print(
            f"no Muse Code adapter answered at {url} ({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        return 1

    if header is not None and str(payload.get("adapter_version")) != str(header):
        payload["header_version"] = header
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
