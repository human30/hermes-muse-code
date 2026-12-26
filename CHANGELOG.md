# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `muse-code-media` edits and continues video clips and takes reference audio through the
  `reference_video_urls`, `video_url` and `reference_audio_urls` inputs of `video_generate`. Local
  clips are converted with `ffmpeg` to a size and frame rate Meta takes, and their uploads are
  deleted when the job ends.
- The aspect ratio of a video follows its start image or clip when none is given.
- `muse_video_fetch` without a `job_id` lists the latest video jobs.
- Muse transcription cuts recordings over 10 minutes at a pause and joins the results, names the
  speakers in `DIARIZATION` mode, and passes `stt.muse-code.keywords` and `stt.prompt` terms.
- `image_gen.muse-code.output_format` and `reasoning_strength`.

### Security

- `muse-code-media` sends `X-Tbh-Contributor-Mode: 0` with every request. Image, video, speech, 3D
  and voice probe requests did not carry it, so Meta could apply the subscription's Contributor
  default to them.
- `muse-code-media` refuses to send a file that is not an image as one, honors the read and write
  guards of Hermes, and always gives a 3D result the extension of its format. A tricked path could
  send `.env`, `auth.json` or an SSH key, or overwrite `~/.ssh/authorized_keys`.
- Enforced per-request `X-Tbh-Contributor-Mode` consent on supported inference POSTs (including in
  passthrough mode) and blocked inference when the consent adapter cannot bind (`ADAPTER_VERSION = 5`).
- Hardened adapter request-target parsing and HTTP framing against scheme-relative (`//`) path
  confusion, dot-segments, negative chunk sizes, ambiguous `Content-Length`/`Transfer-Encoding`,
  truncated or non-POST request bodies, and non-standard JSON constants (`NaN`/`Infinity`).
- Hardened local cache reads (`O_NOFOLLOW`, `O_NONBLOCK`, `S_ISREG`, and 64 KiB cap) and cache path
  resolution (NUL bytes, whitespace, profile-root targets), enforced explicit `0o600` writes with
  key validation, and sanitized untrusted `action_url` values in login payment errors.
- Restricted `muse_adapter.py --health` to loopback `http://` targets without proxy forwarding or
  redirects, stripped RFC 9110 `Connection`-nominated hop-by-hop headers, and prevented upstream
  `x-muse-adapter` header spoofing.

### Fixed

- Quota reads now require an exact `usage` command in the CLI help listing; similarly named
  commands and wrapped descriptions no longer trigger `muse usage --json`.

- `muse-code-media` video requests use the documented fields (`ratio`, `reference_images`) and
  offer only what the API takes: six aspect ratios, 720p and up to 20 images.
- A video or 3D job survives transient errors while it is polled and downloaded. Errors that remain
  carry the job id, and the new `muse_video_fetch` tool and the `job_id` argument of
  `muse_assetgen_3d` fetch the result without a second job.
- Muse transcription passes the language as `languageBias`, converts audio to the documented WAV
  format when `ffmpeg` is installed.
- Muse image edits send the requested size.
- Filtered `muse-video-*` non-chat models out of live `fetch_models()` discovery.
- Resolved the default Hermes home per platform (including Windows `%LOCALAPPDATA%\hermes` and
  `HERMES_DATA_DIR_SUFFIX`) in fallback and standalone login paths.
- Preserved `prompt_cache_retention` on the one-shot all-tools retry after a 403
  `client_attestation_denied` refusal.
- Recognized `muse-spark-1.2` and `muse-spark-1.2-contributor` in `supported_reasoning_efforts()`.
- Preserved caller `PYTHONPATH` and honored `HERMES_TEST_PYTHON` in the Hermes integration tests.
- Replaced `select.select` with `selectors.DefaultSelector` in the SSE disconnect watcher to avoid
  false stream cancellations above `FD_SETSIZE` (1024 file descriptors).
- Restored multi-line `data:` SSE frames, collected `response.function_call_arguments.done`
  arguments for empty-argument repair, guarded JSON decoding against `RecursionError`, bounded
  buffered upstream payload reads, and returned OpenAI-compatible JSON errors (`400`/`413`/`502`)
  carrying `x-muse-adapter`.
- Hardened Hermes config lookup against non-mapping structures, deduplicated and validated live
  `fetch_models()` entries, serialized `RunningAdapter.close()`, and logged adapter startup
  exception types (without secrets) before blocking inference.
- Restarts reclaim the saved Muse Code adapter port or stop if another listener owns it.
- Login validates verification URLs, device timing and account fields before opening the
  browser or saving credentials. Numeric account IDs are accepted.
- Streaming tool arguments accumulate in fragments to avoid repeated copies of long inputs.
- Login requests identify the plugin to prevent a browser support redirect from Meta.
- Model discovery excludes the Realtime Voice WebSocket family from the text chat picker.
- Discovery preserves Spark 1.2 and its Contributor variant when the account catalog lists them.
- Failed token responses, truncated login replies and pending payments no longer count as
  successful authentication.
- The adapter rejects upstream redirects and omits raw transport exceptions from diagnostics.
  An early `[DONE]` marker now reports a truncated Responses stream to Hermes.
- The loopback wire adapter starts on first use instead of at import. Loading the plugin without
  running inference (the admission probe, `hermes plugins validate`, a linter) no longer binds a
  port, and `register()` no longer starts one either. Those probes exit immediately and used to
  leave the listener behind, so the next process bound the following port and every process
  reported a different base URL.
- `runtime_base_url()` resolves the adapter on demand, so a process that never imported the plugin
  at startup still gets its own loopback adapter when Hermes resolves the credential.

### Added

- The model picker of Hermes Desktop and `/usage` show the 5-hour and weekly subscription quota. It
  is taken from Meta's answers, or from `muse usage` of the official CLI when that is signed in to the
  same account. Reading it starts no model turn. Only a reading of the last 15 minutes counts as
  current, and each profile sees its own login only.
- A device login gets a native row in the model picker without `providers.muse-code` settings. The
  plugin adds a pool row that refers to the login and does not contain the key.
- Companion stdlib-only sub-plugin `muse-code-media/` (installable via `#muse-code-media`) sharing
  `$HERMES_HOME/muse-code-sub.json`: registers `muse-code` backends for `image_gen`
  (`muse-image-2.0` / `1.0`, generation + multi-ref editing), `video_gen` (`muse-video-2.0`), and
  `stt` (`muse-voice-transcribe-1.0`), plus tools `muse_assetgen_3d` (`assetgen-nano-1.0`),
  `muse_sam_segment` (`sam-3.1`, returning `subscription_unsupported` on subscription-only keys),
  and `muse_realtime_voice_probe` (RFC 6455 handshake check for voice and ASR WebSockets).
- `GET /__muse_adapter/health` reports `adapter_version`, `pid`, `port`, `passthrough` and
  `upstream`, and `python muse_adapter.py --health <url>` queries it. An adapter that cannot answer
  belongs to another process or to a plugin older than this release, which is what makes a stale
  loopback port diagnosable.
- Every relayed response carries `x-muse-adapter: <version>`.
- A refused request (status 400 or above) logs one warning line with the method, path, upstream
  status, adapter version, port and pid, and the rules that fired. No body and no credential.

## [0.6.4] - 2026-11-12

### Fixed

- Credential resolution reads the login cache through `ProviderProfile.resolve_api_key_secret()`
  instead of relying on the `MUSE_CODE_SUB_TOKEN` export. The export only happens in the process
  that imports the plugin, so under `plugins.isolation: host` (the profile runs as a host proxy) or
  in a gateway that started before the login, Hermes reported "No usable credentials found for
  provider 'muse-code'" while the cache held a valid key. An explicit `MUSE_CODE_SUB_TOKEN` that
  differs from the cache still wins.

## [0.6.3] - 2026-11-11

### Changed

- `requires_hermes` is now `>= 0.23.0`, matching the requirement in the Hermes plugin catalog. The
  provider hooks the plugin uses are unchanged and still exist in 0.22; only the declared floor
  moved, so catalog installs and the manifest now agree.

## [0.6.2] - 2026-11-10

### Fixed

- The `muse-code` provider ships a static `fallback_models` list covering all
  chat models a standard subscription exposes instead of only
  `muse-spark-1.3`. A process where the live catalog probe cannot run shows
  only the fallback ids in the model picker, so the previous single-model
  fallback left every other subscription model unselectable there.

### Documented

- The README explains the static fallback (and why `muse-wonder-full-1.0` is absent) and what
  selecting a `*-contributor` model implies: the lower quota is paid with training data, and
  background work inherits whichever model was picked.

## [0.6.1] - 2026-11-08

### Fixed

- `MuseCodeSubscriptionProfile.runtime_base_url()` now returns the loopback adapter URL.
  Hermes resolves the runtime inference base URL through that hook, so without the override
  `profile.base_url` was never read: every subscription request went straight to
  `api.meta.ai` and Meta answered 403 `client_attestation_denied`.

## [0.6.0] - 2026-10-30

### Added

- Local loopback wire adapter (`muse_adapter.py`, `ADAPTER_CONTRACT.md` v3) in front of
  `api.meta.ai`: it aliases client tool names that collide with Muse Code's builtin tool names
  (`read_file`, `bash`, `web_search`, ...), restores them in streamed and JSON responses, repairs
  empty function-call arguments from the SSE deltas, and normalizes `tool_choice`, reasoning
  effort, the output-token floor and the encrypted-reasoning include. Subscription inference keeps
  working after Meta's 2026-10-29 client restriction. The collision set covers the 40 Muse
  builtin names (goal, cron, session and patch families included), and a refusal not covered by it
  triggers one retry with every tool aliased.
- `MUSE_CODE_ADAPTER=off` keeps the local proxy but disables the reshaped tool declarations and the
  parameter normalization.

### Documented

- Troubleshooting for two deployment overrides that bypass the adapter: an explicit
  `MUSE_CODE_SUB_TOKEN` in the environment or `$HERMES_HOME/.env` (Meta answers `402
  billing_not_configured` for a stale pay-as-you-go key), and a `base_url` under `model:` in
  `$HERMES_HOME/config.yaml` written by the `hermes model` picker.

### Changed

- The `muse-code` provider base URL is now the adapter's `/v1` origin instead of the direct Meta
  endpoint; repeated imports and plugin registrations reuse the same server. If no loopback port
  can be bound, the provider falls back to `https://api.meta.ai/v1` with a warning (the pre-0.6
  behavior).
- `AUTH_CONTRACT.md` points at `ADAPTER_CONTRACT.md` (v3) for the inference wire contract; the
  pinned login values are unchanged.

### Fixed

- Meta's 403 `client_attestation_denied` no longer appears for requests that declare colliding flat
  tool names while the adapter is running. The provider still classifies the refusal as a policy
  block if Meta changes the gate.

## [0.5.0] - 2026-10-30

### Added

- `hermes auth add muse-code` runs the Meta device login in the browser and stores the credential in
  the existing cache.

### Fixed

- Meta's client restriction (403) is classified as a provider policy block instead of a revoked
  credential, so the host no longer recommends re-authentication for it.
- Login errors no longer echo endpoint response bodies.

### Changed

- The standalone login script remains available; the README documents the browser flow and the
  restriction.

## [0.4.0] - 2026-10-21

### Fixed

- The subscription provider ignored `META_BASE_URL` and could be pointed at another host; the base
  URL is now pinned to the subscription endpoint.
- `MUSE_CODE_SUB_TOKEN` is refreshed from the credential cache without overwriting an explicit
  value set in the environment.
- Importing the plugin no longer exports the subscription key as a side effect.
- Third-party plugins may not import private Hermes core modules: the Meta effort vocabulary and
  the `clamp_effort` contract are now vendored locally (provenance: `agent/reasoning_effort.py` at
  Hermes v0.22.0) with identical behavior. `hermes plugins validate` is clean.

### Changed

- Requires Hermes Agent 0.22.0 or newer.
- Added `AUTH_CONTRACT.md`, ruff configuration and regression tests; repository documentation and
  community files aligned with the shared standard.

## [0.3.0] - 2026-10-14

### Added

- Live model discovery: every model id returned by the account catalog is served except the
  endpoint families verified as non-chat (`sam-*`, `muse-image-*`, `muse-voice-*`). Newly
  published chat models appear with no plugin update.

## [0.2.2] - 2026-09-27

### Fixed

- Live discovery admits only `muse-spark-*` model ids; the endpoint also serves non-chat families
  such as `sam-*`.

## [0.2.1] - 2026-09-27

### Security

- The credential cache no longer persists the Meta OAuth access token; it stores `apiKey`,
  `accountId`, and `email` only. Re-run the login script to refresh caches written by earlier
  versions.

### Fixed

- Device-flow polling tolerates the HTTP-error responses that Meta returns for a pending
  authorization.
- The signup and subscription URLs match the documented Meta pages, and the `BASE_URL` override is
  documented.

### Changed

- Release automation, Dependabot configuration, and community files added.
- The auxiliary model choice is documented.

## [0.2.0] - 2026-09-22

### Added

- Muse Spark model provider for Hermes Agent billed to the Muse Code monthly subscription through
  a one-time Meta device-code login; the credential cache is owner-only and stores no OAuth access
  token.

### Changed

- The plugin owns the device-code login and no longer depends on an external CLI.

## [0.1.0] - 2026-09-15

### Added

- Initial Muse Spark provider for Hermes Agent billed to the Muse Code subscription.
- Probe-safe `register()` entry point for plugin discovery, with catalog handling and
  credential-secrecy tests.

[0.6.0]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.6.0
[0.5.0]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.5.0
[0.4.0]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.4.0
[0.3.0]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.3.0
[0.2.2]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.2.2
[0.2.1]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.2.1
[0.2.0]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.2.0
[0.1.0]: https://github.com/TheStreamCode/hermes-muse-code/releases/tag/v0.1.0
