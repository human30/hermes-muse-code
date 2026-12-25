# Muse Code provider for Hermes Agent

[CI](https://github.com/human30/hermes-muse-code/actions/workflows/ci.yml) ·
[Hermes integration](https://github.com/human30/hermes-muse-code/actions/workflows/hermes-integration.yml) ·
[Docs](https://github.com/human30/hermes-muse-code/actions/workflows/docs.yml)

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This independent downstream repository tracks profile isolation, request compatibility, and
local diagnostics for the experimental Muse Code provider plugin for
[Hermes Agent](https://github.com/NousResearch/hermes-agent).
It derives from [TheStreamCode/hermes-muse-code](https://github.com/TheStreamCode/hermes-muse-code).

> **Experimental; not a deployment recommendation.** Meta limits Muse Code subscription
> credentials to the Muse Code client. A successful login is not authorization to use a subscription
> from Hermes. For supported API access from other clients, see the
> [Meta Model API quickstart](https://dev.meta.ai/docs/quickstart). See [DISCLAIMER.md](DISCLAIMER.md).

## Verification status

Automated workflows on `main` run the hermetic offline unit suite, plugin admission validation,
Ruff, markdownlint, and Hermes integration tests against both the minimum (`v0.23.6`) and recent
pinned Hermes revisions. All checks use synthetic credentials and loopback servers; no live Meta
login, inference, or deployment is performed.

## Features

- Registers a Hermes Responses provider. The loopback adapter starts only when the runtime
  resolves an owned inference credential, not at import or during provider discovery.
- Exposes a health endpoint and an `x-muse-adapter` response header for local diagnostics.
- Reports a truncated Responses stream as an error, preserves a normal `incomplete` event,
  and propagates downstream cancellation when the upstream stream is silent.
- Uses explicit device-code authentication (RFC 8628) without persisting the OAuth access token.
- Discovers model IDs from the provider catalog and filters known non-chat model families.
  A static fallback list is available when live discovery cannot run. A listed model is not a
  guarantee of access.
- Shows the 5-hour and weekly quota beside the provider in the model picker of Hermes Desktop,
  and in `/usage`. See [Quota](#quota).
- Resolves the key from the active profile's auth scope or cache on demand. It never exports
  cached credentials into the shared process environment or reads an inherited credential pool.
- Runs stdlib-only: no runtime dependencies beyond the Hermes host.

## Companion media sub-plugin (`muse-code-media`)

Because Hermes loads `kind: model-provider` plugins exclusively through `providers/` (skipping
`register(ctx)`), non-LLM Muse Code capabilities ship in the sibling `muse-code-media/` directory
in this repository. It is stdlib-only and reads the same `$HERMES_HOME/muse-code-sub.json` cache:

```bash
hermes plugins install --force --enable https://github.com/human30/hermes-muse-code#muse-code-media
```

| Capability | Model(s) | Surface |
| --- | --- | --- |
| Image generation & editing | `muse-image-2.0`, `muse-image-1.0` | `image_gen` provider `muse-code` |
| Video generation | `muse-video-2.0` | `video_gen` provider `muse-code` |
| Speech-to-text | `muse-voice-transcribe-1.0` | `stt` provider `muse-code` |
| 3D mesh generation | `assetgen-nano-1.0` | Tool `muse_assetgen_3d` |
| Segmentation (currently PAYG-only) | `sam-3.1` | Tool `muse_sam_segment` |
| List and fetch submitted videos | any video job | Tool `muse_video_fetch` |
| Realtime voice & ASR WS probe | `muse-realtime-voice-1.0`, `muse-voice-transcribe-1.0` | Tool `muse_realtime_voice_probe` |

`muse_sam_segment` returns a structured `subscription_unsupported` error when Meta restricts
`sam-3.1` to pay-as-you-go accounts.

- **Privacy:** every media request sends `X-Tbh-Contributor-Mode: 0`, like the chat adapter does
  for standard models. Only real PNG, JPEG, WebP and GIF files are sent as images, and the file
  guards of Hermes apply to everything the plugin reads or writes.
- **Quota:** image, video, speech and 3D requests count against the Muse Code subscription. A video
  or 3D job is never submitted twice: brief API errors are retried, and an error that remains
  carries the job id, which `muse_video_fetch` or `muse_assetgen_3d` can fetch later. Meta keeps
  finished videos for 30 days.
- **Video:** 720p, 4 to 30 seconds, always with sound, up to 20 images. Name them `@Image1`,
  `@Image2` and so on in the prompt. Without an aspect ratio, the start image or clip sets it.
- **Editing and continuing clips** (Hermes 1.1.0 or later): ask for a change to a clip ("make the
  jacket red"), for the next shot after a clip, or for a video that uses a voice or music from up
  to five audio files. A continuation contains only the new part. Local clips need `ffmpeg`,
  because Meta takes only its own frame sizes at 24 frames per second. They are cropped to the
  nearest one, uploaded for the job and deleted from Meta's file storage when it ends, or after
  one day at the latest. Continuing a video that Muse made uploads nothing.
- **Speech-to-text:** Meta takes mono 16-bit WAV at 16 or 24 kHz. Install `ffmpeg` to use other
  formats, including voice notes. Recordings over 10 minutes are cut at a pause and sent as
  several requests, up to about 3.9 hours. The provider checks for empty or truncated PCM WAV
  recordings before uploading any audio.

The optional settings of the media providers go in `config.yaml`:

```yaml
stt:
  provider: muse-code
  muse-code:
    language: ko               # a hint; also a list, such as [ko, en]
    keywords: [Hermes, eSIM]   # names and terms to listen for
    mode: DIARIZATION          # label who speaks: "A: ..." and "B: ..."
image_gen:
  provider: muse-code
  muse-code:
    output_format: png         # png, jpeg or webp (default)
    reasoning_strength: low    # low or high (default)
```

**Provider choice:** when no image or video provider is selected, Hermes picks the only one that
is available, which can be `muse-code`. Choose one in `hermes tools` to avoid that.

## Requirements

- Hermes Agent `>= 0.23.6` with model-provider discovery and child secret filtering.
- Python 3.11 or newer for the stdlib-only one-time login script.
- An active Muse Code subscription on the Meta account used at login.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `MUSE_CODE_SUB_TOKEN` | Explicit key in the active auth scope, used instead of the profile-local cache when shared mode is off. Standalone use can read an explicit process value. | unset |
| `MUSE_CODE_SUB_CREDENTIALS` | Overrides the cache path. A routed profile can use only its own scoped setting, and the target must stay inside its profile home. | `<active Hermes home>/muse-code-sub.json` |
| `MUSE_CODE_ADAPTER` | `off` keeps the proxy but disables the reshaping and normalization. | unset |

To deliberately share a single device login, set `providers.muse-code.shared_credential_cache`
to `root-device-cache` in each authorized profile. This replaces local credential lookup with
the fixed root `muse-code-sub.json` only; arbitrary paths, symlinks, hard links, and files with
group/other permissions are not accepted. Without this setting the profile-local policy is
unchanged. Renew a shared login in the root profile only; never mount the credential into a tool sandbox.
When shared mode is enabled, renewal always writes the fixed root cache. A conflicting
`MUSE_CODE_SUB_CREDENTIALS` override is rejected before authentication starts.

Device login honors `HTTP_PROXY` / `HTTPS_PROXY` and `NO_PROXY` (including lowercase forms).
Use an `http://` proxy endpoint for CONNECT: the HTTPS request inside the tunnel still uses
normal TLS verification. A TLS-encrypted proxy endpoint itself (`https://` proxy URL) is not supported.

### Model picker compatibility

A device login gets the native **Muse Code (subscription)** row, the same kind of row as a
built-in provider. Hermes lists a provider for a key in the environment or a row of its
credential pool, so the plugin adds a pool row that says "this profile has a login". The row
never holds the key: Hermes saves it without a value, requests refuse it, and it goes away in a
profile that has no login of its own. `hermes auth list` shows it as `Muse Code login`.

An earlier `providers.muse-code` entry with `api_mode` and `models`, made to show a
**configuration** row, is no longer needed. Hermes shows the native row instead. Keep the entry
only for the settings below.

Without a login there is no native row, and Hermes can still group settings-only providers that
have neither a URL nor a key. The [Hermes core issue draft](docs/hermes-picker-issue-draft.md)
describes that limitation; a characterization test pins it.

### Quota

The model picker of Hermes Desktop shows the tightest window, like `88% left`, and lists the
5-hour and the weekly window with their reset times when you point at it. `/usage` shows the same.
Reading the quota never starts a model turn. It comes from two places:

- **Each Muse answer in Hermes.** Meta sends the current quota with the answer. The plugin keeps
  that number; it sends no request of its own.
- **The official Muse Code CLI**, if it is installed (1.4.13 or newer) and signed in to the same
  Meta account. When a picker opens and the last number is older than two minutes, the plugin runs
  Meta's read-only `muse usage --json`. An older CLI, or one signed in to another account, is
  never asked.

Only a number from the last 15 minutes is shown as the current quota. After that the picker shows
none, and `/usage` gives the last one with its date. Without the CLI this means that the quota
appears after the first Muse answer. A `MUSE_CODE_SUB_TOKEN` always works this way, because the
plugin cannot tell which account the token belongs to.

The numbers are in `cache/muse-code-usage.json` of the root Hermes home, readable only by you:
percentages, reset times and the time of the reading, filed under a hash of the key. Each profile
sees only the quota of its own login. The CLI quota command is documented by
[Meta](https://dev.meta.ai/docs/muse-code/subscriptions); the number sent with an answer is not, and
may change without notice. The quota then disappears and nothing else changes.

### Responses options

`providers.muse-code.prompt_cache_retention` can optionally be `in_memory` or `24h`.
The loopback adapter does not choose a policy when unset, and a per-request value overrides the profile setting.
An ordinary client retry (tested with a synthetic HTTP 429) preserves the prepared retention and
`store` fields. The adapter does not initiate additional transient retries.

For normal Responses requests, oversized flat MCP function names are mapped to deterministic
identifiers of at most 64 characters and restored in the response. The mapping is request-local
and consistent across declarations, call history, streaming events, and final calls. This does
not expand the separate handling of provider access refusals.

For Ember 1.1 on Hermes versions whose Responses transport defaults to `medium`, select
`max` explicitly if you want Meta's published default. The plugin declares the supported
efforts, but that transport chooses its own default before the request is sent.

## Privacy and security

The owner-only local cache stores the inference key and account metadata, not the OAuth access
token. The plugin does not export cached credentials to the shared process environment or put them
in the Hermes credential pool; the pool row it adds is a reference without the key. Treat the cache
as sensitive: do not commit, share, or mount it into a tool sandbox. The adapter listens on
loopback. Its diagnostic lines can include the request path and rule names; keep credentials and
personal data out of paths and do not post raw diagnostics.

See [SECURITY.md](SECURITY.md) for vulnerability reporting,
[AUTH_CONTRACT.md](AUTH_CONTRACT.md) (login), and [ADAPTER_CONTRACT.md](ADAPTER_CONTRACT.md)
(wire rules).

### Contributor-tier models

The live catalog can include Spark 1.2 and 1.3 in both Standard and Contributor modes.
With a manually configured picker, list each desired model ID separately. Adding an ID
to the list leaves the active model unchanged. Meta distinguishes
[Muse Code subscription mode from pay-as-you-go availability](https://dev.meta.ai/help/policies-and-privacy/contributor-tier).

Contributor mode gives subscribers more usage and allows Meta to use their content for training.
The plugin never selects a Contributor model on its own. Background work such as title generation
and compression can also use the selected model. For ordinary model IDs (including Ember) this plugin
sends `X-Tbh-Contributor-Mode: 0`; only an explicit `*-contributor` ID sends `1`.
It replaces conflicting caller headers, including in passthrough mode. An ambiguous request
or unavailable consent adapter blocks inference rather than falling back to a direct send.
This expresses the caller's choice; Meta does not document this as a Standard-service or
no-training guarantee for a third-party subscription client.

## Troubleshooting

### Saved Muse Code adapter port is unavailable

Hermes can save a local adapter address with the selected model. On restart the plugin
tries to bind that same port. If another process owns it, the plugin stops before sending
a request. To restore automatic port selection, clear only `model.base_url` for the
`muse-code` model in the active profile and restart Hermes. Leave other providers' URLs
and the device cache in place.

### Device authorization returns HTTP 302

Meta can redirect requests with no `User-Agent` to a browser support page. The plugin
identifies itself as `hermes-muse-code` on each login request. All login redirects remain
blocked. After updating the installed plugin, run `hermes auth add muse-code` again.
If the error persists, check whether a proxy is stripping the header or redirecting requests.
Keep device codes, redirect URLs, headers and response bodies private.

### The provider shows as unconfigured

Check the active profile and its auth mode. With profile-local auth, a missing or unreadable
cache or an out-of-profile cache path can leave the provider unconfigured; a routed profile does
not silently fall back to the gateway's credentials. Shared mode expects the fixed owner-only
root cache. If Hermes reports auth configured but omits the provider from the picker, see
[Model picker compatibility](#model-picker-compatibility).

### Meta rejects requests from this client

A `403 client_attestation_denied` is a provider access refusal, not evidence of an expired key
or a transient rate limit. Signing in again does not resolve the policy restriction. Use the
official Muse Code client for the subscription or a supported Meta Model API integration.

### Identify the local adapter

The adapter starts on first use, and every process owns its own instance, so a loopback port
reported by one process is not necessarily the one in use now. Ask the port directly:

```bash
python muse_adapter.py --health http://localhost:43219/v1
```

Use the actual loopback port and never put credentials in the URL. The command reports
`adapter_version`, `pid`, `port`, `passthrough`, and `upstream`. A missing response does not
identify what is listening. Relayed responses carry `x-muse-adapter: <version>`; final upstream
HTTP errors are logged with method, path, status, version, port, PID, and the rules that ran.

### Separate cached auth from the loaded plugin version

The provider reads the cache when resolving auth, not just at import. Refreshing the cache is
different from updating plugin code: check the installed and loaded versions separately, and
consult the [Hermes plugin documentation](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins)
for the reload behavior of your Hermes version.

### Requests fail with 402 billing_not_configured

Check the resolved auth source with `hermes auth status muse-code` without sharing key material.
With shared mode off, an explicit scoped `MUSE_CODE_SUB_TOKEN` takes precedence over the local
cache. With shared mode on, the fixed root cache is authoritative. Check the billing status for
the credential and endpoint you intend to use; this plugin does not configure billing.

## Development

Requirements: Python 3.11 or newer and the Hermes checkout used by CI.

```bash
git clone https://github.com/human30/hermes-muse-code.git
cd hermes-muse-code
python -m pytest -q
python .github/scripts/validate-plugin.py --path .
ruff check .
```

Unit tests block non-loopback socket connections and stub Hermes where needed. The integration
workflow exercises two pinned Hermes revisions with synthetic fixtures; no Meta account is
needed. CI runs pytest, the plugin validator, Ruff, and markdownlint. The plugin stays stdlib-only.

## Support

Usage questions and workflows belong in GitHub Discussions; reproducible defects belong in GitHub
Issues (bug report form; see [SUPPORT.md](SUPPORT.md)). Problems that also reproduce without this
provider belong to the
[Hermes Agent project](https://github.com/NousResearch/hermes-agent/issues). The plugin cannot
obtain, restore, or protect a Meta account, subscription, or credential.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Pull requests must pass the required CI checks.

## License

MIT — see [`LICENSE`](LICENSE); the software is provided "as is" (see
[DISCLAIMER.md](DISCLAIMER.md) for the risk notice and liability terms). Flow parameters are
compatible with the published behavior of oh-my-pi (MIT); see [NOTICE](NOTICE).

---

Upstream project by [Michael Gasperini (Mikesoft)](https://mikesoft.it).
See [TheStreamCode](https://github.com/sponsors/TheStreamCode) to support upstream maintenance.
