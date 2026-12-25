# Draft (not filed): Model picker omits provider-owned auth and merges URL-less providers

## Host revisions

- Hermes v0.23.6 (`a6d60eda2aa6d0bf59189a79647ca8e35600a141`)
- Hermes compatibility pin `d1a615bcb88594c1f638f8056538521fc89826f3`

Both reproduce in an isolated `HOME` / `HERMES_HOME` with synthetic credentials and external networking blocked. No upstream provider calls are necessary. See `tests/test_picker_contract.py` for the executable characterization.

## A. Provider-owned credential is not recognized by picker discovery

This plugin no longer needs a fix for A: it seeds a pool row that refers to the login without
containing the key. The steps below describe a plugin that follows the documented
`resolve_api_key_secret()` hook alone.

1. Register a model-provider plugin using the supported provider-owned `resolve_api_key_secret()` hook. It should read only the bound profile's synthetic cache and return the secret/source pair, or an authoritative empty result. Do not export an environment variable or seed a pool entry.
2. In the same profile, resolve the provider and query its status. Both recognize the plugin, and auth status reports configured.
3. Build the picker with `explicit_only` and no live provider refresh. Its authenticated/native provider row is missing.

Expected: classification uses the profile's authoritative auth result without exposing a secret, sharing credentials with another profile, or starting network I/O. A missing cache should still be treated as not configured. Prefer a read-only auth status hook for plugins whose full credential resolver might perform I/O. Never force those plugins to duplicate secrets in the environment or pool simply to be listed.

## B. Independent settings-only providers are grouped as one endpoint

Use the following synthetic settings:

```yaml
providers:
  example-alpha:
    models: [example-a]
  example-beta:
    models: [example-b]
```

Actual: `example-beta` is absent, and its models appear on the first provider's row. The row-building key consists of normalized endpoint URL, credential identity, API mode, and headers. When no endpoint or credential is present, distinct provider slugs can share that key.

Expected: only actual endpoint groups are coalesced. A URL-less settings-only entry should remain keyed by its own provider identity, without changing endpoint grouping for valid custom providers.

Workaround: an explicit `api_mode` and `models` declaration can separate the configuration row if it gives that row a distinct grouping key. It is neither proof of authentication nor a complete fix: providers sharing the same mode can still merge.

## Suggested regression matrix

- Bound-profile synthetic cache present vs absent; launch-profile credentials must not influence the routed profile.
- Two URL-less, keyless providers with the same mode retain independent model rows.
- Two aliases for the same real endpoint still group as before.
- No credential data in the picker payload, log, environment, or shared pool.
