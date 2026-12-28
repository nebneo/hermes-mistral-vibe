# Mistral vision model declarations

Hermes decides whether an attached image is sent natively or reduced to a text
path before the provider sees the request. This plugin therefore declares
`model_capabilities.supports_vision` for exact API model IDs; it does not infer
vision support from a model-name prefix or a provider-wide flag.

## Inclusion rule

An ID is listed only when both are true:

1. Mistral's public model documentation explicitly lists that exact string as
   an **API model ID** (not merely an alias) and documents **Image** input.
2. The authenticated `GET https://api.mistral.ai/v1/models` response for the
   Vibe account reports `capabilities.completion_chat: true` and
   `capabilities.vision: true` for that same ID.

Undocumented Vibe CLI endpoints, unlisted aliases, account-only models, and
conflicting documentation stay undeclared. An undeclared ID follows Hermes'
existing fail-closed `text` path; it is not an assertion that Mistral lacks
vision support.

## Verified on 2026-12-28

| Exact API model ID | Public documentation |
| --- | --- |
| `deepseek-v4-1-flash-1017` | https://docs.mistral.ai/models/deepseek-v4-flash-1017 |
| `magistral-medium-latest` | https://docs.mistral.ai/models/magistral-medium-1-2-25-09 |
| `ministral-14b-2512` | https://docs.mistral.ai/models/ministral-3-14b-25-12 |
| `ministral-14b-latest` | same |
| `ministral-3b-2512` | https://docs.mistral.ai/models/ministral-3-3b-25-12 |
| `ministral-3b-latest` | same |
| `ministral-8b-2512` | https://docs.mistral.ai/models/ministral-3-8b-25-12 |
| `ministral-8b-latest` | same |
| `mistral-5-flash` | https://docs.mistral.ai/models/mistral-5-flash |
| `mistral-5-0-flash` | same |
| `mistral-5-nano` | https://docs.mistral.ai/models/mistral-5-nano |
| `mistral-5-0-nano` | same |
| `mistral-large-2512` | https://docs.mistral.ai/models/mistral-large-3-25-12 |
| `mistral-large-4` | https://docs.mistral.ai/models/mistral-large-4-0 |
| `mistral-large-4-0` | same |
| `mistral-large-latest` | same |
| `mistral-medium-3-5` | https://docs.mistral.ai/models/mistral-medium-3-5-26-04 |
| `mistral-medium-latest` | same |
| `mistral-small-2603` | https://docs.mistral.ai/models/mistral-small-4-0-26-03 |
| `mistral-small-latest` | same |
| `zai-glm-5-3-flash` | https://docs.mistral.ai/models/zai-glm-5-3-flash |

The live account check returned HTTP 200. Its response contained 29 chat IDs
with `vision: true`; only the 21 above also met the exact public-doc rule.
No credential or account-catalog response is committed.

Scope: these declarations cover ordinary Chat Completions IDs. The separate
`mistral-vibe-cli-latest` fallback endpoint remains undeclared until its image
message contract is documented and tested with a real request. The routing and
transport tests use synthetic HTTP only; installing this change still requires
a real image-inference test before claiming end-to-end vision support.

Not declared despite appearing in one source:

- `mistral-medium`, `mistral-medium-3`, `mistral-medium-3.5`,
  `mistral-medium-2604`: no exact API-ID documentation matched; do not guess from
  similarly named models. (`mistral-medium-3-5` is explicitly documented and
  included.)
- `magistral-small-latest`, `ministral-3-14b-25-12`, Vibe CLI model IDs, and
  other account-only IDs: no matching exact public API-ID declaration.
- `zai-glm-5-4`: the account catalog and local models.dev cache say image, but
  the fetched public page's structured overview says Text input while its prose
  says images. The conflict is unresolved, so it stays fail-closed.

## Maintenance

Recheck both sources before adding, renaming, or removing an ID. Do not replace
this allowlist with `models_dev_id='mistral'`: that shares a third-party
catalog namespace with this account-only relay and can declare IDs the account
does not serve. Do not dynamically mutate `model_capabilities` during image
lookup; upstream issue #12 specifically calls for maintainer approval before
that design.

Run the offline suite with the Hermes source checkout:

```sh
HERMES_SOURCE=/path/to/hermes-agent python3 run_tests.py
```

`tests/test_vision.py` uses Hermes' actual `get_model_capabilities()` and
`decide_image_input_mode()` functions, verifies unknown IDs remain on `text`,
checks that vision lookup performs no network request, and confirms the guarded
client preserves image content parts. These are offline contract tests, not a
live paid image-inference test.
