<div align="center">
  <h1 align="center">🧠 Synapse</h1>

[Website](https://synapse.omni.dev) | [Docs](https://docs.omni.dev/products/synapse) | [Feedback](https://github.com/omnidotdev/synapse-stack/issues) | [Discord](https://discord.gg/omnidotdev) | [X](https://x.com/omnidotdev)

</div>

**Synapse** is a unified AI router for LLM, embeddings, image generation, MCP, STT, and TTS. Configure your provider keys once, then point any OpenAI or Anthropic SDK at your Synapse instance. Synapse handles provider selection, automatic failover, smart routing, rate limiting, MCP aggregation, and usage metering across LLM, embedding, image, STT, and TTS providers.

## Installation

| Platform | Channel | Command / Link |
| --- | --- | --- |
| All | [GitHub Releases](https://github.com/omnidotdev/synapse/releases) | Download from releases page |
| All | [crates.io](https://crates.io/crates/synapse) | `cargo install synapse` |
| macOS / Linux | [Homebrew](https://github.com/omnidotdev/homebrew-tap/blob/master/Formula/synapse.rb) | `brew install omnidotdev/tap/synapse` |
| Arch Linux | [AUR](https://aur.archlinux.org/packages/omnidotdev-synapse) / [AUR (bin)](https://aur.archlinux.org/packages/omnidotdev-synapse-bin) | `paru -S omnidotdev-synapse` or `paru -S omnidotdev-synapse-bin` |
| Docker | [GHCR](https://ghcr.io/omnidotdev/synapse) | `docker pull ghcr.io/omnidotdev/synapse:latest` |

### Build from source

```bash
git clone https://github.com/omnidotdev/synapse
cd synapse
cargo build --release
# Binary will be at target/release/synapse
```

## Quick Start

### 1. Configure

Create `synapse.toml`:

```toml
[server]
listen_address = "0.0.0.0:6000"

[llm.providers.anthropic]
type = "anthropic"
api_key = "{{ env.ANTHROPIC_API_KEY }}"

[llm.providers.openai]
type = "openai"
api_key = "{{ env.OPENAI_API_KEY }}"
```

API keys support `{{ env.VAR }}` template syntax for environment variable substitution. See `config/synapse.dev.toml` for a full development configuration.

### 2. Run

```bash
synapse --config synapse.toml
```

### 3. Send a request

```bash
# OpenAI-compatible
curl http://localhost:6000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Works with existing OpenAI and Anthropic SDKs, just point `base_url` at your Synapse instance.

### Anthropic passthrough

`POST /v1/messages` is a native passthrough when the model resolves to an Anthropic upstream. The request body is forwarded unchanged (only `model` is rewritten, and only when routing resolved a different upstream model id) with the `anthropic-version` and `anthropic-beta` request headers, and the response is returned unchanged, SSE bytes included. Prompt caching (`cache_control`, array `system`), extended thinking, `output_config`, `fallbacks`, tool fields such as `strict` and `eager_input_streaming`, and beta features all reach Anthropic as sent. No other client header is forwarded, and the upstream key is always the managed or BYOK key Synapse resolved for the request.

Auth, rate limits, guardrails, model routing, and telemetry apply as usual. Usage is read from the upstream response (JSON or SSE, whichever the upstream sent) and metered like any other request. Cache writes (`cache_creation_input_tokens`) are priced at 1.25x the model's input rate (2x for the one hour cache) and cache reads (`cache_read_input_tokens`) at 0.1x. Web search requests (`server_tool_use.web_search_requests`) are billed per use at `[llm.server_tools] web_search_usd_per_request` (for example `0.01`).

Managed keys (billed to Omni's provider key) are limited to what the gateway can meter: requests for the web search tool (until a price is configured; its `max_uses` is held up front), code execution, MCP servers, a `service_tier` other than `auto` or `standard_only`, a non-standard `speed`, an `inference_geo` other than `global`, or an `anthropic-beta` that changes the price or enables an unbilled feature (`context-1m`, `files-api`, `code-execution`, `mcp-client`, `fast-mode`, `skills`) are refused with a 400. BYOK requests forward every beta flag and tool. Request bodies that repeat a field at any depth, or whose `max_tokens` is not a whole number, are refused.

Upstream request errors (400, 413, 422, 429, 529) are returned with their status and body; on a managed key, authentication, permission, billing (by status or error type), and other upstream failures are returned as a generic 502 or 503 with the detail logged. A 429, 529, or 5xx that asks to be retried within 10 seconds is retried once on the same provider before the caller sees anything; a passthrough is never failed over to another provider and bypasses the opt-in response cache. A request that resolves to any other provider is translated to that provider's API as before.

## AI Training Samples

Omni users can turn on "Help improve Omni's AI" for their account (it is off by default). Synapse keeps the prompts and responses of those users only, and deletes them when the user turns the setting off or deletes their account.

### What products send

A product calling `/v1/messages` or `/v1/chat/completions` on behalf of a signed-in user forwards that user's own Gatekeeper access token in the `x-omni-user-token` header, alongside its Synapse API key:

```sh
curl https://synapse.omni.dev/v1/messages \
  -H "Authorization: Bearer $SYNAPSE_API_KEY" \
  -H "x-omni-user-token: $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "max_tokens": 512, "messages": [{"role": "user", "content": "Hello"}]}'
```

Only calls made with a key provisioned for an Omni product listed in `AI_SAMPLES_APP_IDS` (the key's app id) are ever captured. A direct customer's key, a third-party app's key, or any other product's key is never captured, whatever header it sends. The product may send the header on every request for a signed-in user (Synapse decides), or only for users whose own userinfo says they opted in. Omit it for requests that are not made for a user (background jobs, system prompts). The header never affects the response, is removed before the request reaches any model provider, and is never logged or stored.

### How consent is checked

Consent is never taken from the request body or from a product. A JWT must carry a valid Gatekeeper `EdDSA` (Ed25519) signature, issuer, and expiry, and its `https://manifold.omni.dev/@omni/claims/ai_training` claim must be `true`. Synapse then confirms the claim live at Gatekeeper's userinfo endpoint (an opaque token is checked there alone), so a withdrawal takes effect before the token expires. Decisions are cached for about a minute. Verification and storage run in the background after the response, so capture never slows down or fails a request.

### What is stored

One JSON object per successful completion (streamed or not), at `v1/{user id}/{YYYY}/{MM}/{DD}/{id}.json` in a private bucket:

```json
{
  "schema": "omni-ai-sample/v1",
  "id": "4f0c...",
  "subject": "<user id>",
  "product": "facet",
  "model": "claude-sonnet-5-5",
  "endpoint": "messages",
  "capturedAt": "2026-12-18T09:08:07Z",
  "prompt": { "system": "...", "messages": [], "tools": [] },
  "output": { "content": [], "stopReason": "end_turn" }
}
```

`output` is `{ "message", "finishReason" }` for `chat.completions`. Images, audio, files, and documents in the prompt are replaced with a placeholder such as `{"type":"image","omitted":true}`, and extended thinking is left out of both the prompt and the output. A request served through the [Anthropic passthrough](#anthropic-passthrough) is captured the same way, from the body it forwarded and the response Anthropic sent back (JSON or SSE), without changing a byte the caller receives. Nothing else is kept: no API keys, IP addresses, headers, or billing data. Failed requests, streams that end early, and samples over 1 MiB are skipped. A prompt is copied only up to 1 MiB (media is never copied, only its placeholder), a request body over 8 MiB is never copied at all, whether sent with a `Content-Length` or chunked, and an exchange whose prompt and output together exceed 1 MiB is never queued.

### Erasure

Vortex delivers consent and account events to `POST /webhooks/ai-samples` (CloudEvents envelope mode). Each delivery must carry `X-Vortex-Timestamp` (Unix seconds) and `X-Vortex-Signature-V2` (HMAC-SHA256 hex of `<timestamp>.<raw body>`); a missing or wrong signature, or a timestamp more than five minutes from the gateway's clock, answers `401`. A `platform.consent.changed` event withdrawing `ai_training`, or a `gatekeeper.user.deleted` event, deletes every sample of that user, then records a second pass in the bucket (under `erasures/`) that runs two minutes later (or the consent cache lifetime plus a minute, if longer) to catch a capture that was still in progress. The second pass is retried every 30 seconds until it succeeds, across restarts. A storage error answers `500` so the delivery is retried.

### Configuration

Set in the `[ai_samples]` section of the config (see `config/synapse.prod.toml`). Capture is off unless all of storage, `GATEKEEPER_URL`, the webhook secret, and `AI_SAMPLES_APP_IDS` are set; Synapse boots normally without them.

| Variable | Purpose |
| --- | --- |
| `AI_SAMPLES_S3_ENDPOINT` | S3-compatible endpoint (path-style), e.g. `http://rustfs:9000` |
| `AI_SAMPLES_S3_BUCKET` | Private bucket the samples are written to |
| `AI_SAMPLES_S3_ACCESS_KEY_ID` | Bucket access key id |
| `AI_SAMPLES_S3_SECRET_ACCESS_KEY` | Bucket secret access key |
| `AI_SAMPLES_S3_REGION` | Signing region (optional, default `us-east-1`) |
| `AI_SAMPLES_WEBHOOK_SECRET` | HMAC secret of the Vortex erasure subscription |
| `AI_SAMPLES_APP_IDS` | Comma-separated app ids of the Omni products whose calls may be captured, e.g. `facet` |
| `GATEKEEPER_URL` | Gatekeeper base URL, e.g. `https://identity.omni.dev` (also the expected token issuer) |
| `OMNI_CLAIMS_NAMESPACE` | Consent claim namespace (optional, default `https://manifold.omni.dev/@omni/claims`) |

## Development

### Prerequisites

- [Rust](https://rustup.rs) 1.94+
- [Bun](https://bun.sh) 1.0+

### Commands

```sh
cargo build          # Build
cargo run -- --help  # Run
cargo test           # Test
cargo clippy         # Lint
```

### Version Syncing

This project uses a dual-package setup (Rust crate + npm package) with automated version synchronization:

- **Source of truth**: `package.json` holds the canonical version, and is used for Changesets
- **Sync script**: `scripts/syncVersion.ts` propagates the version to `Cargo.toml`
- **Changesets**: Manages version bumps and changelog generation

The sync script runs automatically during the release process via the `version` npm script:

```sh
bun run version  # syncs `package.json` version -> `Cargo.toml`
```

### CI/CD

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| `test.yml` | Push/PR to `master` | Runs fmt, clippy, and tests |
| `sync.yml` | PR to `master` | Validates version sync, fmt, clippy, test, build |
| `release.yml` | Push to `master` | Creates releases via Changesets, builds multi-platform binaries |

### Release Process

1. Create a changeset: `bun changeset`
2. Push to `master`
3. Changesets action creates a "Version Packages" PR
4. Merge the PR to trigger a release with binaries for:
   - `x86_64-unknown-linux-gnu`
   - `aarch64-unknown-linux-gnu`
   - `x86_64-apple-darwin`
   - `aarch64-apple-darwin`
5. **Manually** publish to crates.io: `cargo publish`

## Docker

Build and run with Docker:

```sh
docker build -t synapse .
docker run -p 6000:6000 synapse
```

## Ecosystem

- **[Beacon](https://github.com/omnidotdev/beacon)** routes its LLM, STT/TTS, and tool execution through Synapse
- **[Omni CLI](https://github.com/omnidotdev/cli)**: Agentic CLI for the Omni ecosystem
- **[Omni Terminal](https://github.com/omnidotdev/terminal)**: GPU-accelerated terminal emulator built to run everywhere
- **[Aether](https://github.com/omnidotdev/aether)** handles billing metering for managed and credit billing modes
- **[Warden](https://github.com/omnidotdev/warden)** enforces authorization on management endpoints

## License

The code in this repository is licensed under Apache 2.0, &copy; [Omni LLC](https://omni.dev). See [LICENSE.md](LICENSE.md) for more information.
