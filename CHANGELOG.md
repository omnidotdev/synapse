# synapse

## 0.2.3

### Patch Changes

- [#206](https://github.com/omnidotdev/synapse/pull/206) [`cbe8907`](https://github.com/omnidotdev/synapse/commit/cbe89070718194c285cd1337e53ed881ecdfc18f) Thanks [@coopbri](https://github.com/coopbri)! - Update dependencies with security fixes, covering encrypted connections, tool servers, and tracing.

- [#206](https://github.com/omnidotdev/synapse/pull/206) [`cbe8907`](https://github.com/omnidotdev/synapse/commit/cbe89070718194c285cd1337e53ed881ecdfc18f) Thanks [@coopbri](https://github.com/coopbri)! - Synapse no longer stops when a provider's streamed reply starts with a byte order mark.

## 0.2.2

### Patch Changes

- [#204](https://github.com/omnidotdev/synapse/pull/204) [`6c426ed`](https://github.com/omnidotdev/synapse/commit/6c426edee954763241c3aeb95a364ec6bd2e3ab8) Thanks [@coopbri](https://github.com/coopbri)! - Synapse now runs on older Linux systems, including Ubuntu 22.04 and Debian 12.

## 0.2.1

### Patch Changes

- [#202](https://github.com/omnidotdev/synapse/pull/202) [`1515c2b`](https://github.com/omnidotdev/synapse/commit/1515c2b650cfeb9107303901a3989ee69345a695) Thanks [@coopbri](https://github.com/coopbri)! - `synapse --version` now prints the installed version.

## 0.2.0

### Minor Changes

- [#195](https://github.com/omnidotdev/synapse/pull/195) [`c228445`](https://github.com/omnidotdev/synapse/commit/c2284456795da35ca01e80e90f0692230d5ddec1) Thanks [@coopbri](https://github.com/coopbri)! - Synapse can now keep prompts and responses sent through Omni's own products for people who turned on Help improve Omni's AI, and deletes them when they turn it off or delete their account.

- [#194](https://github.com/omnidotdev/synapse/pull/194) [`bc21386`](https://github.com/omnidotdev/synapse/commit/bc213869c2b569b32b44453ad792d76b05d19982) Thanks [@coopbri](https://github.com/coopbri)! - Requests to `/v1/messages` that route to Claude now pass through unchanged, so prompt caching, extended thinking, fallbacks, and beta features work. Usage is billed with cache reads and writes at their own rates.

### Patch Changes

- [#191](https://github.com/omnidotdev/synapse/pull/191) [`506ade3`](https://github.com/omnidotdev/synapse/commit/506ade3d80db9a1c9fe4e8505f369a3caec8ac47) Thanks [@coopbri](https://github.com/coopbri)! - Keep every tool result when `/v1/messages` carries parallel tool calls

  - A user message with several `tool_result` blocks (the reply to parallel tool calls) now reaches the model with all of its results, each with its own `tool_use_id`, content, and `is_error`, in order. Before, only the last result survived, so Anthropic refused the request for the tool calls left unanswered, and any text sent alongside the results was dropped
  - Text and images sent alongside tool results are kept and follow the results in the same user message
  - `tool_result` `content` may be an array of content blocks (text and images) as well as a string. Before, the array form was refused
  - Requests reaching Anthropic from `/v1/chat/completions` send the results of one assistant turn as a single user message with a `tool_result` block per result, followed by any user text sent right after them
  - An error result reaching an `OpenAI`-compatible model is sent as a `tool` message whose content starts with `Error: `, since `OpenAI` tool messages have no error flag. Tool message content sent to `OpenAI` is always a string (text parts joined, images dropped)

- [#200](https://github.com/omnidotdev/synapse/pull/200) [`9c581f5`](https://github.com/omnidotdev/synapse/commit/9c581f5730f72fe174445d19d113300c6e671146) Thanks [@coopbri](https://github.com/coopbri)! - Apps that embed Synapse can now tell when a streamed reply stopped at its length limit, instead of taking it for a complete one.

- [#197](https://github.com/omnidotdev/synapse/pull/197) [`ee9db1e`](https://github.com/omnidotdev/synapse/commit/ee9db1ed3ee5f1607a2a71b0d85c49da22a53947) Thanks [@coopbri](https://github.com/coopbri)! - Apps that embed Synapse now keep the first part of a streamed tool call's arguments, so tool calls from model servers that send it together with the tool name no longer fail.

- [#196](https://github.com/omnidotdev/synapse/pull/196) [`361da15`](https://github.com/omnidotdev/synapse/commit/361da1513b323693476a4ed06c23fbe261a64c51) Thanks [@coopbri](https://github.com/coopbri)! - The per-IP rate limit now honors `server.client_ip.trusted_hops` and falls back to the connecting address, so requests without a forwarded address are limited too.

## 0.1.1

### Patch Changes

- [#180](https://github.com/omnidotdev/synapse/pull/180) [`03f9d8e`](https://github.com/omnidotdev/synapse/commit/03f9d8ed24aebd41ff5218cbd640673d3af6e613) Thanks [@coopbri](https://github.com/coopbri)! - Pin Fractal's in-app assistant to Claude Sonnet 5.5 in production: Fractal's product-scoped keys may use only that model, at the fleet 2.0 retail margin, spending the workspace's pooled Omni credits, with no failover to another model or provider and no free-allowance model

## 0.1.0

### Minor Changes

- [#152](https://github.com/omnidotdev/synapse/pull/152) [`e57c774`](https://github.com/omnidotdev/synapse/commit/e57c7749e25b649a708fbdf023cfde526f113a60) Thanks [@coopbri](https://github.com/coopbri)! - Pass thinking and reasoning effort through to providers

  - `/v1/messages` accepts Anthropic `thinking` and `output_config` and sends them to Anthropic upstreams unchanged, so a caller can set adaptive thinking, the thinking display, `output_config.effort`, or structured output. Before, both were dropped and Claude models ran at their default effort
  - `/v1/chat/completions` accepts `reasoning_effort` and sends it to OpenAI-compatible upstreams. The effort level is translated across formats: an OpenAI `reasoning_effort` reaching an Anthropic model becomes `output_config.effort` (`none` and `minimal` map to `low`), and an Anthropic `effort` reaching an OpenAI model becomes `reasoning_effort` (`max` maps to `xhigh`)
  - Thinking tokens are billed: providers count them in output tokens, which the gateway meters and charges in full, streamed or not

- [#161](https://github.com/omnidotdev/synapse/pull/161) [`17b743d`](https://github.com/omnidotdev/synapse/commit/17b743d00a59629e255927eada71fc1275c69211) Thanks [@coopbri](https://github.com/coopbri)! - `POST /v1/messages` accepts the Synapse API key in the `x-api-key` header as well as `Authorization: Bearer`, so the default Anthropic SDK works against the gateway unchanged. The key gets the same `synapse_` prefix check and resolution as a Bearer key, a Bearer key wins when both are sent, the header is dropped after authentication so it is never forwarded upstream, and every other endpoint still requires `Authorization: Bearer`

- [#170](https://github.com/omnidotdev/synapse/pull/170) [`41565f8`](https://github.com/omnidotdev/synapse/commit/41565f89146d92c98c4ddbe89cd97add8421edf8) Thanks [@coopbri](https://github.com/coopbri)! - Reserve managed spend before serving it, fail closed when billing is down, and limit each account on its own

  - **Reserve, then settle.** Every managed (Omni-key) request on every endpoint (chat, streaming, embeddings, speech, transcription, images, paid MCP tools) now places a credit hold in Aether for its estimated cost before the provider is called, and settles the hold at the actual cost once served. Aether places a hold only when the spendable balance (the balance less holds in flight) covers it, atomically and across every gateway replica, so parallel requests can no longer each pass the same balance check and together spend past zero. A request that is never served releases its hold. Included allowance products (`myfi`, `backfeed`) keep their allowance check, with no hold
  - **Durable settlement.** A request's hold key is generated once and reused by every settlement attempt, so a retried charge lands exactly once. A settlement Aether cannot take is retried in the background through the hold's 15 minute lifetime, and a hold whose settlement never lands (the gateway restarted) is charged in full by Aether when it expires. A non-streamed completion runs to the end and is charged its actual usage even when the caller disconnects mid-call, and a speech, transcription, embedding, or image request cancelled mid-call is charged its reserved estimate, since the provider may already have billed it
  - **One charge per request.** A cascade bills its discarded first attempt and its escalation as one settlement, so a non-streamed response reports a single charge id in `x-synapse-charge-id`
  - **Fail closed.** With Aether unreachable, every managed request is refused with `503 billing_unavailable_error` ("AI is temporarily unavailable. Nothing was charged; try again in a few minutes.") instead of being served unbilled. `billing.wallet_fail_mode` is deprecated and ignored; `billing.fail_mode` now governs only the entitlement gate (BYOK). When the gate lets a request through under `degraded` (or `open`), it now carries the emergency (or free-tier) token limits, so the guardrails clamp it
  - **Every stream is billed.** A streamed completion is charged whenever it ends: at its normal end, when the client disconnects, or when the provider fails mid-stream. Without final usage it is billed for the prompt (the count Anthropic reports at `message_start`, otherwise the estimate) plus the output streamed so far, at four characters per token. A cascade's discarded first attempt is billed the same way, and a non-streamed response whose provider reports no usage is billed on the same estimate
  - **Bounded output.** A managed request without an output limit is given one (the caller's tier limit, or 4096) and its reservation is estimated on it. `max_completion_tokens` is accepted as an alias of `max_tokens`, and the limit is sent to `OpenAI` as `max_completion_tokens`, which its reasoning models require
  - **Per-account rate limits.** `server.rate_limit.per_entity` limits each authenticated billing identity (product and entity) on its own, and `server.rate_limit.max_concurrent_per_entity` caps the requests one identity may have in flight per replica (a stream counts until it ends; 429 beyond). An authenticated request is no longer counted against the per-IP limit, since products call from their own servers and one IP carries every user of a product. Production allows 60 requests a minute and 8 in flight per account, under the existing global limit
  - **MCP tools.** Tool access is deny by default: a server's tools are callable only when listed in its `access.allow`. A server can set `price_per_call_usd` for tools that run on Omni's own credentials: each call is reserved and charged as a `tool_call` to a managed billing identity, and BYOK, free, and anonymous callers get 402. A server can set `block_private_urls` to refuse calls whose arguments name a non-HTTP(S) URL or a loopback, private, link-local, cloud metadata, or cluster host. Stdio MCP servers now start with a cleared environment (only the basics they need to run plus their own `env` config), so they never inherit the gateway's provider keys or secrets. No MCP server is enabled in production (`fetch` and `brave_search` are off)

- [#168](https://github.com/omnidotdev/synapse/pull/168) [`7c775a1`](https://github.com/omnidotdev/synapse/commit/7c775a15360db2fab59391e3d583667f1b848c9c) Thanks [@coopbri](https://github.com/coopbri)! - Serve the card-verified free AI allowance on each product's free model

  A free account whose owner verified a card (Aether funding `cardVerified`) may now spend its wallet on chat, held to the product's `free_model` (Haiku 5.5 for Keystone, Facet, Beacon, and Creator) whatever model it asks for. Images, speech, embeddings, cascades, and products without a `free_model` stay paid-only, and an account without a verified card is refused exactly as before.

- [#169](https://github.com/omnidotdev/synapse/pull/169) [`a61ddd1`](https://github.com/omnidotdev/synapse/commit/a61ddd11e5cb3f5b3c7778a9bf4212e6c967ed16) Thanks [@coopbri](https://github.com/coopbri)! - A non-streamed managed response names its charges in `x-synapse-charge-id`: the idempotency keys of the wallet debits it settled, comma-separated (a cascade bills each attempt). A product can refund the charge for a call it could not use by these keys, through Aether's charge reversal. Absent when nothing was debited (BYOK, a zero cost, an included-allowance product, or a failed settlement).

- [#172](https://github.com/omnidotdev/synapse/pull/172) [`9024880`](https://github.com/omnidotdev/synapse/commit/9024880ed9ab4f5c184a70288a7f05e994922c08) Thanks [@coopbri](https://github.com/coopbri)! - Every request that spends the credit wallet now names its charge, so a product can refund a call it could not use:

  - Streamed chat (`/v1/chat/completions` and `/v1/messages`) carries `x-synapse-charge-id` in its initial response headers. The id is repeated at the end of the stream: an SSE comment line `: x-synapse-charge-id: <ids>` before `data: [DONE]`, or a `synapse_charge` event (`{"type":"synapse_charge","charge_ids":[...]}`) before `message_stop`. Standard SDKs skip both.
  - A stream is settled before its end is sent, so a reversal made right after it finishes finds the debit. Retry a reversal that answers not found a few times over about 10 seconds.
  - Image generations and edits carry the header and a top-level `charge_ids` array. Speech carries the header.
  - Non-streamed chat responses add a top-level `charge_ids` array to the existing header.
  - `synapse-client` returns charge ids: `ChatResponse.charge_ids`, `ImageResponse.charge_ids`, `chat_completion_stream_with_charges` (a `ChatStream` with `charge_ids` and `events`), and `synthesize_with_charges` (a `Speech` with `audio` and `charge_ids`).

  Two overcharges are fixed. A stream the provider fails partway is charged only what it delivered: the usage the provider reported, or otherwise the output streamed to the client, never the estimated prompt. An attempt whose model has no price of its own is charged its reported usage at the reserved model's price, not the whole reserved estimate.

- [#139](https://github.com/omnidotdev/synapse/pull/139) [`61b681b`](https://github.com/omnidotdev/synapse/commit/61b681bd0dfb55b14d833d4e91bac8bdc6d236e5) Thanks [@coopbri](https://github.com/coopbri)! - Price Claude 5 models for managed billing and refuse unpriced managed models at startup

  Adds managed prices for Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Opus 5, Sonnet 5, and Opus 4.8, and corrects Opus 4.6 ($5 / $25 per million tokens, was $15 / $75) and Haiku 4.5 ($1 / $5, was $0.80 / $4).

  A model profile can declare `long_context_pricing` (`above_input_tokens`, `input_per_mtok`, `output_per_mtok`) for providers that charge a higher rate once a prompt is long; the whole request is priced at that rate, as the provider bills it. Haiku 5.5 uses it above 100K prompt tokens.

  The gateway now refuses to start when a model of a managed provider has no input or output price (an omitted price used to read as $0 and bill nothing), or when its long-context rate is below its base rate. A test loads the production config through the same validation.

- [#145](https://github.com/omnidotdev/synapse/pull/145) [`2c0eb8c`](https://github.com/omnidotdev/synapse/commit/2c0eb8c71347dd2c719dda1f709ff32525965c3f) Thanks [@coopbri](https://github.com/coopbri)! - Add image edits (`POST /v1/images/edits`) for generating with reference images

  The endpoint takes the provider's multipart form (`model`, `prompt`, 1 to 16 `image[]` files, optional `mask`, `quality`, `size`, `n`, `input_fidelity`) and forwards every part to the provider unchanged, dropping only the provider prefix from `model`. Forms up to 64 MiB are accepted. The response has the same shape as generations, plus the provider's token `usage`.

  Edits bill like generations. A managed request is priced before the provider is called and spend-checked against the credit wallet, or against the included allowance meter for products that include AI in their tier, then charged with the product margin. A managed edit for a model without a published price is refused with 400. BYOK requests are never charged.

  Managed GPT Image prices, from the provider's published pricing (https://developers.openai.com/api/docs/pricing and the cost table in https://developers.openai.com/api/docs/guides/image-generation, read 2026-11-13), per million tokens:

  | Model              | Text input | Image input | Text output                      | Image output |
  | ------------------ | ---------- | ----------- | -------------------------------- | ------------ |
  | `gpt-image-1.5`    | $5.00      | $8.00       | $10.00                           | $32.00       |
  | `gpt-image-1-mini` | $2.00      | $2.50       | (not published, billed as image) | $8.00        |

  The charge comes from the token usage the provider reports, so reference images are billed as the image input tokens they actually cost. The pre-request estimate uses the published per-image output table (low / medium / high: $0.009 / $0.034 / $0.133 square and $0.013 / $0.05 / $0.2 portrait or landscape for `gpt-image-1.5`; $0.005 / $0.011 / $0.036 and $0.006 / $0.015 / $0.052 for `gpt-image-1-mini`) plus a worst-case input estimate per reference image (452 tokens, plus 6,240 at high input fidelity).

  Image generations with `gpt-image-1.5` or `gpt-image-1-mini` now use the same prices and are charged from reported usage instead of the flat per-size table.

  Image generations and edits also now:

  - refuse a request with 402 (`insufficient_credits_error`) when the credit wallet cannot cover it, instead of 400
  - serve a BYOK request on the caller's own provider key (registered for that provider, or forwarded in `X-Provider-API-Key`) and refuse it with 400 when there is none. Previously BYOK requests skipped billing but were served on the gateway's key, so they were free on Omni's account. Managed requests, and requests with no billing identity (billing off or self-hosted), keep the configured key

- [#142](https://github.com/omnidotdev/synapse/pull/142) [`a889fe8`](https://github.com/omnidotdev/synapse/commit/a889fe8e6d682f8f32c78bbf2b244f4cc3a70104) Thanks [@coopbri](https://github.com/coopbri)! - Bound AI included in a product's tier by its fair-use allowance instead of the credit wallet

  A product declared in `[billing.included_allowance_products]` (product to Aether usage meter, e.g. `myfi = "ai_credits"`) has every managed modality (chat, streaming, embeddings, speech, transcription, image generation) checked against that meter with the estimated cost in credits before the provider is called, and charged the actual cost in credits after. It never checks or deducts the pooled credit balance, and an exhausted allowance is refused with `402 allowance_exhausted_error`. Token and request meters record as before, and an unreachable Aether follows the configured `fail_mode` exactly like the credit check. Other products are unchanged. Prod declares myfi with a 2.0 margin.

- [`00444bd`](https://github.com/omnidotdev/synapse/commit/00444bdf85e9b9e0df8582e3c7f2146cb1f62097) Thanks [@coopbri](https://github.com/coopbri)! - Firing the synapse

  - Unified LLM routing across providers with automatic failover
  - MCP tool server aggregation and forwarding
  - Streaming and non-streaming completions
  - OpenAI-compatible API
  - Provider vault with encrypted key management
  - Intelligent routing strategies (threshold, cost, cascade, score, ONNX ML)
  - Circuit breaker failover with provider health tracking
  - Speech-to-text (Whisper, Deepgram) and text-to-speech (OpenAI, ElevenLabs)
  - Embeddings and image generation support
  - Input/output guardrails with PII detection
  - Response caching via Valkey
  - Distributed rate limiting with plan-aware enforcement
  - Billing integration with entitlement checks
  - OpenTelemetry tracing and metrics

- [#140](https://github.com/omnidotdev/synapse/pull/140) [`6b2eea2`](https://github.com/omnidotdev/synapse/commit/6b2eea271d18137d099e2bc977b4b5b3213ad1a5) Thanks [@coopbri](https://github.com/coopbri)! - Mark up embeddings, speech, and image usage like LLM usage

  Embeddings, speech-to-text, text-to-speech, and image generation charged managed usage at raw upstream cost with no margin. They now charge base cost times the same margin policy the LLM path uses (the billed product's margin for product-scoped keys, the plan or provider margin for the gateway's own traffic), for both the pre-request credit check and the deduction. Image generation usage events record the charged amount. `MarginPolicy` moves to `synapse-core` (still re-exported from `synapse-llm`), and `BillingIdentity` carries the key's plan.

- [#153](https://github.com/omnidotdev/synapse/pull/153) [`ba103f6`](https://github.com/omnidotdev/synapse/commit/ba103f66ef4a61f89d36d488396e2a85a29b97ce) Thanks [@coopbri](https://github.com/coopbri)! - Report what each LLM request cost

  - Non-streamed `/v1/chat/completions` and `/v1/messages` responses carry `x-synapse-cost-usd` (retail amount charged, after the product margin, rounded up to $0.0001 like the charge itself), `x-synapse-credits` (the same in $0.01 credits), and `x-synapse-provider-cost-usd` (upstream provider cost before the margin)
  - The same figures appear as a `synapse_cost` object (`cost_usd`, `credits`, `provider_cost_usd`) on the response's `usage`, and for streamed requests on the final usage: the usage chunk of an OpenAI-format stream and the `message_delta` usage of an Anthropic-format stream
  - The cost covers every billed attempt: a cache hit is costed like a served request, failover reports the model that served, and an escalated cascade reports both attempts. BYOK requests report zero; requests without a billing identity report nothing

- [#138](https://github.com/omnidotdev/synapse/pull/138) [`302573b`](https://github.com/omnidotdev/synapse/commit/302573b444f160542025b69a70dc05b36a108001) Thanks [@coopbri](https://github.com/coopbri)! - Mark up product-scoped usage by product, not by this gateway's plan names

  `tier_margins` is keyed by Synapse's own plan names, so a product-scoped request (for example a Facet "pro" user) picked up Synapse's "pro" margin instead of its own product's retail markup. Margins now resolve per product: product-scoped traffic uses `[billing.product_margins]` for its app id, falling back to `default_product_margin` (2.0), and never uses tier or provider margins. Synapse's own traffic resolves exactly as before.

  The billing section is now validated at startup (it previously never was): managed mode still requires a managed provider, and every margin must be a finite multiplier of at least 1.0, so a typo can never sell managed usage below cost.

- [#158](https://github.com/omnidotdev/synapse/pull/158) [`aa83cce`](https://github.com/omnidotdev/synapse/commit/aa83ccedabf67ebd5b583a89c8db800e40597188) Thanks [@coopbri](https://github.com/coopbri)! - Serve each product its model picker and default from the gateway

  - `[billing.products.<app>]` declares the chat models a product-scoped key may use (`models`, as `provider/model`) and its `default_model`. Every listed model must be priced in `[[llm.routing.models]]`, checked at boot
  - `GET /v1/models` lists exactly the calling product's models in policy order; any other key keeps seeing every model. Each entry adds a `synapse` object: `display_name`, `default`, `context_window`, and `credits_per_mtok` (`input`, `output`), the retail price in $0.01 credits with the caller's margin, from the same pricing table the gateway bills with (`null` when the caller is not billed for the model)
  - `model: "auto"` always works for a product with a policy: it resolves to the default, or routes among the product's own models when the product's tier has `smart_routing`. `fast`, `best`, and `cheap` without the entitlement resolve to the default too
  - A product key requesting a model outside its policy gets a 400 `invalid_request_error`, before any provider call or spend. Failover and cascade escalation never leave the product's models, and billing follows the model that served
  - `[[llm.routing.models]]` entries take an optional `display_name`
  - Production: model policies for keystone, facet, beacon, creator, and myfi; priced Claude Sonnet 4.6; smart routing thresholds moved to Claude Haiku 5.5 and Claude Sonnet 5.5

- [#138](https://github.com/omnidotdev/synapse/pull/138) [`302573b`](https://github.com/omnidotdev/synapse/commit/302573b444f160542025b69a70dc05b36a108001) Thanks [@coopbri](https://github.com/coopbri)! - Add product-scoped billing so one gateway can meter multiple products

  A provisioned API key can now carry its own `appId` and billing entity. When present, usage, credits, and entitlement checks resolve against that product (e.g. `facet`) and entity rather than the gateway's single configured app, letting downstream products delegate per-end-user AI billing to Synapse and Aether instead of keeping a local credit ledger. The Aether `appId` is now a per-call parameter on the billing client rather than a client-wide constant.

  The entitlement, usage, and token-limit cache is now keyed by product as well as entity, so a decision cached for a user in one product can never answer a check for the same user in another. The entitlement-change webhook accepts an optional `app_id` (or `product_id`) to invalidate one product; without it, the change clears that entity in every product, so a sender that does not name the product never leaves a stale grant behind.

  Fully backward compatible: a key without an `appId` falls back to the gateway's configured default app and bills its own user as a `user` entity, so existing single-product deployments are unchanged.

- [#177](https://github.com/omnidotdev/synapse/pull/177) [`96bdb43`](https://github.com/omnidotdev/synapse/commit/96bdb43178978fd046a641ecd9e92ce6f371c6f8) Thanks [@coopbri](https://github.com/coopbri)! - A request for a model its provider has retired is now refused with a `400` naming the provider's documented replacement (e.g. `model 'o3-mini' was retired by its provider on 2026-10-23; use 'gpt-5.6-sol' instead`), on chat, image, speech, transcription, and embedding routes, before any hold or provider call. Shutdown dates for OpenAI, Anthropic, and Google models live in one table, and tests fail if a priced or routable model's shutdown date has passed.

  - Removed retired models: `o3-mini` and `claude-sonnet-4-5-20250929` from the routing config and Anthropic catalog; `gpt-image-1`, `dall-e-2`, and `dall-e-3` from image pricing and parameter rules.
  - Added the GPT Image 2 line (`gpt-image-2`, `gpt-image-2.5-sunburst`, `gpt-image-2.5-flare`, `gpt-image-2.6-sunburst`, `gpt-image-2.6-flare`), the replacements for `gpt-image-1-mini` and `gpt-image-1.5` (which shut down 2026-12-01), at OpenAI's published rates. Their custom sizes and `xhigh`/`max` qualities have no published price yet and are refused.
  - `input_fidelity` is now sent only to `gpt-image-1.5`, the one model documented to take it.

- [#165](https://github.com/omnidotdev/synapse/pull/165) [`fb0fd6b`](https://github.com/omnidotdev/synapse/commit/fb0fd6b768d5a4c9ac610577bf9b317b66b828ff) Thanks [@coopbri](https://github.com/coopbri)! - Make wallet-billed managed AI safe through Aether outages and overdrafts

  Post-usage credit wallet debits are now sent as settlements (`settle: true`), so Aether records a served request's charge even when it takes the balance negative instead of refusing it and losing the charge. A debit Aether still refuses (an Aether that predates settlements) is logged once at error level with the app, entity, amount, idempotency key, and model needed to reconcile it, and is never retried.

  Managed requests billed to the pooled credit wallet now fail closed when Aether is unreachable during the pre-request balance check: they are refused with `503 billing_unavailable_error` instead of being served unbilled. This is configured by the new `billing.wallet_fail_mode` (default `closed`, set explicitly in prod). `billing.fail_mode` still governs the entitlement gate and included allowance products, and BYOK is unaffected. An Aether 4xx response no longer counts toward opening the billing circuit breaker, so a run of refused requests cannot fail every wallet-billed request closed.

  The pre-request cost estimate now counts image inputs, so vision requests are no longer underestimated: an inline image is priced at about width x height / 750 tokens after fitting a 2576 px long edge (Anthropic's documented formula, capped at 4784 tokens), and an image whose size cannot be read cheaply from its header is priced at that cap. Text estimation is unchanged.

- [#167](https://github.com/omnidotdev/synapse/pull/167) [`47dad5d`](https://github.com/omnidotdev/synapse/commit/47dad5db4766c87fbe663673ee26f91ced679295) Thanks [@coopbri](https://github.com/coopbri)! - Serve managed AI billed to the pooled credit wallet only to paying customers

  A free account costs nothing to create and the pooled credit wallet holds the free credit grants of every product, so free grants alone could be farmed across fresh accounts. A managed request billed to the wallet (every product outside `billing.included_allowance_products`, plus Synapse's own managed keys) is now refused before any provider call unless the entity is on a paid tier of the product (its `tier` entitlement is anything but `free`, so Omni platform workspaces on `team` stay eligible) or Aether's funding check reports it has bought credits. This applies to chat completions (streamed or not), messages, embeddings, image generation and edits, speech, and transcription.

  The refusal is `402` with the distinct error type `payment_required` and the message "AI generation uses Omni credits. Buy credits or upgrade your plan to start.", separate from `insufficient_credits_error`, which a paying customer still gets when their balance is short.

  The decision is cached per product and entity, five minutes for a paying customer (the balance check still runs on every request) and fifteen seconds otherwise, so a purchase or upgrade takes effect within seconds. A failure to reach Aether is never cached and follows `billing.wallet_fail_mode` (closed in production: `503 billing_unavailable_error`). Included allowance products and BYOK are not gated.

  The gate is controlled by the new `billing.wallet_requires_paying_customer` (default `true`, set explicitly in production).

### Patch Changes

- [#155](https://github.com/omnidotdev/synapse/pull/155) [`6c751b5`](https://github.com/omnidotdev/synapse/commit/6c751b508b8514361946c41cf302de7aee6cba2f) Thanks [@coopbri](https://github.com/coopbri)! - Update `agent-core` and `llm` to 1.3.8

  `agent-core` now compiles against `llm` 1.3.8 (its new tool `cache_control` field), so the `llm` 1.3.7 lock is lifted

- [#139](https://github.com/omnidotdev/synapse/pull/139) [`61b681b`](https://github.com/omnidotdev/synapse/commit/61b681bd0dfb55b14d833d4e91bac8bdc6d236e5) Thanks [@coopbri](https://github.com/coopbri)! - Bill streamed Anthropic usage and accept Claude 5 responses

  Streamed Anthropic responses forwarded only the first event converted from each upstream SSE event. The final `message_delta` converts to both a stop reason and the usage that metering and credit deduction read, so streamed usage was dropped. When that usage carried output tokens only, the event also failed to parse, losing the stop reason too. Every converted event is now forwarded, and output-only usage takes its input count from `message_start`.

  Claude 5 models think by default and reject parameters older models accept, so the gateway now:

  - ignores `thinking`, `redacted_thinking`, and other unknown content blocks, deltas, and stream events instead of failing to parse the response
  - drops `temperature` / `top_p` for models that reject sampling parameters (after the 4.6 generation, and Fable / Mythos)
  - sends a forced tool choice (`required` or a named function) as `auto` where it is rejected (Opus and Sonnet from 5.5, Fable / Mythos from 5.1)
  - sends `tool_choice: none` as `none` instead of `auto`
  - maps the `refusal` stop reason to `content_filter`, and `stop_sequence` / `model_context_window_exceeded` to their finish reasons

- [#157](https://github.com/omnidotdev/synapse/pull/157) [`213af8a`](https://github.com/omnidotdev/synapse/commit/213af8a35b3f0828779499586bbeb8526e0a6f27) Thanks [@coopbri](https://github.com/coopbri)! - Declare backfeed as an included-allowance product in production: its managed AI (feedback triage embeddings) is checked against and recorded on its `ai_credits` allowance meter at the fleet 2.0 margin, never the pooled credit wallet

- [#163](https://github.com/omnidotdev/synapse/pull/163) [`06db5af`](https://github.com/omnidotdev/synapse/commit/06db5afd1cacb8a6ef93d9a273f01e16e99a6bf0) Thanks [@coopbri](https://github.com/coopbri)! - Bare model ids resolve without relying on provider discovery: an id the gateway prices routes to its priced provider, and a first-party id routes to its vendor's provider by prefix (`claude-*` to Anthropic; `gpt-*`, `chatgpt-*`, `o1`/`o3`/`o4` to OpenAI; `gemini-*` to Google), preferring the provider named for the vendor over compatible ones. `claude-sonnet-5-5` and other current Claude ids no longer 404 for direct keys, and a prefix that names no provider (e.g. `moonshotai/kimi-k2.5`) resolves as part of the model id. The static Anthropic model list moves to the current lineup. Explicit `provider/model` requests still never fail over

- [#147](https://github.com/omnidotdev/synapse/pull/147) [`0256e75`](https://github.com/omnidotdev/synapse/commit/0256e752fc6b1f9eaea2406346e1fd8d2cfbd255) Thanks [@coopbri](https://github.com/coopbri)! - Bill the model that served a request, and read the resolved API key where it is stored

  - Failover and cascade escalation charged, metered, and reported usage against the model resolved before the request was sent, so a request that failed over to a pricier equivalent, or escalated to a stronger model, was billed at the cheaper model's price. The credit wallet or allowance charge, the Aether usage events, the dashboard usage report, and the response cache entry now all record the provider and model that actually served the response, streamed or not
  - The managed spend check is priced on the most expensive model the request can reach (the resolved model, its failover alternatives, and for a cascade the escalation model and its alternatives), so it never under-estimates a request that fails over or escalates. A managed request is never failed over or escalated to a model the gateway cannot price, since serving it would bill nothing
  - The auth middleware stored the resolved API key as `Arc<ResolvedKey>` while the LLM layer read `ResolvedKey`, so the lookup always missed: dashboard usage reports were never sent for LLM requests, and the response cache scope never included the API key. Both sides now read and write it through one accessor in `synapse-auth`. Plan-based margins for LLM usage now come from the billing identity, as they already did for every other modality

- [#141](https://github.com/omnidotdev/synapse/pull/141) [`be95d8e`](https://github.com/omnidotdev/synapse/commit/be95d8e89051174030427fa52398a6145b8015ca) Thanks [@coopbri](https://github.com/coopbri)! - Send Aether billing request bodies in camelCase so credit deducts and usage records carry their idempotency key and reference

- [#146](https://github.com/omnidotdev/synapse/pull/146) [`0d4e627`](https://github.com/omnidotdev/synapse/commit/0d4e62733104e27cca17fb2aa1c842d51eea9e17) Thanks [@coopbri](https://github.com/coopbri)! - Run BYOK requests on the caller's own provider key

  A BYOK request is not metered, but every modality sent it upstream on the gateway's configured provider key: LLM providers only honored the resolved key when `forward_authorization` was set (it never is), and embeddings, speech-to-text, and text-to-speech always used the configured key. A BYOK request was therefore served on the gateway's account at no cost to the caller. Now:

  - LLM providers always use the key resolved for the request: the caller's BYOK key, or the managed key for a managed request. Requests without a billing identity (billing off, self-host) and managed requests for a provider without a managed key keep the configured key
  - failover and cascade escalation resolve the key again for each provider they try, so a key is only ever sent to the provider it belongs to. A BYOK caller without a key for an alternate provider skips that alternate
  - embeddings, speech-to-text, and text-to-speech run a BYOK request on the caller's key for the target provider; managed requests and requests without a billing identity keep the configured key
  - a BYOK request for a provider the caller has no key for is refused with `400` before any upstream call, on every modality
  - a BYOK request to an AWS Bedrock provider is refused with `400`, since Bedrock authenticates with the gateway's AWS credentials and cannot carry a caller key
  - `forward_authorization` on an LLM provider is deprecated and has no effect. It still parses so existing configs keep loading, and the gateway logs a warning when it is set

- [#150](https://github.com/omnidotdev/synapse/pull/150) [`f85c7fa`](https://github.com/omnidotdev/synapse/commit/f85c7fa4700e2c763db919ccb94a1bd5e02426f8) Thanks [@coopbri](https://github.com/coopbri)! - Look up BYOK keys by the vendor a provider calls, not its configured name

  Speech-to-text looked up a BYOK caller's key under the gateway's provider name (`whisper`), but callers register keys under the vendor (`openai`), so every BYOK transcription was refused with a 400. Speech-to-text, text-to-speech, embeddings, and image generation now resolve the caller's key by the upstream vendor of the provider type (`openai` for Whisper, OpenAI TTS, embeddings, and images; `deepgram`; `elevenlabs`), whatever name the provider is configured under

- [#148](https://github.com/omnidotdev/synapse/pull/148) [`a8a94c9`](https://github.com/omnidotdev/synapse/commit/a8a94c946dd9fe5bb56acb7368ab336f5de5a164) Thanks [@coopbri](https://github.com/coopbri)! - Bill both attempts of an escalated cascade

  - A cascade that escalated discarded the initial model's response, and its usage with it, so the upstream cost of that first attempt was never billed. It is now billed at the initial model's price (usage events, the credit wallet or allowance charge, and the dashboard usage report), alongside the escalated response at the escalation model's price
  - The managed spend check for a cascade now covers both attempts: the most expensive model that may serve the first attempt plus the most expensive model that may serve the escalation
  - A failed escalation serves the initial model's complete response (billed once) instead of returning an error, and escalation failover never falls back to the model whose answer was just rejected

- [#160](https://github.com/omnidotdev/synapse/pull/160) [`1799a5f`](https://github.com/omnidotdev/synapse/commit/1799a5f5dfcb209dc9496d64c2f5de9a609f17d5) Thanks [@coopbri](https://github.com/coopbri)! - Creator's production model policy moves to current models: Claude Haiku 5.5 (default), Claude Sonnet 5.5, and GPT-4o mini, replacing Claude Sonnet 4.6, Claude Haiku 4.5, and GPT-4o. Claude Sonnet 4.6 stays priced for direct Synapse keys

- [#162](https://github.com/omnidotdev/synapse/pull/162) [`f2eb560`](https://github.com/omnidotdev/synapse/commit/f2eb560fbe81d7170553c2c9272190a3efe94992) Thanks [@coopbri](https://github.com/coopbri)! - Production failover moves to current, priced models ordered so the first fallback always crosses vendors: `frontier` (Claude Sonnet 5.5, GPT-4o, Kimi K2.5), `premium` (Claude Opus 5.5, GPT-4o), and `fast` (Claude Haiku 5.5, GPT-4o mini), replacing Claude Opus 4.6, the deprecated Claude Sonnet 4.5, and Claude Haiku 4.5. A config guard keeps retired model ids out of the config and retired or deprecated ones out of failover, routing, and product policies

- [#159](https://github.com/omnidotdev/synapse/pull/159) [`e9a9016`](https://github.com/omnidotdev/synapse/commit/e9a901640262fb651ccb02ec47faf217b31789fc) Thanks [@coopbri](https://github.com/coopbri)! - Production model policies move to current models: beacon offers Claude Haiku 5.5 (default), Sonnet 5.5, and Opus 5.5; facet offers Sonnet 5.5 (default) and Opus 5.5, dropping the Sonnet 4.5 fallback now that facet-api's fallback is Sonnet 5.5; myfi offers Claude Haiku 5.5 only, which its `auto` requests resolve to, replacing Haiku 4.5 and Opus 4.6

- [#143](https://github.com/omnidotdev/synapse/pull/143) [`c846240`](https://github.com/omnidotdev/synapse/commit/c8462401b18bd4607d6586c1a62db3e5a305a318) Thanks [@coopbri](https://github.com/coopbri)! - Round credit deductions up to the ledger precision so sub-$0.0001 requests are no longer charged $0

- [#164](https://github.com/omnidotdev/synapse/pull/164) [`205c534`](https://github.com/omnidotdev/synapse/commit/205c534e22153894c15bd2aae158178cacf18025) Thanks [@coopbri](https://github.com/coopbri)! - Drop Kimi K2.5 from production pricing and the `frontier` failover group: NVIDIA's catalog replaced `moonshotai/kimi-k2.5` with `moonshotai/kimi-k2.6`, so every request for it 404ed upstream. `frontier` is now Claude Sonnet 5.5 and GPT-4o. The config guard lists it as retired

- [#166](https://github.com/omnidotdev/synapse/pull/166) [`6ffaf08`](https://github.com/omnidotdev/synapse/commit/6ffaf089c951aeb137ba790d3ec0baf50b3e4aba) Thanks [@coopbri](https://github.com/coopbri)! - Production no longer configures the NVIDIA hosted API as an upstream: its terms allow trial use only. The managed gateway drops the `nvidia` provider and its managed key, so an explicit `nvidia/<model>` request now fails as an unknown provider. Self-hosted gateways can still point any OpenAI-compatible provider at their own endpoint. A config guard keeps trial-only upstreams out of the production config

- [#171](https://github.com/omnidotdev/synapse/pull/171) [`1dec7e3`](https://github.com/omnidotdev/synapse/commit/1dec7e3a40842b24c4e51088ff78a7d9b409ee20) Thanks [@coopbri](https://github.com/coopbri)! - Let synapse-api and Aether reach the gateway's secret-authenticated routes. `POST /internal/invalidate-key` and `POST /webhooks/entitlements` authenticate with the `x-gateway-secret` header, but API-key auth ran in front of them and refused every call that carried no Synapse key, so a revoked key stayed usable until the key cache expired and entitlement changes were never pushed. Both routes now skip API-key auth and are still refused without the right secret

- [#175](https://github.com/omnidotdev/synapse/pull/175) [`5404098`](https://github.com/omnidotdev/synapse/commit/54040989f29b64e7d13e3d466e7620db34be1755) Thanks [@coopbri](https://github.com/coopbri)! - Image edits are now translated per model exactly like generations: GPT Image edits map `standard`/`hd` quality to `medium`/`high` and the DALL-E 3 landscape and portrait sizes to the GPT Image sizes with the same orientation, and never forward `response_format` (a requested `url` comes back as a `data:` URL). DALL-E 2 edits take one image and its own sizes, with no quality sent. DALL-E 3 cannot edit images. A value a model cannot take returns a `400` before any hold or provider call.

- [#178](https://github.com/omnidotdev/synapse/pull/178) [`d1262e7`](https://github.com/omnidotdev/synapse/commit/d1262e766d50ea182fdb53f4b0bc4a7b0b1a2071) Thanks [@coopbri](https://github.com/coopbri)! - Image requests are now held at an upper bound of what they can cost, so the hold never falls below the charge. GPT Image 2.5 and 2.6 (Sunburst and Flare) were held at `gpt-image-2`'s per-image table, about a quarter of what GPT Image 2.6 bills at low quality. Holds for the GPT Image 2 line now follow OpenAI's published output token calculator with 5% headroom, count every input image at high fidelity (the line always reads them that way), and bound the prompt by its byte length plus provider overhead.

- [#176](https://github.com/omnidotdev/synapse/pull/176) [`6b47b98`](https://github.com/omnidotdev/synapse/commit/6b47b9899eb3abf9386fa43bc8be5a5bcbb82d14) Thanks [@coopbri](https://github.com/coopbri)! - Image edits follow each model's documented parameter support: `input_fidelity` is never sent to `gpt-image-1-mini` (it supports only `low`, its default), `moderation` is now accepted on GPT Image edits, and `partial_images` (meaningful only for streamed responses, which the gateway does not serve) is never forwarded.

- [#173](https://github.com/omnidotdev/synapse/pull/173) [`b85f991`](https://github.com/omnidotdev/synapse/commit/b85f99104f8a757ad3efb6bd83f232aab90e22ea) Thanks [@coopbri](https://github.com/coopbri)! - Image generations now send each model only the parameters it accepts, so GPT Image requests no longer fail upstream. `response_format` is never sent to a GPT Image model (it always returns base64); a caller that asks one for `url` gets the image as a `data:` URL. Sizes and qualities are mapped between GPT Image and DALL-E equivalents (`hd` is `high`, `standard` is `medium`, the DALL-E 3 portrait and landscape sizes map to the GPT Image sizes with the same orientation), and a value a model cannot take returns a clear `400` before any provider call or charge. No default size, quality, or response format is filled in any more.

  Speech and image responses now carry the same cost headers as chat (`x-synapse-cost-usd`, `x-synapse-credits`, `x-synapse-provider-cost-usd`), equal to the wallet debit they settle, alongside `x-synapse-charge-id`.

- [#170](https://github.com/omnidotdev/synapse/pull/170) [`41565f8`](https://github.com/omnidotdev/synapse/commit/41565f89146d92c98c4ddbe89cd97add8421edf8) Thanks [@coopbri](https://github.com/coopbri)! - `POST /internal/invalidate-key` also accepts `{ "keyHash": "<sha256 hex>" }`, so synapse-api can evict a revoked key from the gateway's key cache when it holds only the key's hash. A body with neither `key` nor a valid `keyHash` is refused with 400; the `x-gateway-secret` header is still required

- [#137](https://github.com/omnidotdev/synapse/pull/137) [`08b6750`](https://github.com/omnidotdev/synapse/commit/08b67507520c7355a959a3b706928ff3cc0b37c0) Thanks [@coopbri](https://github.com/coopbri)! - Refuse managed requests for models the gateway cannot price, and price on the resolved model

  Managed (Omni-key) usage was priced by looking up the raw requested model id in the price registry. The registry is keyed by bare model ids, so a provider-prefixed request (`anthropic/...`) or a virtual model (`auto`) never matched, priced at $0, and skipped the pre-request credit check, so a managed key with no balance was still served. A model with no price at all was also served and billed $0.

  The pre-request estimate now prices the resolved provider and model, so the credit check runs for every managed request. A managed request for a model with no price is rejected with a 400 before the provider is called, and the error tells the caller to bring their own key to use that model. Bring-your-own-key requests are unaffected.

- [#170](https://github.com/omnidotdev/synapse/pull/170) [`41565f8`](https://github.com/omnidotdev/synapse/commit/41565f89146d92c98c4ddbe89cd97add8421edf8) Thanks [@coopbri](https://github.com/coopbri)! - Price managed speech, transcription, embedding, and image requests per model, and refuse models without a published price

  Managed (Omni-key) requests on these endpoints were billed at one flat rate whatever the model, and image generation, speech, transcription, and embeddings served models with no price at all. Each endpoint now prices the requested model from the provider's published rates (https://developers.openai.com/api/docs/pricing, read 2026-11-28) and refuses a managed request for any other model with 400 (`invalid_request_error`) before the provider is called. Bring-your-own-key requests are unaffected and never charged.

  Speech (`/v1/audio/speech`), per million input characters:

  | Model             | Price                               |
  | ----------------- | ----------------------------------- |
  | `tts-1`           | $15.00                              |
  | `tts-1-hd`        | $30.00 (was billed at $15.00)       |
  | `gpt-4o-mini-tts` | about $20.15 (was billed at $15.00) |

  `gpt-4o-mini-tts` bills $0.60/M text tokens in and $12/M audio tokens out. The gateway only sees the input text, so the audio is approximated as 750 characters per minute of speech at the provider's estimate of 1,250 audio tokens (about $0.015) per minute. Input is now counted in characters, not bytes, so non-ASCII text is no longer over-charged. `ElevenLabs` models have no plan-independent price and are refused on managed billing.

  Transcription (`/v1/audio/transcriptions`) is charged on the audio the provider reports, not the upload size. The upload size (16 KB per second) is used only for the pre-request credit check, and the charge is trued up to the result:

  | Model                    | Charged on                                                                               |
  | ------------------------ | ---------------------------------------------------------------------------------------- |
  | `whisper-1`              | reported duration at $0.006/min, rounded up to the second                                |
  | `gpt-4o-transcribe`      | reported tokens: $6/M audio in, $2.50/M text in, $10/M out ($0.006/min if none reported) |
  | `gpt-4o-mini-transcribe` | reported tokens: $3/M audio in, $1.25/M text in, $5/M out ($0.003/min if none reported)  |

  To get the duration, `whisper-1` is now always asked for `verbose_json` and the GPT-4o transcription models for `json`. The gateway always answered `{ "text" }` JSON, so the caller's `response_format` is no longer forwarded (a `text`, `srt`, or `vtt` format previously failed to parse). Deepgram models have no plan-independent price and are refused on managed billing.

  Embeddings (`/v1/embeddings`), per million tokens: `text-embedding-3-small` $0.02, `text-embedding-3-large` $0.13 (was billed at $0.02), `text-embedding-ada-002` $0.10 (was billed at $0.02).

  Image generations (`/v1/images/generations`) refuse unpriced managed models like edits do. `gpt-image-1` is now priced ($5/M text in, $10/M image in, $40/M image out, charged from reported usage; estimated from the per-image table of $0.011 / $0.042 / $0.167 square and $0.016 / $0.063 / $0.25 portrait or landscape at low / medium / high), for generations and edits. DALL-E models keep their flat per-image prices, now per model: `dall-e-3` $0.04 standard square, $0.08 standard wide or HD square, $0.12 HD wide; `dall-e-2` $0.016 / $0.018 / $0.02 at 256 / 512 / 1024 px.

- [#149](https://github.com/omnidotdev/synapse/pull/149) [`90a094f`](https://github.com/omnidotdev/synapse/commit/90a094f0db18bac3c6b1ba725a548fbe8db86d50) Thanks [@coopbri](https://github.com/coopbri)! - Remove the unreachable JWT billing identity fallback

  The gateway authenticates by Synapse API key only: nothing validates a JWT or stores an authentication extension, and the API key middleware refuses any other bearer token, so the middleware that derived a billing identity from a JWT `sub` claim never ran. It is removed, and setting `[server.oauth]` now logs a boot warning that it has no effect

- [#179](https://github.com/omnidotdev/synapse/pull/179) [`3d06958`](https://github.com/omnidotdev/synapse/commit/3d0695890b82fc39e7d407bdb1dcac1ef14ed27c) Thanks [@coopbri](https://github.com/coopbri)! - `gpt-image-1-mini` and `gpt-image-1.5` are no longer priced, now that OpenAI has shut them down (2026-12-01); a request for either is refused with a `400` naming its replacement (`gpt-image-2.6-flare` and `gpt-image-2.6-sunburst`). `input_fidelity`, which only `gpt-image-1.5` took, is no longer sent to any model.

- [#154](https://github.com/omnidotdev/synapse/pull/154) [`e9b2d76`](https://github.com/omnidotdev/synapse/commit/e9b2d765e151d65fec16cc7a48fc435c57d97ec6) Thanks [@coopbri](https://github.com/coopbri)! - Build `synapse-client` with the `agent-core` feature against Omni's agent-core

  The workspace depended on the unrelated `agent-core` crate from crates.io (a TUI framework with no `provider`, `types`, or `error` modules), so `cargo build --all-features` failed. It now uses Omni's `agent-core` from `github.com/omnidotdev/agent-core`, the same source its consumers use, so the `LlmProvider` implementation unifies with theirs. `llm` stays locked at 1.3.7, since agent-core does not yet compile against 1.3.8

- [#144](https://github.com/omnidotdev/synapse/pull/144) [`be01bed`](https://github.com/omnidotdev/synapse/commit/be01bed43888ddee34528229b857481b0ab087b5) Thanks [@coopbri](https://github.com/coopbri)! - Scope the response cache to the caller, bill cache hits, and make caching opt-in

  The response cache keyed entries on the request alone and was consulted before provider resolution and the spend check, so:

  - an identical request from another tenant was answered with the first tenant's cached response
  - a cache hit skipped the credit and allowance checks and was never metered or charged, so an out-of-credits caller could replay cached responses free, and BYOK and managed responses were shared
  - requests without a `temperature` were cached by default, so "regenerate" returned the same output for an hour

  Now:

  - every cache key is derived from a tenant scope (product, billing entity, managed or BYOK, and the API key), and a key cannot be built without one; requests with no identity are never cached
  - the cache is consulted only after the same checks a live request gets, so a hit for a caller out of credits or allowance is refused with `402`
  - a hit is billed exactly like a served request at the cached response's token usage: usage events, the credit deduct or allowance charge (each with a fresh idempotency key), and the dashboard usage report. The caller receives the full value of the response, so the cache is a latency and gateway cost optimization, never a free tier
  - caching is opt-in per request with the `x-synapse-cache: true` header; temperature is no longer a signal, since current models are nondeterministic even at temperature 0 and products expect a fresh answer on regenerate. The `[cache]` config switch is unchanged
  - entries use a new key version, so every entry written by the previous derivation is ignored

- [#174](https://github.com/omnidotdev/synapse/pull/174) [`037e93d`](https://github.com/omnidotdev/synapse/commit/037e93d499ed21147951fcff661d060d3f8cf44f) Thanks [@coopbri](https://github.com/coopbri)! - Speech requests that name their model with its provider (`openai/tts-1`) no longer fail: the provider prefix is stripped before the model is sent upstream, as it already was for images.

- [#151](https://github.com/omnidotdev/synapse/pull/151) [`efc4eea`](https://github.com/omnidotdev/synapse/commit/efc4eea011976994638e5edd01f034dad92722ea) Thanks [@coopbri](https://github.com/coopbri)! - Accept uploads up to the stated limits

  - Speech-to-text read uploads up to 32 MiB but rebuilt the request without its extensions before parsing the multipart form, so axum's 2 MiB default applied and any audio file over 2 MiB failed. The route now carries a 32 MiB body limit and the limit survives into multipart parsing
  - Chat completions and messages used axum's 2 MiB default, refusing ordinary multimodal requests with inline base64 images. Both now accept bodies up to 32 MiB, and the guardrail inspection buffer uses the same limit (it refused anything over 10 MiB)

- [#156](https://github.com/omnidotdev/synapse/pull/156) [`d918c80`](https://github.com/omnidotdev/synapse/commit/d918c80d0e1f6469ab503b0ef38701c8842a1a4c) Thanks [@coopbri](https://github.com/coopbri)! - Deliver every usage report to synapse-api, for every billed modality, at sub-cent precision

  - Usage reports never landed: a key outside a workspace serialized `workspaceId: null`, which synapse-api's body schema rejects with a 422, and the reporter only treated transport errors as failures, so every rejected batch was silently counted as delivered. An absent workspace is now omitted, each event carries an `eventId` (retries record once) and its served time `occurredAt`, and the reporter checks the response: a rejected batch (4xx) is logged as an error and dropped, a transient failure (5xx, 401, 408, 429, unreachable) is re-queued
  - Every modality reports what it served through one request extension (`synapse_core::UsageReportSink`, installed by the auth middleware for the resolved key): completions, embeddings, speech-to-text, text-to-speech, image generation, and image edits, each with its `modality` (the charge's Aether reference type). Embeddings, speech, and image spend was charged in Aether but never reported, so it could not reconcile
  - The reported cost is exactly what Aether was charged (rounded up to the ledger's $0.0001), in cents to two places, instead of an estimate rounded to whole cents
  - Speech-to-text, text-to-speech, embeddings, and image generation resolve their provider margin by the vendor the provider calls (`openai` for Whisper), like their BYOK key, instead of the configured provider name. Production prices are unchanged: the `openai` managed-provider margin is 1.0, the same as the fallback the unmatched name `whisper` got
  - Image generation no longer accepts a provider key in the `X-Provider-API-Key` header for BYOK requests; like every other endpoint, BYOK runs only on the key registered with `setProviderKey`
