---
"synapse": minor
---

A request for a model its provider has retired is now refused with a `400` naming the provider's documented replacement (e.g. `model 'o3-mini' was retired by its provider on 2026-10-23; use 'gpt-5.6-sol' instead`), on chat, image, speech, transcription, and embedding routes, before any hold or provider call. Shutdown dates for OpenAI, Anthropic, and Google models live in one table, and tests fail if a priced or routable model's shutdown date has passed.

- Removed retired models: `o3-mini` and `claude-sonnet-4-5-20250929` from the routing config and Anthropic catalog; `gpt-image-1`, `dall-e-2`, and `dall-e-3` from image pricing and parameter rules.
- Added the GPT Image 2 line (`gpt-image-2`, `gpt-image-2.5-sunburst`, `gpt-image-2.5-flare`, `gpt-image-2.6-sunburst`, `gpt-image-2.6-flare`), the replacements for `gpt-image-1-mini` and `gpt-image-1.5` (which shut down 2026-12-01), at OpenAI's published rates. Their custom sizes and `xhigh`/`max` qualities have no published price yet and are refused.
- `input_fidelity` is now sent only to `gpt-image-1.5`, the one model documented to take it.
