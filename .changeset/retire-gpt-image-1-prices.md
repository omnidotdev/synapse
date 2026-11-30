---
"synapse": patch
---

`gpt-image-1-mini` and `gpt-image-1.5` are no longer priced, now that OpenAI has shut them down (2026-12-01); a request for either is refused with a `400` naming its replacement (`gpt-image-2.6-flare` and `gpt-image-2.6-sunburst`). `input_fidelity`, which only `gpt-image-1.5` took, is no longer sent to any model.
