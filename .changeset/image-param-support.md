---
"synapse": patch
---

Image edits follow each model's documented parameter support: `input_fidelity` is never sent to `gpt-image-1-mini` (it supports only `low`, its default), `moderation` is now accepted on GPT Image edits, and `partial_images` (meaningful only for streamed responses, which the gateway does not serve) is never forwarded.
