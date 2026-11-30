---
"synapse": patch
---

Image edits are now translated per model exactly like generations: GPT Image edits map `standard`/`hd` quality to `medium`/`high` and the DALL-E 3 landscape and portrait sizes to the GPT Image sizes with the same orientation, and never forward `response_format` (a requested `url` comes back as a `data:` URL). DALL-E 2 edits take one image and its own sizes, with no quality sent. DALL-E 3 cannot edit images. A value a model cannot take returns a `400` before any hold or provider call.
