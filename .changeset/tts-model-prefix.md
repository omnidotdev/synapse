---
"synapse": patch
---

Speech requests that name their model with its provider (`openai/tts-1`) no longer fail: the provider prefix is stripped before the model is sent upstream, as it already was for images.
