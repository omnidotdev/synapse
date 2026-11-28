---
"synapse": patch
---

Price managed speech, transcription, embedding, and image requests per model, and refuse models without a published price

Managed (Omni-key) requests on these endpoints were billed at one flat rate whatever the model, and image generation, speech, transcription, and embeddings served models with no price at all. Each endpoint now prices the requested model from the provider's published rates (https://developers.openai.com/api/docs/pricing, read 2026-11-28) and refuses a managed request for any other model with 400 (`invalid_request_error`) before the provider is called. Bring-your-own-key requests are unaffected and never charged.

Speech (`/v1/audio/speech`), per million input characters:

| Model | Price |
| --- | --- |
| `tts-1` | $15.00 |
| `tts-1-hd` | $30.00 (was billed at $15.00) |
| `gpt-4o-mini-tts` | about $20.15 (was billed at $15.00) |

`gpt-4o-mini-tts` bills $0.60/M text tokens in and $12/M audio tokens out. The gateway only sees the input text, so the audio is approximated as 750 characters per minute of speech at the provider's estimate of 1,250 audio tokens (about $0.015) per minute. Input is now counted in characters, not bytes, so non-ASCII text is no longer over-charged. `ElevenLabs` models have no plan-independent price and are refused on managed billing.

Transcription (`/v1/audio/transcriptions`) is charged on the audio the provider reports, not the upload size. The upload size (16 KB per second) is used only for the pre-request credit check, and the charge is trued up to the result:

| Model | Charged on |
| --- | --- |
| `whisper-1` | reported duration at $0.006/min, rounded up to the second |
| `gpt-4o-transcribe` | reported tokens: $6/M audio in, $2.50/M text in, $10/M out ($0.006/min if none reported) |
| `gpt-4o-mini-transcribe` | reported tokens: $3/M audio in, $1.25/M text in, $5/M out ($0.003/min if none reported) |

To get the duration, `whisper-1` is now always asked for `verbose_json` and the GPT-4o transcription models for `json`. The gateway always answered `{ "text" }` JSON, so the caller's `response_format` is no longer forwarded (a `text`, `srt`, or `vtt` format previously failed to parse). Deepgram models have no plan-independent price and are refused on managed billing.

Embeddings (`/v1/embeddings`), per million tokens: `text-embedding-3-small` $0.02, `text-embedding-3-large` $0.13 (was billed at $0.02), `text-embedding-ada-002` $0.10 (was billed at $0.02).

Image generations (`/v1/images/generations`) refuse unpriced managed models like edits do. `gpt-image-1` is now priced ($5/M text in, $10/M image in, $40/M image out, charged from reported usage; estimated from the per-image table of $0.011 / $0.042 / $0.167 square and $0.016 / $0.063 / $0.25 portrait or landscape at low / medium / high), for generations and edits. DALL-E models keep their flat per-image prices, now per model: `dall-e-3` $0.04 standard square, $0.08 standard wide or HD square, $0.12 HD wide; `dall-e-2` $0.016 / $0.018 / $0.02 at 256 / 512 / 1024 px.
