---
"synapse": minor
---

Every request that spends the credit wallet now names its charge, so a product can refund a call it could not use:

- Streamed chat (`/v1/chat/completions` and `/v1/messages`) carries `x-synapse-charge-id` in its initial response headers. The id is repeated at the end of the stream: an SSE comment line `: x-synapse-charge-id: <ids>` before `data: [DONE]`, or a `synapse_charge` event (`{"type":"synapse_charge","charge_ids":[...]}`) before `message_stop`. Standard SDKs skip both.
- A stream is settled before its end is sent, so a reversal made right after it finishes finds the debit. Retry a reversal that answers not found a few times over about 10 seconds.
- Image generations and edits carry the header and a top-level `charge_ids` array. Speech carries the header.
- Non-streamed chat responses add a top-level `charge_ids` array to the existing header.
- `synapse-client` returns charge ids: `ChatResponse.charge_ids`, `ImageResponse.charge_ids`, `chat_completion_stream_with_charges` (a `ChatStream` with `charge_ids` and `events`), and `synthesize_with_charges` (a `Speech` with `audio` and `charge_ids`).

Two overcharges are fixed. A stream the provider fails partway is charged only what it delivered: the usage the provider reported, or otherwise the output streamed to the client, never the estimated prompt. An attempt whose model has no price of its own is charged its reported usage at the reserved model's price, not the whole reserved estimate.
