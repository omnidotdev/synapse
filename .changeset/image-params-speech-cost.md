---
"synapse": patch
---

Image generations now send each model only the parameters it accepts, so GPT Image requests no longer fail upstream. `response_format` is never sent to a GPT Image model (it always returns base64); a caller that asks one for `url` gets the image as a `data:` URL. Sizes and qualities are mapped between GPT Image and DALL-E equivalents (`hd` is `high`, `standard` is `medium`, the DALL-E 3 portrait and landscape sizes map to the GPT Image sizes with the same orientation), and a value a model cannot take returns a clear `400` before any provider call or charge. No default size, quality, or response format is filled in any more.

Speech and image responses now carry the same cost headers as chat (`x-synapse-cost-usd`, `x-synapse-credits`, `x-synapse-provider-cost-usd`), equal to the wallet debit they settle, alongside `x-synapse-charge-id`.
