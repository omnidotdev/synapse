---
"synapse": patch
---

`POST /internal/invalidate-key` also accepts `{ "keyHash": "<sha256 hex>" }`, so synapse-api can evict a revoked key from the gateway's key cache when it holds only the key's hash. A body with neither `key` nor a valid `keyHash` is refused with 400; the `x-gateway-secret` header is still required
