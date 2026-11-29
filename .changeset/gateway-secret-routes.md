---
"synapse": patch
---

Let synapse-api and Aether reach the gateway's secret-authenticated routes. `POST /internal/invalidate-key` and `POST /webhooks/entitlements` authenticate with the `x-gateway-secret` header, but API-key auth ran in front of them and refused every call that carried no Synapse key, so a revoked key stayed usable until the key cache expired and entitlement changes were never pushed. Both routes now skip API-key auth and are still refused without the right secret
