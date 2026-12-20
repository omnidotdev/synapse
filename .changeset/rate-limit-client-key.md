---
"synapse": patch
---

The per-IP rate limit now honors `server.client_ip.trusted_hops` and falls back to the connecting address, so requests without a forwarded address are limited too.
