---
"synapse": minor
---

Requests to `/v1/messages` that route to Claude now pass through unchanged, so prompt caching, extended thinking, fallbacks, and beta features work. Usage is billed with cache reads and writes at their own rates.
