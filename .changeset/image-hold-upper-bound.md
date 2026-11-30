---
"synapse": patch
---

Image requests are now held at an upper bound of what they can cost, so the hold never falls below the charge. GPT Image 2.5 and 2.6 (Sunburst and Flare) were held at `gpt-image-2`'s per-image table, about a quarter of what GPT Image 2.6 bills at low quality. Holds for the GPT Image 2 line now follow OpenAI's published output token calculator with 5% headroom, count every input image at high fidelity (the line always reads them that way), and bound the prompt by its byte length plus provider overhead.
