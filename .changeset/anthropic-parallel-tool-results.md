---
"synapse": patch
---

Keep every tool result when `/v1/messages` carries parallel tool calls

- A user message with several `tool_result` blocks (the reply to parallel tool calls) now reaches the model with all of its results, each with its own `tool_use_id`, content, and `is_error`, in order. Before, only the last result survived, so Anthropic refused the request for the tool calls left unanswered, and any text sent alongside the results was dropped
- Text and images sent alongside tool results are kept and follow the results in the same user message
- `tool_result` `content` may be an array of content blocks (text and images) as well as a string. Before, the array form was refused
- Requests reaching Anthropic from `/v1/chat/completions` send the results of one assistant turn as a single user message with a `tool_result` block per result, followed by any user text sent right after them
- An error result reaching an `OpenAI`-compatible model is sent as a `tool` message whose content starts with `Error: `, since `OpenAI` tool messages have no error flag. Tool message content sent to `OpenAI` is always a string (text parts joined, images dropped)
