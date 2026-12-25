---
"synapse": patch
---

Apps that embed Synapse now keep the first part of a streamed tool call's arguments, so tool calls from model servers that send it together with the tool name no longer fail.
