//! Type conversion and embedded backend logic
//!
//! Convert between synapse-client's OpenAI-compatible wire types
//! and synapse-llm's internal canonical types

use std::pin::Pin;

use futures::stream::{Stream, StreamExt};
use synapse_llm::types as llm;

use crate::error::{Result, SynapseClientError};
use crate::types;

/// Convert a client `ChatRequest` to an internal `CompletionRequest`
pub fn to_completion_request(req: &types::ChatRequest) -> llm::CompletionRequest {
    let messages = req.messages.iter().map(to_internal_message).collect();

    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|t| llm::ToolDefinition {
                tool_type: t.tool_type.clone(),
                function: llm::FunctionDefinition {
                    name: t.function.name.clone(),
                    description: t.function.description.clone(),
                    parameters: t.function.parameters.clone(),
                },
            })
            .collect()
    });

    let tool_choice = req
        .tool_choice
        .as_ref()
        .and_then(|v| serde_json::from_value::<llm::ToolChoice>(v.clone()).ok());

    llm::CompletionRequest {
        model: req.model.clone(),
        messages,
        params: llm::CompletionParams {
            temperature: req.temperature,
            top_p: req.top_p,
            max_tokens: req.max_tokens,
            stop: req.stop.clone(),
            ..Default::default()
        },
        tools,
        tool_choice,
        stream: req.stream,
    }
}

/// Convert a client `Message` to an internal `Message`
fn to_internal_message(msg: &types::Message) -> llm::Message {
    let role = match msg.role.as_str() {
        "system" => llm::Role::System,
        "assistant" => llm::Role::Assistant,
        "tool" => llm::Role::Tool,
        _ => llm::Role::User,
    };

    let content = match &msg.content {
        serde_json::Value::String(s) => llm::Content::Text(s.clone()),
        other => llm::Content::Text(other.to_string()),
    };

    let tool_calls = msg.tool_calls.as_ref().map(|tcs| {
        tcs.iter()
            .map(|tc| llm::ToolCall {
                id: tc.id.clone(),
                function: llm::FunctionCall {
                    name: tc.function.name.clone(),
                    arguments: tc.function.arguments.clone(),
                },
            })
            .collect()
    });

    llm::Message {
        role,
        content,
        name: None,
        tool_calls,
        tool_call_id: msg.tool_call_id.clone(),
        is_error: false,
    }
}

/// Convert an internal `CompletionResponse` to a client `ChatResponse`
pub fn from_completion_response(resp: llm::CompletionResponse) -> types::ChatResponse {
    let choices = resp
        .choices
        .into_iter()
        .map(|c| types::Choice {
            index: c.index,
            message: types::ChoiceMessage {
                role: c.message.role,
                content: c.message.content,
                tool_calls: c.message.tool_calls.map(|tcs| {
                    tcs.into_iter()
                        .map(|tc| types::ToolCall {
                            id: tc.id,
                            tool_type: "function".to_owned(),
                            function: types::FunctionCall {
                                name: tc.function.name,
                                arguments: tc.function.arguments,
                            },
                        })
                        .collect()
                }),
            },
            finish_reason: c.finish_reason.as_ref().map(finish_reason_name),
        })
        .collect();

    let usage = resp.usage.map(|u| types::Usage {
        prompt_tokens: u.prompt_tokens,
        completion_tokens: u.completion_tokens,
        total_tokens: u.total_tokens,
    });

    types::ChatResponse {
        id: resp.id,
        object: resp.object,
        created: resp.created,
        model: resp.model,
        choices,
        usage,
        charge_ids: Vec::new(),
    }
}

/// The wire name of a finish reason (`stop`, `length`, ...)
fn finish_reason_name(reason: &llm::FinishReason) -> String {
    serde_json::to_value(reason)
        .ok()
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_else(|| format!("{reason:?}").to_lowercase())
}

/// How a streamed completion ends, as told by its deltas so far
#[derive(Default)]
struct StreamEnd {
    finish_reason: Option<llm::FinishReason>,
    called_tools: bool,
}

impl StreamEnd {
    fn note(&mut self, delta: &llm::StreamDelta) {
        self.called_tools |= delta.tool_call.is_some();
        if delta.finish_reason.is_some() {
            self.finish_reason.clone_from(&delta.finish_reason);
        }
    }

    /// The reason to report. Some model servers say `stop` after tool calls
    fn reason(&self) -> Option<String> {
        let reason = match &self.finish_reason {
            Some(llm::FinishReason::Stop) if self.called_tools => &llm::FinishReason::ToolCalls,
            reason => reason.as_ref()?,
        };
        Some(finish_reason_name(reason))
    }
}

/// Convert an internal `StreamEvent` stream to a client `ChatEvent` stream
///
/// The finish reason arrives on a delta, ahead of the event that ends the
/// stream, so it is carried over to the final `Done`
pub fn stream_to_chat_events(
    stream: Pin<Box<dyn Stream<Item = std::result::Result<llm::StreamEvent, synapse_llm::LlmError>> + Send>>,
) -> Pin<Box<dyn Stream<Item = Result<types::ChatEvent>> + Send>> {
    let mapped = {
        let mut end = StreamEnd::default();
        stream.flat_map(move |result| futures::stream::iter(chat_events(result, &mut end)))
    };

    Box::pin(mapped)
}

/// Map one internal stream event to the client events it carries. A single
/// provider chunk can hold a tool call's id and name together with its first
/// arguments fragment (llama.cpp sends `{` there), and text beside a tool call,
/// so nothing in it may be dropped
fn chat_events(
    result: std::result::Result<llm::StreamEvent, synapse_llm::LlmError>,
    end: &mut StreamEnd,
) -> Vec<Result<types::ChatEvent>> {
    match result {
        Err(e) => vec![Err(SynapseClientError::Llm(e.to_string()))],
        // Billing-only, never surfaced to a client
        Ok(llm::StreamEvent::PromptTokens(_)) => vec![],
        Ok(llm::StreamEvent::Done) => vec![Ok(types::ChatEvent::Done {
            finish_reason: end.reason(),
            usage: None,
        })],
        Ok(llm::StreamEvent::Usage(usage)) => vec![Ok(types::ChatEvent::Done {
            finish_reason: end.reason().or_else(|| Some("stop".to_owned())),
            usage: Some(types::Usage {
                prompt_tokens: usage.prompt_tokens,
                completion_tokens: usage.completion_tokens,
                total_tokens: usage.total_tokens,
            }),
        })],
        Ok(llm::StreamEvent::Delta(delta)) => {
            end.note(&delta);
            let mut events = Vec::new();

            if let Some(tc) = delta.tool_call
                && let Some(func) = tc.function
            {
                if let (Some(id), Some(name)) = (tc.id, func.name) {
                    events.push(Ok(types::ChatEvent::ToolCallStart {
                        index: tc.index,
                        id,
                        name,
                    }));
                }
                if let Some(arguments) = func.arguments
                    && !arguments.is_empty()
                {
                    events.push(Ok(types::ChatEvent::ToolCallDelta {
                        index: tc.index,
                        arguments,
                    }));
                }
            }

            if let Some(content) = delta.content {
                events.push(Ok(types::ChatEvent::ContentDelta(content)));
            }

            events
        }
    }
}

/// Convert an `LlmError` to a `SynapseClientError`
pub fn from_llm_error(e: &synapse_llm::LlmError) -> SynapseClientError {
    SynapseClientError::Llm(e.to_string())
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    fn tool_delta(id: Option<&str>, name: Option<&str>, arguments: Option<&str>) -> llm::StreamEvent {
        llm::StreamEvent::Delta(llm::StreamDelta {
            index: 0,
            content: None,
            tool_call: Some(llm::StreamToolCall {
                index: 0,
                id: id.map(str::to_owned),
                function: Some(llm::StreamFunctionCall {
                    name: name.map(str::to_owned),
                    arguments: arguments.map(str::to_owned),
                }),
            }),
            finish_reason: None,
        })
    }

    #[tokio::test]
    async fn keeps_arguments_sent_with_the_tool_call_start() {
        let chunks = vec![
            Ok(tool_delta(Some("call_1"), Some("list_review_queue"), Some("{"))),
            Ok(tool_delta(None, None, Some("\"first\": 20"))),
            Ok(tool_delta(None, None, Some("}"))),
        ];
        let events: Vec<_> = stream_to_chat_events(Box::pin(futures::stream::iter(chunks)))
            .collect()
            .await;

        assert!(matches!(
            events.first(),
            Some(Ok(types::ChatEvent::ToolCallStart { name, .. })) if name == "list_review_queue"
        ));
        let arguments: String = events
            .iter()
            .filter_map(|event| match event {
                Ok(types::ChatEvent::ToolCallDelta { arguments, .. }) => Some(arguments.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(arguments, "{\"first\": 20}");
    }

    fn text_delta(content: Option<&str>, finish_reason: Option<llm::FinishReason>) -> llm::StreamEvent {
        llm::StreamEvent::Delta(llm::StreamDelta {
            index: 0,
            content: content.map(str::to_owned),
            tool_call: None,
            finish_reason,
        })
    }

    /// The finish reason a stream's first `Done` carries
    async fn finish_reason(events: Vec<llm::StreamEvent>) -> Option<String> {
        let mut events = stream_to_chat_events(Box::pin(futures::stream::iter(events.into_iter().map(Ok))));
        while let Some(event) = events.next().await {
            if let Ok(types::ChatEvent::Done { finish_reason, .. }) = event {
                return finish_reason;
            }
        }
        panic!("the stream never finished");
    }

    #[tokio::test]
    async fn a_reply_stopped_at_its_length_limit_says_so() {
        let events = vec![
            text_delta(Some("Is it a unique"), None),
            text_delta(None, Some(llm::FinishReason::Length)),
            llm::StreamEvent::Done,
        ];
        assert_eq!(finish_reason(events).await.as_deref(), Some("length"));
    }

    #[tokio::test]
    async fn the_finish_reason_outlasts_a_final_usage_event() {
        let events = vec![
            text_delta(Some("Half"), Some(llm::FinishReason::Length)),
            llm::StreamEvent::Usage(llm::Usage::default()),
            llm::StreamEvent::Done,
        ];
        assert_eq!(finish_reason(events).await.as_deref(), Some("length"));
    }

    #[tokio::test]
    async fn tool_calls_that_end_in_stop_are_reported_as_tool_calls() {
        let events = vec![
            tool_delta(Some("call_1"), Some("search"), Some("{}")),
            text_delta(None, Some(llm::FinishReason::Stop)),
            llm::StreamEvent::Done,
        ];
        assert_eq!(finish_reason(events).await.as_deref(), Some("tool_calls"));
    }
}
