//! Exactly-once settlement of a streamed completion's usage
//!
//! A stream is settled (metered, charged, and reported) once, whenever it
//! terminates: at its normal end, when the client disconnects and the stream
//! is dropped, or when the provider fails mid-stream. Billing used to fire
//! only on the provider's final usage event, so any stream that ended before
//! it (a client closing the connection, an upstream error, or a provider
//! that never sends usage) was served for free.
//!
//! What is billed, in order of preference:
//!
//! - the provider's final usage, when it arrived (the latest one, since some
//!   compatible providers repeat cumulative usage)
//! - otherwise the prompt tokens the provider reported at the start of the
//!   stream (Anthropic `message_start`), or the pre-request estimate, plus
//!   the output streamed so far, estimated at four characters per token of
//!   text and tool arguments. Hidden reasoning the provider does not stream
//!   cannot be counted, so a reasoning stream cut off early is underbilled by
//!   its unstreamed thinking

use std::pin::Pin;
use std::task::{Context, Poll};

use futures_util::Stream;

use crate::error::LlmError;
use crate::state::EventStream;
use crate::types::{CompletionRequest, CompletionResponse, StreamEvent, Usage};

/// Characters per estimated output token
const CHARS_PER_TOKEN: usize = 4;

/// Settles a stream's usage; called exactly once
pub type Settle = Box<dyn FnOnce(Usage) + Send>;

/// What a stream has used so far
#[derive(Debug, Clone, Default)]
pub struct UsageTally {
    prompt_estimate: u32,
    prompt_tokens: Option<u32>,
    final_usage: Option<Usage>,
    output_chars: usize,
}

impl UsageTally {
    /// Start a tally for a request whose prompt is estimated at
    /// `prompt_estimate` tokens
    pub fn new(prompt_estimate: usize) -> Self {
        Self {
            prompt_estimate: u32::try_from(prompt_estimate).unwrap_or(u32::MAX),
            ..Self::default()
        }
    }

    /// Account one stream event
    pub fn observe(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::Delta(delta) => {
                self.output_chars += delta.content.as_deref().map_or(0, str::len);
                if let Some(function) = delta.tool_call.as_ref().and_then(|t| t.function.as_ref()) {
                    self.output_chars += function.name.as_deref().map_or(0, str::len);
                    self.output_chars += function.arguments.as_deref().map_or(0, str::len);
                }
            }
            StreamEvent::Usage(usage) => self.final_usage = Some(usage.clone()),
            StreamEvent::PromptTokens(tokens) => self.prompt_tokens = Some(*tokens),
            StreamEvent::Done => {}
        }
    }

    /// Whether the provider reported its final usage
    pub const fn has_final_usage(&self) -> bool {
        self.final_usage.is_some()
    }

    /// The usage to bill
    pub fn billable(&self) -> Usage {
        if let Some(ref usage) = self.final_usage {
            return Usage {
                cost: None,
                ..usage.clone()
            };
        }
        let prompt_tokens = self.prompt_tokens.unwrap_or(self.prompt_estimate);
        let completion_tokens = u32::try_from(self.output_chars.div_ceil(CHARS_PER_TOKEN)).unwrap_or(u32::MAX);
        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            cost: None,
        }
    }
}

/// Anything released with the stream (an in-flight slot)
pub type Hold = Box<dyn std::any::Any + Send>;

/// Usage to bill for a non-streamed response its provider reported no usage
/// for: the estimated prompt plus the returned output at four characters per
/// token
pub fn estimated_response_usage(request: &CompletionRequest, response: &CompletionResponse) -> Usage {
    let mut tally = UsageTally::new(crate::estimate::estimated_input_tokens(&request.messages));
    for choice in &response.choices {
        tally.output_chars += choice.message.content.as_deref().map_or(0, str::len);
        for call in choice.message.tool_calls.iter().flatten() {
            tally.output_chars += call.function.name.len() + call.function.arguments.len();
        }
    }
    tally.billable()
}

/// A stream that settles its usage exactly once when it terminates
pub struct MeteredStream {
    inner: EventStream,
    tally: UsageTally,
    settle: Option<Settle>,
    _hold: Option<Hold>,
}

impl MeteredStream {
    pub fn new(inner: EventStream, tally: UsageTally, settle: Settle, hold: Option<Hold>) -> Self {
        Self {
            inner,
            tally,
            settle: Some(settle),
            _hold: hold,
        }
    }

    fn settle_once(&mut self) {
        if let Some(settle) = self.settle.take() {
            if !self.tally.has_final_usage() {
                tracing::info!(
                    usage = ?self.tally.billable(),
                    "stream ended without final usage, settling on the usage streamed so far"
                );
            }
            settle(self.tally.billable());
        }
    }
}

impl Stream for MeteredStream {
    type Item = Result<StreamEvent, LlmError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            match this.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(event))) => {
                    this.tally.observe(&event);
                    // Billing-only, never forwarded
                    if matches!(event, StreamEvent::PromptTokens(_)) {
                        continue;
                    }
                    return Poll::Ready(Some(Ok(event)));
                }
                Poll::Ready(None) => {
                    this.settle_once();
                    return Poll::Ready(None);
                }
                other => return other,
            }
        }
    }
}

impl Drop for MeteredStream {
    fn drop(&mut self) {
        self.settle_once();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use futures_util::StreamExt;

    use super::*;
    use crate::types::{StreamDelta, StreamFunctionCall, StreamToolCall};

    fn text(content: &str) -> StreamEvent {
        StreamEvent::Delta(StreamDelta {
            index: 0,
            content: Some(content.to_owned()),
            tool_call: None,
            finish_reason: None,
        })
    }

    fn usage(prompt_tokens: u32, completion_tokens: u32) -> StreamEvent {
        StreamEvent::Usage(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            cost: None,
        })
    }

    fn metered(
        events: Vec<Result<StreamEvent, LlmError>>,
        prompt_estimate: usize,
    ) -> (MeteredStream, Arc<Mutex<Vec<Usage>>>) {
        let settled = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&settled);
        let stream: EventStream = Box::pin(futures_util::stream::iter(events));
        let meter = MeteredStream::new(
            stream,
            UsageTally::new(prompt_estimate),
            Box::new(move |usage| sink.lock().unwrap().push(usage)),
            None,
        );
        (meter, settled)
    }

    fn tokens(settled: &Arc<Mutex<Vec<Usage>>>) -> Vec<(u32, u32)> {
        settled
            .lock()
            .unwrap()
            .iter()
            .map(|u| (u.prompt_tokens, u.completion_tokens))
            .collect()
    }

    #[tokio::test]
    async fn a_complete_stream_settles_once_on_its_final_usage() {
        let (mut meter, settled) = metered(vec![Ok(text("hello")), Ok(usage(10, 3)), Ok(StreamEvent::Done)], 99);

        while meter.next().await.is_some() {}
        drop(meter);

        assert_eq!(tokens(&settled), vec![(10, 3)]);
    }

    #[tokio::test]
    async fn a_dropped_stream_settles_its_prompt_and_streamed_output() {
        // The client disconnects after two deltas: 16 chars is 4 tokens
        let (mut meter, settled) = metered(
            vec![
                Ok(StreamEvent::PromptTokens(120)),
                Ok(text("12345678")),
                Ok(text("abcdefgh")),
                Ok(text("never read")),
            ],
            99,
        );
        meter.next().await;
        meter.next().await;
        assert!(tokens(&settled).is_empty());

        drop(meter);

        assert_eq!(tokens(&settled), vec![(120, 4)]);
    }

    #[tokio::test]
    async fn a_stream_dropped_before_its_prompt_is_known_settles_the_estimate() {
        let (meter, settled) = metered(vec![Ok(text("abcd"))], 250);

        drop(meter);

        assert_eq!(tokens(&settled), vec![(250, 0)]);
    }

    #[tokio::test]
    async fn a_provider_error_mid_stream_settles_once() {
        let (mut meter, settled) = metered(
            vec![
                Ok(StreamEvent::PromptTokens(50)),
                Ok(text("12345678")),
                Err(LlmError::Streaming("connection reset".to_owned())),
            ],
            99,
        );

        let mut errors = 0;
        while let Some(item) = meter.next().await {
            errors += usize::from(item.is_err());
        }
        drop(meter);

        assert_eq!(errors, 1);
        assert_eq!(tokens(&settled), vec![(50, 2)]);
    }

    #[tokio::test]
    async fn a_stream_without_final_usage_settles_at_its_end() {
        // A compatible provider that never sends usage is still billed
        let (mut meter, settled) = metered(vec![Ok(text("abcdefgh")), Ok(StreamEvent::Done)], 30);

        while meter.next().await.is_some() {}
        assert_eq!(tokens(&settled), vec![(30, 2)]);

        drop(meter);
        assert_eq!(tokens(&settled).len(), 1);
    }

    #[tokio::test]
    async fn repeated_cumulative_usage_is_billed_once_at_its_latest() {
        let (mut meter, settled) = metered(vec![Ok(usage(10, 1)), Ok(usage(10, 5)), Ok(StreamEvent::Done)], 0);

        while meter.next().await.is_some() {}
        drop(meter);

        assert_eq!(tokens(&settled), vec![(10, 5)]);
    }

    #[tokio::test]
    async fn prompt_tokens_are_never_forwarded() {
        let (meter, _) = metered(vec![Ok(StreamEvent::PromptTokens(7)), Ok(text("x"))], 0);

        let events: Vec<_> = meter.collect().await;

        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Ok(StreamEvent::Delta(_))));
    }

    #[tokio::test]
    async fn tool_call_arguments_count_as_output() {
        let call = StreamEvent::Delta(StreamDelta {
            index: 0,
            content: None,
            tool_call: Some(StreamToolCall {
                index: 0,
                id: Some("t1".to_owned()),
                function: Some(StreamFunctionCall {
                    name: Some("look".to_owned()),
                    arguments: Some("{\"q\":\"x\"}".to_owned()),
                }),
            }),
            finish_reason: None,
        });
        let (meter, settled) = metered(vec![Ok(StreamEvent::PromptTokens(1)), Ok(call)], 0);
        let _: Vec<_> = meter.collect().await;

        // "look" + {"q":"x"} is 13 chars, 4 tokens
        assert_eq!(tokens(&settled), vec![(1, 4)]);
    }

    #[test]
    fn a_response_without_usage_is_estimated() {
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "x".repeat(400) }],
        }))
        .unwrap();
        let response = CompletionResponse {
            id: "r".to_owned(),
            object: "chat.completion".to_owned(),
            created: 0,
            model: "m".to_owned(),
            choices: vec![crate::types::Choice {
                index: 0,
                message: crate::types::ChoiceMessage::text("y".repeat(40)),
                finish_reason: None,
            }],
            usage: None,
        };

        let usage = estimated_response_usage(&request, &response);

        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (100, 10));
    }

    #[tokio::test]
    async fn the_hold_is_released_with_the_stream() {
        let held = Arc::new(());
        let stream: EventStream = Box::pin(futures_util::stream::iter(Vec::new()));
        let meter = MeteredStream::new(
            stream,
            UsageTally::new(0),
            Box::new(|_| {}),
            Some(Box::new(Arc::clone(&held))),
        );
        assert_eq!(Arc::strong_count(&held), 2);

        drop(meter);

        assert_eq!(Arc::strong_count(&held), 1);
    }
}
