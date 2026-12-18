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
//!
//! A stream the provider fails partway is charged only what it delivered:
//! the provider's reported usage when it reported any, else the output
//! streamed to the client, never the pre-request prompt estimate.
//!
//! A stream that ends normally (its terminal `Done`, or the end of a stream
//! that has none) holds that terminal event back until its settlement has
//! been attempted, for at most [`SETTLE_WAIT`], so the wallet debit exists
//! by the time the client sees the stream end and a product can reverse it
//! right away. A stream dropped early settles in the background

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use futures_util::{FutureExt, Stream};

use crate::error::LlmError;
use crate::state::EventStream;
use crate::types::{CompletionRequest, CompletionResponse, StreamEvent, Usage};

/// Characters per estimated output token
const CHARS_PER_TOKEN: usize = 4;

/// A stream's settlement in flight
pub type Settling = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Settles a stream's usage; called exactly once, answering the settlement
/// to run (the stream waits on it before its terminal event)
pub type Settle = Box<dyn FnOnce(Usage) -> Settling + Send>;

/// Longest a stream holds its terminal event back for its settlement. Past
/// it the settlement carries on in the background and the stream ends
pub const SETTLE_WAIT: Duration = Duration::from_secs(5);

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

    /// The usage to bill for a stream its provider failed partway: only
    /// what was delivered
    ///
    /// The provider's final usage when it reported one, else the prompt
    /// tokens it reported (never the pre-request estimate) plus the output
    /// streamed to the client, when `output_delivered` (a cascade attempt
    /// buffers its output, so none of it reached the client)
    pub fn billable_after_failure(&self, output_delivered: bool) -> Usage {
        if let Some(ref usage) = self.final_usage {
            return Usage {
                cost: None,
                ..usage.clone()
            };
        }
        let prompt_tokens = self.prompt_tokens.unwrap_or(0);
        let completion_tokens = if output_delivered {
            u32::try_from(self.output_chars.div_ceil(CHARS_PER_TOKEN)).unwrap_or(u32::MAX)
        } else {
            0
        };
        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            cache_write_1h_tokens: 0,
            web_search_requests: 0,
            cost: None,
        }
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
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            cache_write_1h_tokens: 0,
            web_search_requests: 0,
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
    /// The provider failed the stream partway
    failed: bool,
    /// The settlement the terminal event is held back for
    waiting: Option<Waiting>,
    /// The terminal item held back
    terminal: Option<Terminal>,
    _hold: Option<Hold>,
}

/// A stream's terminal item, held back for its settlement
enum Terminal {
    /// The terminal `Done` event
    Done(Result<StreamEvent, LlmError>),
    /// The end of a stream that has no `Done`
    End,
}

impl Terminal {
    fn into_item(self) -> Option<Result<StreamEvent, LlmError>> {
        match self {
            Self::Done(event) => Some(event),
            Self::End => None,
        }
    }
}

struct Waiting {
    task: tokio::task::JoinHandle<()>,
    deadline: Pin<Box<tokio::time::Sleep>>,
}

impl MeteredStream {
    pub fn new(inner: EventStream, tally: UsageTally, settle: Settle, hold: Option<Hold>) -> Self {
        Self {
            inner,
            tally,
            settle: Some(settle),
            failed: false,
            waiting: None,
            terminal: None,
            _hold: hold,
        }
    }

    /// Start the settlement, once, answering it
    fn start_settlement(&mut self) -> Option<Settling> {
        let settle = self.settle.take()?;
        let usage = if self.failed {
            let usage = self.tally.billable_after_failure(true);
            tracing::info!(?usage, "stream failed partway, settling on what it delivered");
            usage
        } else {
            if !self.tally.has_final_usage() {
                tracing::info!(
                    usage = ?self.tally.billable(),
                    "stream ended without final usage, settling on the usage streamed so far"
                );
            }
            self.tally.billable()
        };
        Some(settle(usage))
    }

    /// Settle without waiting (the stream was dropped)
    fn settle_in_background(&mut self) {
        if let Some(settling) = self.start_settlement() {
            spawn(settling);
        }
    }

    /// Settle, holding `terminal` back until the settlement lands or
    /// [`SETTLE_WAIT`] passes. Answers `terminal` when there is nothing to
    /// wait on
    fn settle_before(&mut self, terminal: Terminal) -> Option<Terminal> {
        let Some(settling) = self.start_settlement() else {
            return Some(terminal);
        };
        let Some(task) = spawn(settling) else {
            return Some(terminal);
        };
        self.waiting = Some(Waiting {
            task,
            deadline: Box::pin(tokio::time::sleep(SETTLE_WAIT)),
        });
        self.terminal = Some(terminal);
        None
    }
}

/// Run a settlement on the current runtime
pub fn spawn(settling: Settling) -> Option<tokio::task::JoinHandle<()>> {
    let handle = tokio::runtime::Handle::try_current().ok();
    if handle.is_none() {
        tracing::error!("no async runtime to settle a stream; its hold is charged on expiry");
    }
    handle.map(|handle| handle.spawn(settling))
}

impl Stream for MeteredStream {
    type Item = Result<StreamEvent, LlmError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(waiting) = this.waiting.as_mut() {
                let settled = waiting.task.poll_unpin(cx).is_ready();
                if !settled {
                    if waiting.deadline.as_mut().poll(cx).is_pending() {
                        return Poll::Pending;
                    }
                    tracing::warn!("stream settlement still in flight, ending the stream without it");
                }
                this.waiting = None;
                return Poll::Ready(this.terminal.take().and_then(Terminal::into_item));
            }

            match this.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(event))) => {
                    this.tally.observe(&event);
                    // Billing-only, never forwarded
                    if matches!(event, StreamEvent::PromptTokens(_)) {
                        continue;
                    }
                    if matches!(event, StreamEvent::Done) {
                        if let Some(terminal) = this.settle_before(Terminal::Done(Ok(event))) {
                            return Poll::Ready(terminal.into_item());
                        }
                        continue;
                    }
                    return Poll::Ready(Some(Ok(event)));
                }
                Poll::Ready(Some(Err(e))) => {
                    this.failed = true;
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(None) => {
                    if let Some(terminal) = this.settle_before(Terminal::End) {
                        return Poll::Ready(terminal.into_item());
                    }
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl Drop for MeteredStream {
    fn drop(&mut self) {
        self.settle_in_background();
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
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            cache_write_1h_tokens: 0,
            web_search_requests: 0,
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
            Box::new(move |usage| {
                sink.lock().unwrap().push(usage);
                Box::pin(async {})
            }),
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
    async fn a_provider_error_mid_stream_bills_only_the_streamed_output() {
        // No usage was reported, so the 99-token prompt estimate is not
        // billed: only the 8 chars (2 tokens) the client received
        let (mut meter, settled) = metered(
            vec![
                Ok(text("12345678")),
                Err(LlmError::Streaming("connection reset".to_owned())),
            ],
            99,
        );

        while meter.next().await.is_some() {}
        drop(meter);

        assert_eq!(tokens(&settled), vec![(0, 2)]);
    }

    #[tokio::test]
    async fn a_provider_error_after_final_usage_bills_the_reported_usage() {
        let (mut meter, settled) = metered(
            vec![
                Ok(text("12345678")),
                Ok(usage(40, 7)),
                Err(LlmError::Streaming("connection reset".to_owned())),
            ],
            99,
        );

        while meter.next().await.is_some() {}

        assert_eq!(tokens(&settled), vec![(40, 7)]);
    }

    #[tokio::test]
    async fn the_terminal_event_waits_for_the_settlement() {
        let landed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&landed);
        let stream: EventStream = Box::pin(futures_util::stream::iter(vec![
            Ok(text("hi")),
            Ok(usage(1, 1)),
            Ok(StreamEvent::Done),
        ]));
        let mut meter = MeteredStream::new(
            stream,
            UsageTally::new(0),
            Box::new(move |_| {
                Box::pin(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    flag.store(true, std::sync::atomic::Ordering::SeqCst);
                })
            }),
            None,
        );

        let mut saw_done = false;
        while let Some(event) = meter.next().await {
            if matches!(event, Ok(StreamEvent::Done)) {
                saw_done = true;
                assert!(
                    landed.load(std::sync::atomic::Ordering::SeqCst),
                    "settled before the stream reports its end"
                );
            }
        }
        assert!(saw_done);
    }

    #[tokio::test]
    async fn a_stream_without_done_settles_before_it_ends() {
        let landed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&landed);
        let stream: EventStream = Box::pin(futures_util::stream::iter(vec![Ok(text("hi"))]));
        let mut meter = MeteredStream::new(
            stream,
            UsageTally::new(0),
            Box::new(move |_| {
                Box::pin(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    flag.store(true, std::sync::atomic::Ordering::SeqCst);
                })
            }),
            None,
        );

        while meter.next().await.is_some() {}

        assert!(landed.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn a_failed_cascade_attempt_bills_only_its_reported_prompt() {
        let mut tally = UsageTally::new(500);
        tally.observe(&text("buffered, never delivered"));
        let usage = tally.billable_after_failure(false);
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (0, 0));

        tally.observe(&StreamEvent::PromptTokens(30));
        let usage = tally.billable_after_failure(false);
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (30, 0));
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
            Box::new(|_| Box::pin(async {})),
            Some(Box::new(Arc::clone(&held))),
        );
        assert_eq!(Arc::strong_count(&held), 2);

        drop(meter);

        assert_eq!(Arc::strong_count(&held), 1);
    }
}
