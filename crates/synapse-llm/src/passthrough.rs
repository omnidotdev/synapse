//! Native Anthropic passthrough for `POST /v1/messages`
//!
//! When a Messages request resolves to an Anthropic upstream, its raw body is
//! forwarded verbatim (only the `model` field is rewritten, and only when
//! routing resolved a different upstream model id) and the upstream response
//! is relayed unchanged: SSE bytes as they arrive, JSON bodies as received,
//! errors with their status and body. Translating through the internal
//! request type is lossy (array `system`, `cache_control`, `thinking`,
//! `fallbacks`, tool fields, beta headers), which prompt caching and agent
//! clients cannot afford.
//!
//! The gateway still owns everything around the call: auth, guardrails, and
//! rate limits run in middleware before the handler; model resolution, key
//! resolution, the spend reservation, health and routing feedback, usage
//! metering, and cost reporting run here. Usage is read from the response
//! (non-stream `usage`, stream `message_start` and `message_delta`), cache
//! tokens included, and billed through the same path as a translated request.
//!
//! A passthrough makes one attempt on the resolved Anthropic upstream and
//! never fails over: a failover target could be another provider, and a
//! stream cannot be moved once bytes have reached the caller

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Instant;

use bytes::Bytes;
use futures_util::{FutureExt, Stream};
use serde::Deserialize;
use synapse_core::RequestContext;
use synapse_routing::RequestFeedback;

use crate::error::LlmError;
use crate::meter::{SETTLE_WAIT, Settle, Settling, spawn};
use crate::state::{LlmState, Served, settle_unserved};
use crate::types::{CompletionRequest, RequestCost, Usage};

/// Upstream response headers relayed to the caller
const RELAYED_RESPONSE_HEADERS: [&str; 4] = ["content-type", "cache-control", "retry-after", "request-id"];

/// Longest SSE line the usage scanner buffers; a longer one is skipped
const MAX_SCANNED_LINE_BYTES: usize = 4 << 20;

/// The body of a passthrough response
pub enum PassthroughBody {
    /// A complete body, relayed as received
    Bytes(Bytes),
    /// A streamed body, relayed as it arrives
    Stream(Pin<Box<dyn Stream<Item = Result<Bytes, LlmError>> + Send>>),
}

/// An Anthropic response relayed to the caller unchanged
pub struct PassthroughResponse {
    /// The upstream status
    pub status: http::StatusCode,
    /// The upstream headers worth relaying (content type, retry hints)
    pub headers: http::HeaderMap,
    /// The upstream body
    pub body: PassthroughBody,
    /// What the request cost the caller, known for a served non-stream
    /// response
    pub cost: Option<RequestCost>,
}

impl LlmState {
    /// Forward an Anthropic Messages request to its upstream verbatim, when
    /// the request resolves to an Anthropic upstream
    ///
    /// `request` is the gateway's reading of `raw`, used for model
    /// resolution, routing, and the spend estimate; `raw` is what is
    /// forwarded. Answers `Ok(None)` when the request does not resolve to an
    /// Anthropic upstream (the caller translates it as before), before any
    /// spend is reserved
    ///
    /// # Errors
    ///
    /// Returns an error when model or key resolution, or the spend check,
    /// refuses the request, or the upstream cannot be reached. An upstream
    /// that answers with an error status is not an error here: its response
    /// is relayed
    pub async fn anthropic_passthrough(
        &self,
        raw: &Bytes,
        request: &CompletionRequest,
        context: &RequestContext,
    ) -> Result<Option<PassthroughResponse>, LlmError> {
        let mut request = request.clone();
        let mut context = context.clone();

        // A card-verified free account is served the product's free model
        #[cfg(feature = "billing")]
        self.hold_free_allowance_to_free_model(&mut request, &context).await;

        let (provider_name, model_id, provider, _) = self.resolve_provider(&request.model, &request, &context).await?;
        if provider.as_anthropic().is_none() {
            return Ok(None);
        }

        self.resolve_api_key_for_request(&mut context, &provider_name)?;

        #[cfg(feature = "billing")]
        let held: crate::state::Held = {
            crate::state::bound_managed_output(&mut request, &context);
            let stages = vec![vec![(provider_name.clone(), model_id.clone())]];
            self.admit_managed(&mut context, &stages, &request).await?
        };
        #[cfg(not(feature = "billing"))]
        let held: crate::state::Held = ();

        let body = match with_model(raw, &model_id) {
            Ok(body) => body,
            Err(e) => {
                settle_unserved(&context, held);
                return Err(e);
            }
        };

        let prompt_estimate = crate::estimate::estimated_input_tokens(&request.messages);
        let prompt_estimate = u32::try_from(prompt_estimate).unwrap_or(u32::MAX);
        let served = Served::new(&provider_name, &model_id);
        let attempt = Attempt {
            state: self.clone(),
            context,
            served,
            held,
            prompt_estimate,
            started: Instant::now(),
        };

        if request.stream {
            attempt.stream(&provider, body).await.map(Some)
        } else {
            // Served on its own task, so a caller that disconnects mid-call
            // cannot cancel it between the upstream response and its
            // settlement: the upstream bills Omni either way
            let handle = tokio::spawn(async move { attempt.complete(&provider, body).await });
            handle
                .await
                .map_err(|e| LlmError::Internal(anyhow::anyhow!("passthrough task failed: {e}")))?
                .map(Some)
        }
    }
}

/// One passthrough call, from the upstream request to its settlement
struct Attempt {
    state: LlmState,
    context: RequestContext,
    served: Served,
    held: crate::state::Held,
    prompt_estimate: u32,
    started: Instant,
}

impl Attempt {
    /// Send the request upstream, answering the response or the failure to
    /// reach it (which frees the reservation)
    async fn send(
        &self,
        provider: &std::sync::Arc<dyn crate::provider::Provider>,
        body: Bytes,
    ) -> Result<reqwest::Response, LlmError> {
        let Some(anthropic) = provider.as_anthropic() else {
            return Err(LlmError::Internal(anyhow::anyhow!(
                "passthrough provider is not Anthropic"
            )));
        };
        match anthropic.forward_messages(body, &self.context).await {
            Ok(response) => Ok(response),
            Err(e) => {
                self.record_outcome(false, None);
                Err(e)
            }
        }
    }

    /// Record the attempt on the provider's health and the routing feedback
    fn record_outcome(&self, success: bool, usage: Option<&Usage>) {
        let inner = &self.state.inner;
        if success {
            inner.health.record_success(&self.served.provider);
        } else {
            inner.health.record_failure(&self.served.provider);
        }
        inner.feedback.record(&RequestFeedback {
            provider: self.served.provider.clone(),
            model: self.served.model.clone(),
            latency: self.started.elapsed(),
            success,
            input_tokens: usage.map(Usage::prompt_total),
            output_tokens: usage.map(|usage| usage.completion_tokens),
        });
    }

    /// Relay an upstream error response, freeing the reservation
    async fn relay_error(self, response: reqwest::Response) -> Result<PassthroughResponse, LlmError> {
        let status = response.status();
        // Overload and rate limits count against the provider's health,
        // like a failed translated attempt
        let unhealthy = status.is_server_error() || status == http::StatusCode::TOO_MANY_REQUESTS;
        self.record_outcome(!unhealthy, None);
        tracing::warn!(
            provider = %self.served.provider,
            status = %status,
            "upstream returned error, relaying it"
        );

        let headers = relayed_headers(response.headers());
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(e) => {
                settle_unserved(&self.context, self.held);
                return Err(LlmError::Upstream(e.to_string()));
            }
        };
        settle_unserved(&self.context, self.held);
        Ok(PassthroughResponse {
            status,
            headers,
            body: PassthroughBody::Bytes(body),
            cost: None,
        })
    }

    /// Serve a non-streamed request
    async fn complete(
        self,
        provider: &std::sync::Arc<dyn crate::provider::Provider>,
        body: Bytes,
    ) -> Result<PassthroughResponse, LlmError> {
        let response = match self.send(provider, body).await {
            Ok(response) => response,
            Err(e) => {
                settle_unserved(&self.context, self.held);
                return Err(e);
            }
        };
        if !response.status().is_success() {
            return self.relay_error(response).await;
        }

        let status = response.status();
        let headers = relayed_headers(response.headers());
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(e) => {
                self.record_outcome(false, None);
                settle_unserved(&self.context, self.held);
                return Err(LlmError::Upstream(e.to_string()));
            }
        };

        let usage = response_usage(&body).unwrap_or_else(|| {
            // An upstream that reports no usage is billed on an estimate
            // rather than served for free
            let output = u32::try_from(body.len() / 4).unwrap_or(u32::MAX);
            tracing::info!("passthrough response without usage, settling on an estimate");
            usage_of(&WireUsage::default(), self.prompt_estimate, output)
        });
        self.record_outcome(true, Some(&usage));

        let state = &self.state;
        state.record_served_usage(&self.context, &self.served.provider, &self.served.model, &usage);
        let cost = state.request_cost(&self.context, &self.served.provider, &self.served.model, &usage);
        state
            .settle_served(&self.context, self.held, &self.served.provider, &self.served.model)
            .await;

        Ok(PassthroughResponse {
            status,
            headers,
            body: PassthroughBody::Bytes(body),
            cost,
        })
    }

    /// Serve a streamed request: the upstream bytes are relayed untouched
    /// while a scanner reads the usage out of them
    async fn stream(
        self,
        provider: &std::sync::Arc<dyn crate::provider::Provider>,
        body: Bytes,
    ) -> Result<PassthroughResponse, LlmError> {
        let response = match self.send(provider, body).await {
            Ok(response) => response,
            Err(e) => {
                settle_unserved(&self.context, self.held);
                return Err(e);
            }
        };
        if !response.status().is_success() {
            return self.relay_error(response).await;
        }
        self.record_outcome(true, None);

        // The stream's charge is named up front, in its response headers:
        // its hold is settled under this key when the stream ends
        #[cfg(feature = "billing")]
        if let Some(charge_id) = self.held.as_ref().and_then(|(reservation, _)| reservation.charge_id()) {
            crate::charge::record_charge(&self.context.parts.extensions, charge_id);
        }

        let status = response.status();
        let headers = relayed_headers(response.headers());
        let settle = self.state.stream_settlement(&self.context, &self.served, self.held);
        let stream = PassthroughStream::new(Box::pin(response.bytes_stream()), self.prompt_estimate, settle);
        Ok(PassthroughResponse {
            status,
            headers,
            body: PassthroughBody::Stream(Box::pin(stream)),
            cost: None,
        })
    }
}

/// The upstream response headers the caller may see
fn relayed_headers(upstream: &http::HeaderMap) -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    for name in RELAYED_RESPONSE_HEADERS {
        for value in upstream.get_all(name) {
            headers.append(http::HeaderName::from_static(name), value.clone());
        }
    }
    headers
}

// -- Request body --

/// The request body with its top-level `model` set to `model`
///
/// Every other byte is kept as sent. A body that already names `model` is
/// returned as is
///
/// # Errors
///
/// Returns `LlmError::InvalidRequest` when the body has no top-level `model`
fn with_model(raw: &Bytes, model: &str) -> Result<Bytes, LlmError> {
    #[derive(Deserialize)]
    struct ModelField<'a> {
        #[serde(borrow)]
        model: &'a serde_json::value::RawValue,
    }

    let invalid = || LlmError::InvalidRequest("model is required".to_owned());
    let field: ModelField<'_> = serde_json::from_slice(raw).map_err(|_| invalid())?;
    if serde_json::from_str::<String>(field.model.get()).is_ok_and(|current| current == model) {
        return Ok(raw.clone());
    }

    // The raw value borrows from `raw`, so its span locates the model value
    let start = field.model.get().as_ptr().addr().wrapping_sub(raw.as_ptr().addr());
    let end = start + field.model.get().len();
    let replacement = serde_json::to_vec(model).map_err(|_| invalid())?;

    let mut body = Vec::with_capacity(raw.len() + replacement.len());
    body.extend_from_slice(&raw[..start]);
    body.extend_from_slice(&replacement);
    body.extend_from_slice(&raw[end..]);
    Ok(Bytes::from(body))
}

// -- Usage --

/// Usage fields as an Anthropic response reports them
#[derive(Debug, Default, Clone, Copy)]
struct WireUsage {
    input: Option<u32>,
    output: Option<u32>,
    cache_write: Option<u32>,
    cache_read: Option<u32>,
}

impl WireUsage {
    /// Take every field `usage` reports, leaving the others as they were:
    /// `message_delta` usage is cumulative and may omit what `message_start`
    /// reported
    fn merge(&mut self, usage: &serde_json::Value) {
        let field = |name: &str| {
            usage
                .get(name)
                .and_then(serde_json::Value::as_u64)
                .map(|tokens| u32::try_from(tokens).unwrap_or(u32::MAX))
        };
        self.input = field("input_tokens").or(self.input);
        self.output = field("output_tokens").or(self.output);
        self.cache_write = field("cache_creation_input_tokens").or(self.cache_write);
        self.cache_read = field("cache_read_input_tokens").or(self.cache_read);
    }

    /// Whether the upstream reported anything
    const fn is_reported(&self) -> bool {
        self.input.is_some() || self.output.is_some() || self.cache_write.is_some() || self.cache_read.is_some()
    }
}

/// The billable usage of what the upstream reported, falling back to
/// `prompt_estimate` input tokens and `output_tokens` output when it
/// reported no prompt size or output
fn usage_of(wire: &WireUsage, prompt_estimate: u32, output_tokens: u32) -> Usage {
    let prompt_tokens = wire.input.unwrap_or(prompt_estimate);
    let completion_tokens = wire.output.unwrap_or(output_tokens);
    let cache_write_tokens = wire.cache_write.unwrap_or(0);
    let cache_read_tokens = wire.cache_read.unwrap_or(0);
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens
            .saturating_add(completion_tokens)
            .saturating_add(cache_write_tokens)
            .saturating_add(cache_read_tokens),
        cache_write_tokens,
        cache_read_tokens,
        cost: None,
    }
}

/// The usage a non-streamed Messages response reports, `None` when it has none
fn response_usage(body: &[u8]) -> Option<Usage> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    let mut wire = WireUsage::default();
    wire.merge(value.get("usage")?);
    wire.is_reported().then(|| usage_of(&wire, 0, 0))
}

/// Reads the usage out of an SSE byte stream without touching it
///
/// `message_start` carries the input and cache token counts and `message_delta`
/// the cumulative output (and, on newer API versions, the counts again), so
/// the last value of each field wins
#[derive(Debug, Default)]
struct UsageScanner {
    line: Vec<u8>,
    skipping: bool,
    usage: WireUsage,
    /// Whether the final `message_delta` usage arrived
    final_reported: bool,
    /// Text, thinking, and tool input streamed so far, for a stream that ends
    /// before its final usage
    output_chars: usize,
}

impl UsageScanner {
    fn push(&mut self, chunk: &[u8]) {
        for segment in chunk.split_inclusive(|byte| *byte == b'\n') {
            let ends_line = segment.last() == Some(&b'\n');
            if !self.skipping {
                if self.line.len() + segment.len() > MAX_SCANNED_LINE_BYTES {
                    self.skipping = true;
                    self.line.clear();
                } else {
                    self.line.extend_from_slice(segment);
                }
            }
            if ends_line {
                if !self.skipping {
                    let line = std::mem::take(&mut self.line);
                    self.scan_line(&line);
                }
                self.skipping = false;
                self.line.clear();
            }
        }
    }

    fn scan_line(&mut self, line: &[u8]) {
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let carries = |needle: &[u8]| data.windows(needle.len()).any(|window| window == needle);
        // Only the events that carry usage or streamed output are parsed
        if !carries(b"\"usage\"") && !carries(b"\"content_block_delta\"") {
            return;
        }
        let Ok(event) = serde_json::from_slice::<serde_json::Value>(data.trim_ascii()) else {
            return;
        };
        match event.get("type").and_then(serde_json::Value::as_str) {
            Some("message_start") => {
                if let Some(usage) = event.get("message").and_then(|message| message.get("usage")) {
                    self.usage.merge(usage);
                }
            }
            Some("message_delta") => {
                if let Some(usage) = event.get("usage") {
                    self.usage.merge(usage);
                    self.final_reported = true;
                }
            }
            Some("content_block_delta") => {
                if let Some(delta) = event.get("delta") {
                    self.output_chars += ["text", "partial_json", "thinking"]
                        .iter()
                        .filter_map(|field| delta.get(*field).and_then(serde_json::Value::as_str))
                        .map(str::len)
                        .sum::<usize>();
                }
            }
            _ => {}
        }
    }

    /// The usage to bill the stream so far: what the upstream reported, with
    /// the output streamed standing in for a final report that never came
    fn billable(&self, prompt_estimate: u32) -> Usage {
        let streamed = u32::try_from(self.output_chars.div_ceil(4)).unwrap_or(u32::MAX);
        let mut wire = self.usage;
        if !self.final_reported {
            wire.output = Some(wire.output.unwrap_or(0).max(streamed));
        }
        usage_of(&wire, prompt_estimate, 0)
    }
}

/// A relayed stream that settles its usage exactly once when it terminates
///
/// Bytes pass through untouched. Settlement runs when the upstream ends
/// (the stream's end is held back until it lands or [`SETTLE_WAIT`] passes,
/// so the wallet debit exists by the time the caller sees the stream end),
/// when the upstream fails partway, or when the caller disconnects and the
/// stream is dropped (settled in the background)
struct PassthroughStream {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    scanner: UsageScanner,
    prompt_estimate: u32,
    settle: Option<Settle>,
    failed: bool,
    waiting: Option<(tokio::task::JoinHandle<()>, Pin<Box<tokio::time::Sleep>>)>,
}

impl PassthroughStream {
    fn new(
        inner: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
        prompt_estimate: u32,
        settle: Settle,
    ) -> Self {
        Self {
            inner,
            scanner: UsageScanner::default(),
            prompt_estimate,
            settle: Some(settle),
            failed: false,
            waiting: None,
        }
    }

    /// Start the settlement, once
    fn start_settlement(&mut self) -> Option<Settling> {
        let settle = self.settle.take()?;
        // A stream the upstream cut short is charged only what it reported
        // and delivered (never the pre-request estimate); one that ended
        // without reporting its prompt falls back to the estimate
        let usage = if self.failed {
            self.scanner.billable(0)
        } else {
            if !self.scanner.usage.is_reported() {
                tracing::info!("passthrough stream ended without usage, settling on an estimate");
            }
            self.scanner.billable(self.prompt_estimate)
        };
        Some(settle(usage))
    }
}

impl Stream for PassthroughStream {
    type Item = Result<Bytes, LlmError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some((task, deadline)) = this.waiting.as_mut() {
                if task.poll_unpin(cx).is_pending() {
                    if deadline.as_mut().poll(cx).is_pending() {
                        return Poll::Pending;
                    }
                    tracing::warn!("stream settlement still in flight, ending the stream without it");
                }
                this.waiting = None;
                return Poll::Ready(None);
            }

            match this.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    this.scanner.push(&chunk);
                    return Poll::Ready(Some(Ok(chunk)));
                }
                Poll::Ready(Some(Err(e))) => {
                    this.failed = true;
                    return Poll::Ready(Some(Err(LlmError::Streaming(e.to_string()))));
                }
                Poll::Ready(None) => {
                    let Some(task) = this.start_settlement().and_then(spawn) else {
                        return Poll::Ready(None);
                    };
                    this.waiting = Some((task, Box::pin(tokio::time::sleep(SETTLE_WAIT))));
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl Drop for PassthroughStream {
    fn drop(&mut self) {
        if let Some(settling) = self.start_settlement() {
            spawn(settling);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(body: &str) -> Bytes {
        Bytes::from(body.to_owned())
    }

    #[test]
    fn the_model_is_rewritten_in_place_and_nothing_else_moves() {
        let body = raw(
            r#"{ "system": [{"type":"text","text":"a","cache_control":{"type":"ephemeral"}}],  "model" : "anthropic/claude-x" ,"max_tokens":5}"#,
        );
        let out = with_model(&body, "claude-x").unwrap();
        assert_eq!(
            out,
            raw(
                r#"{ "system": [{"type":"text","text":"a","cache_control":{"type":"ephemeral"}}],  "model" : "claude-x" ,"max_tokens":5}"#
            )
        );
    }

    #[test]
    fn a_body_already_naming_the_model_is_untouched() {
        let body = raw(r#"{"model":"claude-x","messages":[]}"#);
        assert_eq!(with_model(&body, "claude-x").unwrap(), body);
    }

    #[test]
    fn only_the_top_level_model_is_rewritten() {
        let body = raw(r#"{"metadata":{"model":"keep"},"model":"a/b"}"#);
        let out = with_model(&body, "b").unwrap();
        assert_eq!(out, raw(r#"{"metadata":{"model":"keep"},"model":"b"}"#));
    }

    #[test]
    fn a_body_without_a_model_is_refused() {
        assert!(matches!(
            with_model(&raw(r#"{"messages":[]}"#), "x"),
            Err(LlmError::InvalidRequest(_))
        ));
    }

    #[test]
    fn a_non_stream_response_reports_cache_tokens() {
        let body = br#"{"usage":{"input_tokens":10,"output_tokens":20,"cache_creation_input_tokens":300,"cache_read_input_tokens":4000}}"#;
        let usage = response_usage(body).unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cache_write_tokens,
                usage.cache_read_tokens,
                usage.total_tokens
            ),
            (10, 20, 300, 4000, 4330)
        );
        assert!(response_usage(br#"{"id":"x"}"#).is_none());
    }

    #[test]
    fn the_scanner_reads_usage_across_chunk_boundaries() {
        let start = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"cache_creation_input_tokens\":7,\"cache_read_input_tokens\":90,\"output_tokens\":1}}}\n\n";
        let text =
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"usage\"}}\n\n";
        let delta = "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":42}}\n\n";
        let stream = format!("{start}{text}{delta}");

        let mut scanner = UsageScanner::default();
        for chunk in stream.as_bytes().chunks(13) {
            scanner.push(chunk);
        }
        let usage = scanner.billable(0);
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cache_write_tokens,
                usage.cache_read_tokens
            ),
            (12, 42, 7, 90)
        );
    }

    #[test]
    fn a_stream_without_usage_is_billed_on_the_estimate() {
        let usage = UsageScanner::default().billable(123);
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (123, 0));
    }

    #[test]
    fn a_stream_cut_before_its_final_usage_is_billed_the_output_it_streamed() {
        let mut scanner = UsageScanner::default();
        scanner.push(b"data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":200,\"output_tokens\":1}}}\n\n");
        scanner.push(
            b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"12345678\"}}\n\n",
        );
        let usage = scanner.billable(1000);
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (200, 2));
    }
}
