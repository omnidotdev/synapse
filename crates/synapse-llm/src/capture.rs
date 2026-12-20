//! Hand-off of completed exchanges for opt-in AI training sample capture
//!
//! A product forwards its end user's own identity token in
//! [`USER_TOKEN_HEADER`]; the server strips it from the request and attaches
//! it as a [`UserToken`] extension, so no header forwarding rule can ever
//! send it to a provider. When a [`SampleSink`] is installed, the completion
//! handlers copy the caller's prompt (inline media omitted) and, once the
//! response succeeded, offer the exchange to the sink. Only a request made
//! with a product key (one carrying an app id) the sink captures for is ever
//! copied, and only when its prompt fits one sample. Whether the user
//! consented is decided by the sink, off the request path: nothing here
//! waits on it, and a request without a token is never copied
//!
//! A Messages request passed through to Anthropic unchanged is captured from
//! the JSON body it forwarded and the response the upstream sent back (its
//! JSON, or the message rebuilt from its SSE events), read alongside the
//! bytes relayed to the caller without changing them

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::Bytes;
use futures_util::Stream;
use secrecy::SecretString;
use serde_json::{Map, Value, json};
use synapse_core::RequestContext;

use crate::error::LlmError;
use crate::passthrough::{PassthroughBody, PassthroughResponse, is_event_stream};
use crate::protocol::anthropic::AnthropicResponse;
use crate::protocol::openai::{OpenAiContent, OpenAiContentPart, OpenAiMessage, OpenAiRequest, OpenAiResponse};
use crate::types::response::build_tool_call;
use crate::types::{Choice, ChoiceMessage, CompletionResponse, FinishReason, StreamEvent};

/// Header a product forwards its end user's identity token in
pub const USER_TOKEN_HEADER: &str = "x-omni-user-token";

/// Largest request body whose prompt is built for capture
///
/// A larger body is mostly inline media, which is omitted from samples
/// anyway. The prompt built from a body at most this large is then held only
/// when it fits the sink's sample size limit, so no request ever keeps a
/// copy larger than one sample
pub const MAX_CAPTURED_BODY_BYTES: usize = 8 << 20;

/// Most output text a stream accumulates for capture; past it the stream is
/// not captured (its sample would exceed the size cap)
pub const MAX_CAPTURED_OUTPUT_BYTES: usize = 1 << 20;

/// The end user's identity token, held as a request extension
#[derive(Clone)]
pub struct UserToken(SecretString);

impl UserToken {
    /// Wrap a token taken from [`USER_TOKEN_HEADER`]
    pub const fn new(token: SecretString) -> Self {
        Self(token)
    }

    /// The token itself
    pub const fn secret(&self) -> &SecretString {
        &self.0
    }
}

impl std::fmt::Debug for UserToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UserToken([REDACTED])")
    }
}

/// Endpoint an exchange was served on
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureEndpoint {
    /// Anthropic-compatible `/v1/messages`
    Messages,
    /// `OpenAI`-compatible `/v1/chat/completions`
    ChatCompletions,
}

impl CaptureEndpoint {
    /// Name recorded on a sample
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Messages => "messages",
            Self::ChatCompletions => "chat.completions",
        }
    }
}

/// A successful exchange offered for capture
pub struct Exchange {
    /// The end user's identity token, to verify consent with
    pub token: UserToken,
    /// Product that made the call
    pub product: String,
    /// Endpoint the exchange was served on
    pub endpoint: CaptureEndpoint,
    /// Model that served the request
    pub model: String,
    /// The caller's prompt, inline media omitted
    pub prompt: Value,
    /// The final assistant output and stop reason
    pub output: Value,
}

impl std::fmt::Debug for Exchange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Exchange")
            .field("product", &self.product)
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

/// Receives exchanges for capture
///
/// Every method is called on the request path and must return at once:
/// consent verification and storage happen elsewhere
pub trait SampleSink: Send + Sync {
    /// Whether a request from `product` (the calling key's app id) carrying
    /// `token` could be captured; false skips copying its prompt. Cheap and
    /// synchronous (a whitelist and cache lookup)
    fn wants(&self, token: &UserToken, product: &str) -> bool;

    /// Largest serialized sample kept, in bytes: a prompt is never copied
    /// past it, and an exchange whose prompt and output together exceed it
    /// is never offered
    fn max_sample_bytes(&self) -> usize;

    /// Hand off a successful exchange, never blocking. Its prompt and output
    /// together fit [`Self::max_sample_bytes`]
    fn offer(&self, exchange: Exchange);
}

/// A request being captured, waiting for its output
pub(crate) struct PendingCapture {
    sink: Arc<dyn SampleSink>,
    token: UserToken,
    product: String,
    endpoint: CaptureEndpoint,
    prompt: Value,
    /// Serialized size of `prompt`
    prompt_bytes: usize,
}

impl PendingCapture {
    /// Start capturing a request when a sink is installed, the caller
    /// forwarded a user token, and the request was made with a product key
    /// the sink captures for
    ///
    /// `body_len` is the size of the body as received (streamed or not).
    /// `prompt` is called only for a body of at most
    /// [`MAX_CAPTURED_BODY_BYTES`], with the sink's sample size limit as its
    /// budget: it copies within that budget and answers `None` once past it,
    /// so no copy larger than about one sample is ever made, queued, or held
    pub(crate) fn begin(
        sink: Option<&Arc<dyn SampleSink>>,
        context: &RequestContext,
        endpoint: CaptureEndpoint,
        body_len: usize,
        prompt: impl FnOnce(usize) -> Option<Value>,
    ) -> Option<Self> {
        let sink = sink?;
        let token = context.parts.extensions.get::<UserToken>()?;
        // Only a product key is ever captured: a key without an app id is a
        // direct customer's, whose end users never opted in through Omni
        let product = synapse_auth::resolved_key(&context.parts.extensions)
            .and_then(|key| key.app_id.as_deref())
            .filter(|app_id| !app_id.is_empty())?;
        if body_len > MAX_CAPTURED_BODY_BYTES || !sink.wants(token, product) {
            return None;
        }
        let max_bytes = sink.max_sample_bytes();
        let prompt = prompt(max_bytes)?;
        let prompt_bytes = serialized_len(&prompt, max_bytes)?;

        Some(Self {
            sink: Arc::clone(sink),
            token: token.clone(),
            product: product.to_owned(),
            endpoint,
            prompt,
            prompt_bytes,
        })
    }

    /// Offer the exchange once its response succeeded
    pub(crate) fn finish(self, model: String, response: CompletionResponse) {
        let output = output_for(self.endpoint, response);
        self.offer(model, output);
    }

    /// Offer the exchange with its output already in wire form, unless the
    /// prompt and output together exceed the sink's sample size limit (the
    /// sample could never be kept, so it is never queued)
    fn offer(self, model: String, output: Value) {
        let room = self.sink.max_sample_bytes().saturating_sub(self.prompt_bytes);
        if serialized_len(&output, room).is_none() {
            return;
        }
        self.sink.offer(Exchange {
            token: self.token,
            product: self.product,
            endpoint: self.endpoint,
            model,
            prompt: self.prompt,
            output,
        });
    }
}

/// The serialized size of `value` when it is at most `limit` bytes, counted
/// without building the serialized form and stopping once past the limit
fn serialized_len<T: serde::Serialize + ?Sized>(value: &T, limit: usize) -> Option<usize> {
    struct Counter {
        written: usize,
        limit: usize,
    }

    impl std::io::Write for Counter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.written = self.written.saturating_add(buf.len());
            if self.written > self.limit {
                return Err(std::io::Error::other("over the sample size limit"));
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut counter = Counter { written: 0, limit };
    serde_json::to_writer(&mut counter, value).ok()?;
    Some(counter.written)
}

// -- Budgeted copies --

/// Bytes a prompt copy may still use: each value copied is charged about its
/// serialized size, and the copy gives up once the budget runs out, so the
/// largest copy ever made is about one sample
struct Budget(usize);

impl Budget {
    /// Spend `bytes`, `None` when they are not left
    fn charge(&mut self, bytes: usize) -> Option<()> {
        self.0 = self.0.checked_sub(bytes)?;
        Some(())
    }
}

/// A copy of a string within `budget`
fn string_within(text: &str, budget: &mut Budget) -> Option<Value> {
    budget.charge(text.len().saturating_add(2))?;
    Some(Value::String(text.to_owned()))
}

/// A copy of a media-free typed value within `budget`, sized exactly before
/// anything is copied
fn serialize_within<T: serde::Serialize + ?Sized>(value: &T, budget: &mut Budget) -> Option<Value> {
    let len = serialized_len(value, budget.0)?;
    budget.charge(len)?;
    serde_json::to_value(value).ok()
}

/// The placeholder kept for a media part, its data never copied
fn placeholder(kind: &'static str, budget: &mut Budget) -> Option<Value> {
    budget.charge(32)?;
    Some(json!({ "type": kind, "omitted": true }))
}

/// A copy of `value` within `budget`; with `omit_media`, every image, audio,
/// file, or document part (at any depth) becomes a placeholder
/// (`{"type":"image","omitted":true}`) without its data or URL being copied
fn copy_within(value: &Value, budget: &mut Budget, omit_media: bool) -> Option<Value> {
    match value {
        Value::Null => {
            budget.charge(4)?;
            Some(Value::Null)
        }
        Value::Bool(flag) => {
            budget.charge(5)?;
            Some(Value::Bool(*flag))
        }
        Value::Number(number) => {
            budget.charge(number.to_string().len())?;
            Some(Value::Number(number.clone()))
        }
        Value::String(text) => string_within(text, budget),
        Value::Array(items) => {
            budget.charge(2)?;
            items
                .iter()
                .map(|item| {
                    budget.charge(1)?;
                    copy_within(item, budget, omit_media)
                })
                .collect::<Option<Vec<_>>>()
                .map(Value::Array)
        }
        Value::Object(map) => {
            if omit_media && let Some(kind) = map.get("type").and_then(Value::as_str).and_then(media_kind) {
                return placeholder(kind, budget);
            }
            copy_entries(map, budget, |_, value, budget| copy_within(value, budget, omit_media))
        }
    }
}

/// A copy of an object within `budget`, each value copied by `copy`
fn copy_entries(
    map: &Map<String, Value>,
    budget: &mut Budget,
    mut copy: impl FnMut(&str, &Value, &mut Budget) -> Option<Value>,
) -> Option<Value> {
    budget.charge(2)?;
    let mut copied = Map::new();
    for (key, value) in map {
        budget.charge(key.len().saturating_add(4))?;
        let value = copy(key, value, budget)?;
        copied.insert(key.clone(), value);
    }
    Some(Value::Object(copied))
}

// -- Prompts --

/// The prompt of an Anthropic Messages request body, copied within
/// `max_bytes` (`None` once past it)
///
/// Keeps its system prompt, messages, and tools, with inline media omitted
/// and thinking blocks replayed by the client left out
///
/// An array `system` is kept as its text blocks joined, the form a string
/// `system` has
pub fn anthropic_prompt(body: &Value, max_bytes: usize) -> Option<Value> {
    let mut budget = Budget(max_bytes);
    let mut prompt = Map::new();
    if let Some(system) = body.get("system")
        && let Some(len) = system_text_len(system)
    {
        budget.charge(len.saturating_add(12))?;
        if let Some(text) = system_text(system) {
            prompt.insert("system".to_owned(), Value::String(text));
        }
    }
    let messages = match body.get("messages") {
        Some(Value::Array(messages)) => {
            budget.charge(2)?;
            let copied = messages
                .iter()
                .map(|message| {
                    budget.charge(1)?;
                    anthropic_message(message, &mut budget)
                })
                .collect::<Option<Vec<_>>>()?;
            Value::Array(copied)
        }
        Some(other) => copy_within(other, &mut budget, true)?,
        None => Value::Null,
    };
    prompt.insert("messages".to_owned(), messages);
    if let Some(tools) = body.get("tools").filter(|tools| !tools.is_null()) {
        prompt.insert("tools".to_owned(), copy_within(tools, &mut budget, false)?);
    }
    Some(Value::Object(prompt))
}

/// One Anthropic message within `budget`, media omitted and the thinking
/// blocks a client replays in its content left out
fn anthropic_message(message: &Value, budget: &mut Budget) -> Option<Value> {
    let Value::Object(map) = message else {
        return copy_within(message, budget, true);
    };
    copy_entries(map, budget, |key, value, budget| match (key, value) {
        ("content", Value::Array(blocks)) => {
            budget.charge(2)?;
            blocks
                .iter()
                .filter(|block| !is_thinking(block))
                .map(|block| {
                    budget.charge(1)?;
                    copy_within(block, budget, true)
                })
                .collect::<Option<Vec<_>>>()
                .map(Value::Array)
        }
        _ => copy_within(value, budget, true),
    })
}

/// The length of a `system` prompt's text, as [`system_text`] joins it,
/// without building it
fn system_text_len(system: &Value) -> Option<usize> {
    match system {
        Value::String(text) => Some(text.len()),
        Value::Array(blocks) => {
            let texts: Vec<usize> = blocks
                .iter()
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .map(str::len)
                .collect();
            Some(texts.iter().sum::<usize>() + 2 * texts.len().saturating_sub(1))
        }
        _ => None,
    }
}

/// The text of a `system` prompt, a string or an array of text blocks
fn system_text(system: &Value) -> Option<String> {
    match system {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => Some(
            blocks
                .iter()
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n\n"),
        ),
        _ => None,
    }
}

/// Whether a content block is extended thinking, which samples leave out
fn is_thinking(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("thinking" | "redacted_thinking")
    )
}

/// The prompt of an `OpenAI`-format request: its messages (system prompt
/// included) and tools, inline media omitted, copied within `max_bytes`
/// (`None` once past it)
pub fn openai_prompt(request: &OpenAiRequest, max_bytes: usize) -> Option<Value> {
    let mut budget = Budget(max_bytes);
    budget.charge(2)?;
    let messages = request
        .messages
        .iter()
        .map(|message| {
            budget.charge(1)?;
            openai_message(message, &mut budget)
        })
        .collect::<Option<Vec<_>>>()?;
    let mut prompt = Map::new();
    prompt.insert("messages".to_owned(), Value::Array(messages));
    if let Some(ref tools) = request.tools {
        prompt.insert("tools".to_owned(), serialize_within(tools, &mut budget)?);
    }
    Some(Value::Object(prompt))
}

/// One `OpenAI` message within `budget`, in its wire shape with every image
/// part a placeholder whose URL or data is never copied
fn openai_message(message: &OpenAiMessage, budget: &mut Budget) -> Option<Value> {
    let mut copied = Map::new();
    copied.insert("role".to_owned(), string_within(&message.role, budget)?);
    if let Some(ref content) = message.content {
        let content = match content {
            OpenAiContent::Text(text) => string_within(text, budget)?,
            OpenAiContent::Parts(parts) => Value::Array(
                parts
                    .iter()
                    .map(|part| {
                        budget.charge(1)?;
                        match part {
                            OpenAiContentPart::Text { .. } => serialize_within(part, budget),
                            OpenAiContentPart::ImageUrl { .. } => placeholder("image", budget),
                        }
                    })
                    .collect::<Option<Vec<_>>>()?,
            ),
        };
        copied.insert("content".to_owned(), content);
    }
    if let Some(ref name) = message.name {
        copied.insert("name".to_owned(), string_within(name, budget)?);
    }
    if let Some(ref tool_calls) = message.tool_calls {
        copied.insert("tool_calls".to_owned(), serialize_within(tool_calls, budget)?);
    }
    if let Some(ref tool_call_id) = message.tool_call_id {
        copied.insert("tool_call_id".to_owned(), string_within(tool_call_id, budget)?);
    }
    Some(Value::Object(copied))
}

/// The placeholder type for a media content part, `None` for other parts
fn media_kind(part_type: &str) -> Option<&'static str> {
    match part_type {
        "image" | "image_url" => Some("image"),
        "input_audio" | "audio" => Some("audio"),
        "file" => Some("file"),
        "document" => Some("document"),
        _ => None,
    }
}

// -- Outputs --

/// The final assistant output of an exchange, in its endpoint's wire format:
/// `{"content":[...],"stopReason":...}` for messages,
/// `{"message":{...},"finishReason":...}` for chat completions
pub fn output_for(endpoint: CaptureEndpoint, response: CompletionResponse) -> Value {
    match endpoint {
        CaptureEndpoint::Messages => {
            let wire: AnthropicResponse = response.into();
            json!({
                "content": serde_json::to_value(&wire.content).unwrap_or(Value::Null),
                "stopReason": wire.stop_reason,
            })
        }
        CaptureEndpoint::ChatCompletions => {
            let wire: OpenAiResponse = response.into();
            let choice = wire.choices.into_iter().next();
            json!({
                "message": choice.as_ref().map(|c| serde_json::to_value(&c.message).unwrap_or(Value::Null)),
                "finishReason": choice.and_then(|c| c.finish_reason),
            })
        }
    }
}

// -- Streams --

/// The output of a stream, rebuilt from the deltas it carried
#[derive(Debug, Default)]
pub(crate) struct StreamOutput {
    text: String,
    tool_calls: BTreeMap<u32, (String, String, String)>,
    finish_reason: Option<FinishReason>,
    bytes: usize,
    oversized: bool,
}

impl StreamOutput {
    /// Account one delta of the first choice
    fn observe(&mut self, event: &StreamEvent) {
        let StreamEvent::Delta(delta) = event else {
            return;
        };
        if delta.index != 0 || self.oversized {
            return;
        }
        if let Some(ref content) = delta.content {
            self.add_bytes(content.len());
            self.text.push_str(content);
        }
        if let Some(ref tool_call) = delta.tool_call {
            let entry = self.tool_calls.entry(tool_call.index).or_default();
            if let Some(ref id) = tool_call.id {
                entry.0.clone_from(id);
            }
            if let Some(ref function) = tool_call.function {
                if let Some(ref name) = function.name {
                    entry.1.push_str(name);
                }
                if let Some(ref arguments) = function.arguments {
                    entry.2.push_str(arguments);
                }
            }
            let added = tool_call.function.as_ref().map_or(0, |f| {
                f.name.as_deref().map_or(0, str::len) + f.arguments.as_deref().map_or(0, str::len)
            });
            self.add_bytes(added);
        }
        if let Some(ref reason) = delta.finish_reason {
            self.finish_reason = Some(reason.clone());
        }
    }

    fn add_bytes(&mut self, len: usize) {
        self.bytes = self.bytes.saturating_add(len);
        if self.bytes > MAX_CAPTURED_OUTPUT_BYTES {
            self.oversized = true;
            self.text = String::new();
            self.tool_calls.clear();
        }
    }

    /// The equivalent non-streamed response
    fn into_response(self, model: &str) -> CompletionResponse {
        let tool_calls: Vec<_> = self
            .tool_calls
            .into_values()
            .map(|(id, name, arguments)| build_tool_call(id, name, arguments))
            .collect();
        let message = ChoiceMessage {
            role: "assistant".to_owned(),
            content: (!self.text.is_empty()).then_some(self.text),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        };
        CompletionResponse {
            id: String::new(),
            object: "chat.completion".to_owned(),
            created: 0,
            model: model.to_owned(),
            choices: vec![Choice {
                index: 0,
                message,
                finish_reason: self.finish_reason,
            }],
            usage: None,
        }
    }
}

/// A stream that offers its exchange for capture once it completes without
/// error. A stream dropped early (client disconnect) or failed partway is
/// never captured
pub(crate) struct CapturingStream<S> {
    inner: S,
    model: String,
    pending: Option<PendingCapture>,
    output: StreamOutput,
}

impl<S> CapturingStream<S> {
    pub(crate) fn new(inner: S, model: String, pending: PendingCapture) -> Self {
        Self {
            inner,
            model,
            pending: Some(pending),
            output: StreamOutput::default(),
        }
    }

    fn complete(&mut self) {
        if let Some(pending) = self.pending.take() {
            let output = std::mem::take(&mut self.output);
            if !output.oversized {
                pending.finish(self.model.clone(), output.into_response(&self.model));
            }
        }
    }
}

impl<S> Stream for CapturingStream<S>
where
    S: Stream<Item = Result<StreamEvent, LlmError>> + Unpin,
{
    type Item = Result<StreamEvent, LlmError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        let polled = Pin::new(&mut this.inner).poll_next(cx);
        match &polled {
            Poll::Ready(Some(Ok(event))) => {
                if this.pending.is_some() {
                    this.output.observe(event);
                    if matches!(event, StreamEvent::Done) {
                        this.complete();
                    }
                }
            }
            Poll::Ready(Some(Err(_))) => {
                this.pending = None;
            }
            Poll::Ready(None) => this.complete(),
            Poll::Pending => {}
        }
        polled
    }
}

// -- Anthropic passthrough --

/// Longest SSE line a passthrough capture buffers; a longer one leaves the
/// stream uncaptured (its sample would exceed the size cap)
const MAX_SSE_LINE_BYTES: usize = MAX_CAPTURED_OUTPUT_BYTES + (64 << 10);

impl PendingCapture {
    /// Watch a passthrough response for its final output, offering the
    /// exchange once it completed successfully
    ///
    /// The response is returned as it came: a whole body is read on its own
    /// task, and a stream's bytes are observed as they pass, never changed
    pub(crate) fn watch_passthrough(self, response: PassthroughResponse, model: &str) -> PassthroughResponse {
        if !response.status.is_success() {
            return response;
        }
        let PassthroughResponse {
            status,
            headers,
            body,
            cost,
        } = response;
        let model = model.to_owned();
        let body = match body {
            PassthroughBody::Bytes(bytes) => {
                let is_sse = is_event_stream(&headers);
                let read = bytes.clone();
                tokio::spawn(async move { self.finish_passthrough(&read, is_sse, model) });
                PassthroughBody::Bytes(bytes)
            }
            PassthroughBody::Stream(stream) => {
                PassthroughBody::Stream(Box::pin(CapturingPassthrough::new(stream, model, self)))
            }
        };
        PassthroughResponse {
            status,
            headers,
            body,
            cost,
        }
    }

    /// Offer a whole passthrough body's exchange, when its message is
    /// complete
    fn finish_passthrough(self, body: &[u8], is_sse: bool, model: String) {
        if body.len() > MAX_CAPTURED_BODY_BYTES {
            return;
        }
        let read = if is_sse {
            let mut output = MessagesStreamOutput::default();
            output.push(body);
            output.push(b"\n");
            output.finish()
        } else {
            anthropic_output(body)
        };
        if let Some((served_model, output)) = read {
            self.offer(served_model.unwrap_or(model), output);
        }
    }
}

/// The model and final output of an Anthropic Messages JSON response,
/// thinking left out
pub fn anthropic_output(body: &[u8]) -> Option<(Option<String>, Value)> {
    let response: Value = serde_json::from_slice(body).ok()?;
    let content = response.get("content")?.as_array()?;
    let model = response.get("model").and_then(Value::as_str).map(str::to_owned);
    let stop_reason = response.get("stop_reason").cloned().unwrap_or(Value::Null);
    Some((model, messages_output(content.iter().cloned(), stop_reason)))
}

/// A Messages output, `{"content":[...],"stopReason":...}`, thinking left out
fn messages_output(content: impl Iterator<Item = Value>, stop_reason: Value) -> Value {
    let content: Vec<Value> = content.filter(|block| !is_thinking(block)).collect();
    let mut output = Map::new();
    output.insert("content".to_owned(), Value::Array(content));
    output.insert("stopReason".to_owned(), stop_reason);
    Value::Object(output)
}

/// The final message of an Anthropic SSE stream, rebuilt from its events
///
/// Usable only once `message_stop` arrived with no `error` event before it,
/// every event was readable, and the output stayed under the size cap
#[derive(Debug, Default)]
pub(crate) struct MessagesStreamOutput {
    line: Vec<u8>,
    model: Option<String>,
    blocks: BTreeMap<u64, Value>,
    /// Streamed tool input of blocks not stopped yet
    tool_input: BTreeMap<u64, String>,
    stop_reason: Option<Value>,
    bytes: usize,
    stopped: bool,
    unusable: bool,
}

impl MessagesStreamOutput {
    /// Read a chunk of the stream's bytes
    pub(crate) fn push(&mut self, chunk: &[u8]) {
        for segment in chunk.split_inclusive(|byte| *byte == b'\n') {
            if self.unusable {
                return;
            }
            if self.line.len() + segment.len() > MAX_SSE_LINE_BYTES {
                self.give_up();
                return;
            }
            self.line.extend_from_slice(segment);
            if segment.last() == Some(&b'\n') {
                let line = std::mem::take(&mut self.line);
                self.scan_line(&line);
                self.line = line;
                self.line.clear();
            }
        }
    }

    /// The served model and final output, when the stream completed
    pub(crate) fn finish(self) -> Option<(Option<String>, Value)> {
        if self.unusable || !self.stopped || !self.tool_input.is_empty() {
            return None;
        }
        let stop_reason = self.stop_reason.unwrap_or(Value::Null);
        Some((self.model, messages_output(self.blocks.into_values(), stop_reason)))
    }

    fn give_up(&mut self) {
        *self = Self {
            unusable: true,
            ..Self::default()
        };
    }

    fn add_bytes(&mut self, len: usize) {
        self.bytes = self.bytes.saturating_add(len);
        if self.bytes > MAX_CAPTURED_OUTPUT_BYTES {
            self.give_up();
        }
    }

    fn scan_line(&mut self, line: &[u8]) {
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let data = data.trim_ascii();
        if data.is_empty() {
            return;
        }
        let Ok(event) = serde_json::from_slice::<Value>(data) else {
            self.give_up();
            return;
        };
        let index = event.get("index").and_then(Value::as_u64);
        match event.get("type").and_then(Value::as_str) {
            Some("message_start") => {
                self.model = event
                    .pointer("/message/model")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
            }
            Some("content_block_start") => match (index, event.get("content_block")) {
                (Some(index), Some(block)) if block.is_object() => {
                    if !is_thinking(block) {
                        self.add_bytes(data.len());
                        self.blocks.insert(index, block.clone());
                    }
                }
                _ => self.give_up(),
            },
            Some("content_block_delta") => match (index, event.get("delta")) {
                (Some(index), Some(delta)) => self.apply_delta(index, delta),
                _ => self.give_up(),
            },
            Some("content_block_stop") => {
                if let Some(index) = index {
                    self.stop_block(index);
                }
            }
            Some("message_delta") => {
                if let Some(reason) = event.pointer("/delta/stop_reason").filter(|reason| !reason.is_null()) {
                    self.stop_reason = Some(reason.clone());
                }
            }
            Some("message_stop") => self.stopped = true,
            Some("error") => self.give_up(),
            _ => {}
        }
    }

    fn apply_delta(&mut self, index: u64, delta: &Value) {
        let field = |name: &str| delta.get(name).and_then(Value::as_str);
        match delta.get("type").and_then(Value::as_str) {
            Some("text_delta") => {
                let Some(text) = field("text") else {
                    return self.give_up();
                };
                self.add_bytes(text.len());
                match self.blocks.get_mut(&index).and_then(Value::as_object_mut) {
                    Some(block) => match block.get_mut("text") {
                        Some(Value::String(existing)) => existing.push_str(text),
                        _ => {
                            block.insert("text".to_owned(), Value::String(text.to_owned()));
                        }
                    },
                    None => self.give_up(),
                }
            }
            Some("input_json_delta") => {
                let Some(json) = field("partial_json") else {
                    return self.give_up();
                };
                if !self.blocks.contains_key(&index) {
                    return self.give_up();
                }
                self.add_bytes(json.len());
                if !self.unusable {
                    self.tool_input.entry(index).or_default().push_str(json);
                }
            }
            Some("citations_delta") => {
                let Some(citation) = delta.get("citation") else {
                    return self.give_up();
                };
                self.add_bytes(citation.to_string().len());
                match self.blocks.get_mut(&index).and_then(Value::as_object_mut) {
                    Some(block) => match block.get_mut("citations") {
                        Some(Value::Array(citations)) => citations.push(citation.clone()),
                        _ => {
                            block.insert("citations".to_owned(), Value::Array(vec![citation.clone()]));
                        }
                    },
                    None => self.give_up(),
                }
            }
            // Thinking and its signature are not kept
            _ => {}
        }
    }

    /// Set a stopped block's streamed tool input
    fn stop_block(&mut self, index: u64) {
        let Some(json) = self.tool_input.remove(&index) else {
            return;
        };
        if json.trim().is_empty() {
            return;
        }
        let Ok(input) = serde_json::from_str::<Value>(&json) else {
            return self.give_up();
        };
        if let Some(block) = self.blocks.get_mut(&index).and_then(Value::as_object_mut) {
            block.insert("input".to_owned(), input);
        }
    }
}

/// A passthrough stream that offers its exchange once it ends, reading the
/// final message out of the bytes it relays unchanged
///
/// A stream that fails, carries an `error` event, ends before
/// `message_stop`, or is dropped early (client disconnect) is never captured
pub(crate) struct CapturingPassthrough {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, LlmError>> + Send>>,
    model: String,
    pending: Option<PendingCapture>,
    output: MessagesStreamOutput,
}

impl CapturingPassthrough {
    pub(crate) fn new(
        inner: Pin<Box<dyn Stream<Item = Result<Bytes, LlmError>> + Send>>,
        model: String,
        pending: PendingCapture,
    ) -> Self {
        Self {
            inner,
            model,
            pending: Some(pending),
            output: MessagesStreamOutput::default(),
        }
    }

    fn complete(&mut self) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let mut output = std::mem::take(&mut self.output);
        // A last line without its newline is read as the stream's end
        output.push(b"\n");
        if let Some((served_model, output)) = output.finish() {
            pending.offer(served_model.unwrap_or_else(|| self.model.clone()), output);
        }
    }
}

impl Stream for CapturingPassthrough {
    type Item = Result<Bytes, LlmError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        let polled = this.inner.as_mut().poll_next(cx);
        match &polled {
            Poll::Ready(Some(Ok(chunk))) => {
                if this.pending.is_some() {
                    this.output.push(chunk);
                    if this.output.unusable {
                        this.pending = None;
                    }
                }
            }
            Poll::Ready(Some(Err(_))) => this.pending = None,
            Poll::Ready(None) => this.complete(),
            Poll::Pending => {}
        }
        polled
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures_util::StreamExt;

    use super::*;
    use crate::types::{StreamDelta, StreamFunctionCall, StreamToolCall};

    #[derive(Default)]
    struct RecordingSink {
        offered: Mutex<Vec<Exchange>>,
    }

    impl SampleSink for RecordingSink {
        fn wants(&self, _token: &UserToken, product: &str) -> bool {
            product == "facet"
        }

        fn max_sample_bytes(&self) -> usize {
            1024
        }

        fn offer(&self, exchange: Exchange) {
            self.offered.lock().unwrap().push(exchange);
        }
    }

    fn pending(sink: &Arc<RecordingSink>, endpoint: CaptureEndpoint) -> PendingCapture {
        let sink: Arc<dyn SampleSink> = Arc::clone(sink) as Arc<dyn SampleSink>;
        PendingCapture {
            sink,
            token: UserToken::new(SecretString::from("token".to_owned())),
            product: "facet".to_owned(),
            endpoint,
            prompt: json!({ "messages": [] }),
            prompt_bytes: 15,
        }
    }

    fn text(content: &str) -> StreamEvent {
        StreamEvent::Delta(StreamDelta {
            index: 0,
            content: Some(content.to_owned()),
            tool_call: None,
            finish_reason: None,
        })
    }

    /// A request context carrying a user token and, when given, a key
    /// scoped to `app_id`
    fn context(app_id: Option<&str>) -> RequestContext {
        let mut context = RequestContext::empty();
        context
            .parts
            .extensions
            .insert(UserToken::new(SecretString::from("token".to_owned())));
        let key: synapse_auth::ResolvedKey = serde_json::from_value(json!({
            "userId": "usr_1",
            "workspaceId": null,
            "apiKeyId": "key_1",
            "mode": "managed",
            "plan": "pro",
            "appId": app_id,
        }))
        .unwrap();
        synapse_auth::insert_resolved_key(&mut context.parts.extensions, Arc::new(key));
        context
    }

    /// Begin a capture, reporting whether the prompt was built
    fn begin(
        sink: &Arc<RecordingSink>,
        context: &RequestContext,
        body_len: usize,
        prompt: Value,
    ) -> (Option<PendingCapture>, bool) {
        let sink: Arc<dyn SampleSink> = Arc::clone(sink) as Arc<dyn SampleSink>;
        let mut built = false;
        let pending = PendingCapture::begin(Some(&sink), context, CaptureEndpoint::Messages, body_len, |_| {
            built = true;
            Some(prompt)
        });
        (pending, built)
    }

    #[test]
    fn only_a_whitelisted_product_key_is_captured() {
        let sink = Arc::new(RecordingSink::default());
        let prompt = json!({ "messages": [] });

        let (pending, _) = begin(&sink, &context(Some("facet")), 100, prompt.clone());
        assert_eq!(pending.map(|p| p.product), Some("facet".to_owned()));

        for app_id in [None, Some(""), Some("third-party")] {
            let (pending, built) = begin(&sink, &context(app_id), 100, prompt.clone());
            assert!(pending.is_none(), "{app_id:?} is not captured");
            assert!(!built, "{app_id:?} never copies its prompt");
        }

        let mut no_key = RequestContext::empty();
        no_key
            .parts
            .extensions
            .insert(UserToken::new(SecretString::from("token".to_owned())));
        let (pending, built) = begin(&sink, &no_key, 100, prompt);
        assert!(pending.is_none() && !built, "a request without a key is never captured");
    }

    #[test]
    fn an_oversized_body_or_prompt_is_never_held() {
        let sink = Arc::new(RecordingSink::default());

        // The body as received is too large: the prompt is not even built
        let (pending, built) = begin(&sink, &context(Some("facet")), MAX_CAPTURED_BODY_BYTES + 1, json!({}));
        assert!(pending.is_none() && !built);

        // The prompt is larger than one sample: built, then dropped at once
        let large = json!({ "messages": [{ "role": "user", "content": "x".repeat(2048) }] });
        let (pending, built) = begin(&sink, &context(Some("facet")), 4096, large);
        assert!(pending.is_none() && built);

        // A body mostly of omitted media still yields a small prompt
        let small = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        let (pending, _) = begin(&sink, &context(Some("facet")), MAX_CAPTURED_BODY_BYTES, small);
        assert!(pending.is_some());
    }

    #[test]
    fn prompt_size_is_counted_exactly() {
        let value = json!({ "a": "bcd" });
        let len = serde_json::to_vec(&value).unwrap().len();
        assert_eq!(serialized_len(&value, len), Some(len));
        assert_eq!(serialized_len(&value, len - 1), None);
    }

    #[test]
    fn an_exchange_over_the_sample_limit_is_never_offered() {
        let sink = Arc::new(RecordingSink::default());
        // The sink keeps 1024 bytes; the prompt takes 15 of them
        pending(&sink, CaptureEndpoint::Messages).offer("m".to_owned(), json!({ "text": "x".repeat(1100) }));
        assert!(sink.offered.lock().unwrap().is_empty());
        pending(&sink, CaptureEndpoint::Messages).offer("m".to_owned(), json!({ "text": "x".repeat(900) }));
        assert_eq!(sink.offered.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_prompt_is_never_copied_past_its_budget() {
        let long = "x".repeat(4096);
        // Text over the budget: no prompt at all
        let body = json!({ "messages": [{ "role": "user", "content": long }] });
        assert!(anthropic_prompt(&body, 1024).is_none());
        let body = json!({ "system": long, "messages": [] });
        assert!(anthropic_prompt(&body, 1024).is_none());
        let body = json!({ "messages": [], "tools": [{ "name": long }] });
        assert!(anthropic_prompt(&body, 1024).is_none());
        let request: OpenAiRequest =
            serde_json::from_value(json!({ "model": "m", "messages": [{ "role": "user", "content": long }] })).unwrap();
        assert!(openai_prompt(&request, 1024).is_none());

        // Media is never charged, so a large image leaves a small prompt
        let data = "A".repeat(64 << 10);
        let body = json!({ "messages": [{ "role": "user", "content": [
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": data } },
            { "type": "text", "text": "what is this" }
        ] }] });
        let prompt = anthropic_prompt(&body, 1024).unwrap();
        assert_eq!(
            prompt["messages"][0]["content"][0],
            json!({ "type": "image", "omitted": true })
        );
        let request: OpenAiRequest =
            serde_json::from_value(json!({ "model": "m", "messages": [{ "role": "user", "content": [
            { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{data}") } },
            { "type": "text", "text": "what is this" }
        ] }] }))
            .unwrap();
        let prompt = openai_prompt(&request, 1024).unwrap();
        assert_eq!(
            prompt["messages"][0]["content"][0],
            json!({ "type": "image", "omitted": true })
        );
        assert_eq!(prompt["messages"][0]["content"][1]["text"], "what is this");
    }

    #[test]
    fn a_budgeted_openai_prompt_has_the_wire_shape_of_its_messages() {
        // Media-free messages copy to exactly their serialized form, so no
        // message field is dropped
        let request: OpenAiRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                { "role": "system", "content": "be brief" },
                { "role": "user", "name": "ada", "content": [{ "type": "text", "text": "hi" }] },
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "c1", "type": "function", "function": { "name": "f", "arguments": "{}" } }
                ] },
                { "role": "tool", "tool_call_id": "c1", "content": "42" }
            ]
        }))
        .unwrap();
        let prompt = openai_prompt(&request, 1 << 20).unwrap();
        assert_eq!(prompt["messages"], serde_json::to_value(&request.messages).unwrap());
    }

    #[test]
    fn inline_images_are_replaced_with_a_placeholder() {
        let messages = json!([
            { "role": "user", "content": [
                { "type": "text", "text": "what is this" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo=" } },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0KGgo=" } },
                { "type": "tool_result", "tool_use_id": "t1", "content": [
                    { "type": "image", "source": { "type": "url", "data": "https://example.test/a.png" } }
                ] }
            ] }
        ]);
        let messages = copy_within(&messages, &mut Budget(1 << 20), true).unwrap();
        let serialized = messages.to_string();
        assert!(!serialized.contains("iVBORw0KGgo"));
        assert!(!serialized.contains("example.test"));
        assert_eq!(messages[0]["content"][0]["text"], "what is this");
        assert_eq!(messages[0]["content"][1], json!({ "type": "image", "omitted": true }));
        assert_eq!(messages[0]["content"][2], json!({ "type": "image", "omitted": true }));
        assert_eq!(
            messages[0]["content"][3]["content"][0],
            json!({ "type": "image", "omitted": true })
        );
    }

    #[test]
    fn anthropic_prompt_keeps_system_messages_and_tools_only() {
        let body = json!({
            "model": "claude-sonnet-5-5",
            "max_tokens": 100,
            "system": [
                { "type": "text", "text": "be brief", "cache_control": { "type": "ephemeral" } },
                { "type": "text", "text": "be kind" }
            ],
            "temperature": 0.2,
            "thinking": { "type": "enabled", "budget_tokens": 2048 },
            "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": [
                    { "type": "thinking", "thinking": "hidden reasoning", "signature": "sig" },
                    { "type": "redacted_thinking", "data": "opaque" },
                    { "type": "text", "text": "hello" }
                ] },
                { "role": "user", "content": [
                    { "type": "document", "source": { "type": "base64", "media_type": "application/pdf", "data": "JVBERi0x" } },
                    { "type": "text", "text": "summarize" }
                ] }
            ],
            "tools": [{ "name": "lookup", "input_schema": { "type": "object" }, "strict": true }]
        });
        let prompt = anthropic_prompt(&body, 1 << 20).unwrap();
        assert_eq!(prompt["system"], "be brief\n\nbe kind");
        assert_eq!(prompt["messages"][0]["content"], "hi");
        assert_eq!(
            prompt["messages"][1]["content"],
            json!([{ "type": "text", "text": "hello" }])
        );
        assert_eq!(
            prompt["messages"][2]["content"][0],
            json!({ "type": "document", "omitted": true })
        );
        assert_eq!(prompt["tools"][0]["name"], "lookup");
        assert!(prompt.get("temperature").is_none());
        assert!(prompt.get("model").is_none());
        assert!(prompt.get("thinking").is_none());
        let text = prompt.to_string();
        assert!(!text.contains("hidden reasoning") && !text.contains("opaque") && !text.contains("JVBERi0x"));
    }

    #[test]
    fn openai_prompt_keeps_messages_and_tools() {
        let request: OpenAiRequest = serde_json::from_value(json!({
            "model": "gpt-4o",
            "messages": [
                { "role": "system", "content": "be brief" },
                { "role": "user", "content": [
                    { "type": "text", "text": "hi" },
                    { "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,/9j/4AAQ" } }
                ] }
            ]
        }))
        .unwrap();
        let prompt = openai_prompt(&request, 1 << 20).unwrap();
        assert_eq!(prompt["messages"][0]["content"], "be brief");
        assert_eq!(
            prompt["messages"][1]["content"][1],
            json!({ "type": "image", "omitted": true })
        );
        assert!(prompt.get("tools").is_none());
    }

    #[tokio::test]
    async fn a_completed_stream_is_offered_with_its_reconstructed_output() {
        let sink = Arc::new(RecordingSink::default());
        let events: Vec<Result<StreamEvent, LlmError>> = vec![
            Ok(text("Hel")),
            Ok(text("lo")),
            Ok(StreamEvent::Delta(StreamDelta {
                index: 0,
                content: None,
                tool_call: Some(StreamToolCall {
                    index: 0,
                    id: Some("call_1".to_owned()),
                    function: Some(StreamFunctionCall {
                        name: Some("lookup".to_owned()),
                        arguments: Some("{\"q\":".to_owned()),
                    }),
                }),
                finish_reason: None,
            })),
            Ok(StreamEvent::Delta(StreamDelta {
                index: 0,
                content: None,
                tool_call: Some(StreamToolCall {
                    index: 0,
                    id: None,
                    function: Some(StreamFunctionCall {
                        name: None,
                        arguments: Some("\"x\"}".to_owned()),
                    }),
                }),
                finish_reason: Some(FinishReason::ToolCalls),
            })),
            Ok(StreamEvent::Done),
        ];
        let stream = CapturingStream::new(
            futures_util::stream::iter(events),
            "claude-sonnet-5-5".to_owned(),
            pending(&sink, CaptureEndpoint::Messages),
        );
        let forwarded: Vec<_> = stream.collect().await;
        assert_eq!(forwarded.len(), 5);

        let mut offered = std::mem::take(&mut *sink.offered.lock().unwrap());
        assert_eq!(offered.len(), 1);
        let exchange = offered.remove(0);
        assert_eq!(exchange.model, "claude-sonnet-5-5");
        assert_eq!(exchange.product, "facet");
        assert_eq!(exchange.output["stopReason"], "tool_use");
        assert_eq!(
            exchange.output["content"][0],
            json!({ "type": "text", "text": "Hello" })
        );
        assert_eq!(exchange.output["content"][1]["type"], "tool_use");
        assert_eq!(exchange.output["content"][1]["input"], json!({ "q": "x" }));
    }

    #[tokio::test]
    async fn a_stream_that_fails_partway_is_not_offered() {
        let sink = Arc::new(RecordingSink::default());
        let events: Vec<Result<StreamEvent, LlmError>> = vec![
            Ok(text("partial")),
            Err(LlmError::InvalidRequest("upstream failed".to_owned())),
            Ok(StreamEvent::Done),
        ];
        let stream = CapturingStream::new(
            futures_util::stream::iter(events),
            "m".to_owned(),
            pending(&sink, CaptureEndpoint::ChatCompletions),
        );
        let _: Vec<_> = stream.collect().await;
        assert!(sink.offered.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_stream_dropped_early_is_not_offered() {
        let sink = Arc::new(RecordingSink::default());
        let events: Vec<Result<StreamEvent, LlmError>> = vec![Ok(text("a")), Ok(text("b")), Ok(StreamEvent::Done)];
        let mut stream = CapturingStream::new(
            futures_util::stream::iter(events),
            "m".to_owned(),
            pending(&sink, CaptureEndpoint::ChatCompletions),
        );
        let _ = stream.next().await;
        drop(stream);
        assert!(sink.offered.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn an_oversized_stream_is_not_offered() {
        let sink = Arc::new(RecordingSink::default());
        let big = "x".repeat(MAX_CAPTURED_OUTPUT_BYTES + 1);
        let events: Vec<Result<StreamEvent, LlmError>> = vec![Ok(text(&big)), Ok(StreamEvent::Done)];
        let stream = CapturingStream::new(
            futures_util::stream::iter(events),
            "m".to_owned(),
            pending(&sink, CaptureEndpoint::ChatCompletions),
        );
        let _: Vec<_> = stream.collect().await;
        assert!(sink.offered.lock().unwrap().is_empty());
    }

    #[test]
    fn chat_output_carries_the_message_and_finish_reason() {
        let response = CompletionResponse {
            id: "r".to_owned(),
            object: "chat.completion".to_owned(),
            created: 0,
            model: "gpt-4o".to_owned(),
            choices: vec![Choice {
                index: 0,
                message: ChoiceMessage::text("hi there".to_owned()),
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: None,
        };
        let output = output_for(CaptureEndpoint::ChatCompletions, response);
        assert_eq!(output["message"]["content"], "hi there");
        assert_eq!(output["message"]["role"], "assistant");
        assert_eq!(output["finishReason"], "stop");
    }

    #[test]
    fn user_token_debug_is_redacted() {
        let token = UserToken::new(SecretString::from("eyJsecret".to_owned()));
        assert!(!format!("{token:?}").contains("eyJsecret"));
    }

    // -- Anthropic passthrough --

    /// An Anthropic stream with thinking, text with a citation, and a tool
    /// call whose input arrives in pieces
    const STREAM: &str = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-test-20261201\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"secret plan\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: ping\n",
        "data: {\"type\":\"ping\"}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"citations_delta\",\"citation\":{\"type\":\"char_location\",\"cited_text\":\"x\"}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"lookup\",\"input\":{}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"x\\\"}\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":20}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );

    fn expected_stream_output() -> Value {
        json!({
            "content": [
                { "type": "text", "text": "Hello", "citations": [{ "type": "char_location", "cited_text": "x" }] },
                { "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": { "q": "x" } }
            ],
            "stopReason": "tool_use"
        })
    }

    /// The bytes of `body` in chunks of `size`, cutting lines and events
    fn chunks(body: &str, size: usize) -> Vec<Result<Bytes, LlmError>> {
        body.as_bytes()
            .chunks(size)
            .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
            .collect()
    }

    fn capturing(sink: &Arc<RecordingSink>, items: Vec<Result<Bytes, LlmError>>) -> CapturingPassthrough {
        CapturingPassthrough::new(
            Box::pin(futures_util::stream::iter(items)),
            "anthropic/claude-test".to_owned(),
            pending(sink, CaptureEndpoint::Messages),
        )
    }

    async fn relayed(stream: CapturingPassthrough) -> Vec<u8> {
        let chunks: Vec<_> = stream.collect().await;
        chunks.into_iter().flat_map(|chunk| chunk.unwrap().to_vec()).collect()
    }

    #[tokio::test]
    async fn a_passthrough_stream_is_relayed_unchanged_and_its_message_rebuilt() {
        for size in [1, 7, 64, STREAM.len()] {
            let sink = Arc::new(RecordingSink::default());
            let body = relayed(capturing(&sink, chunks(STREAM, size))).await;
            assert_eq!(body, STREAM.as_bytes(), "chunks of {size}");

            let offered = std::mem::take(&mut *sink.offered.lock().unwrap());
            assert_eq!(offered.len(), 1, "chunks of {size}");
            assert_eq!(offered[0].model, "claude-test-20261201");
            assert_eq!(offered[0].endpoint, CaptureEndpoint::Messages);
            assert_eq!(offered[0].output, expected_stream_output());
            assert!(!offered[0].output.to_string().contains("secret plan"));
        }
    }

    #[tokio::test]
    async fn a_passthrough_stream_cut_short_or_failed_is_not_offered() {
        let truncated = &STREAM[..STREAM.find("event: message_delta").unwrap()];
        let interrupted = format!(
            "{truncated}event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"interrupted\"}}}}\n\n"
        );
        for body in [truncated.to_owned(), interrupted] {
            let sink = Arc::new(RecordingSink::default());
            let relayed_body = relayed(capturing(&sink, chunks(&body, 16))).await;
            assert_eq!(relayed_body, body.as_bytes());
            assert!(sink.offered.lock().unwrap().is_empty());
        }

        let sink = Arc::new(RecordingSink::default());
        let mut items = chunks(STREAM, 32);
        items.insert(3, Err(LlmError::Streaming("reset".to_owned())));
        let _: Vec<_> = capturing(&sink, items).collect().await;
        assert!(sink.offered.lock().unwrap().is_empty());

        let sink = Arc::new(RecordingSink::default());
        let mut stream = capturing(&sink, chunks(STREAM, 32));
        let _ = stream.next().await;
        drop(stream);
        assert!(sink.offered.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn an_oversized_passthrough_stream_is_not_offered() {
        let big = "x".repeat(MAX_CAPTURED_OUTPUT_BYTES / 2);
        let delta = format!(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{big}\"}}}}\n\n"
        );
        let split = STREAM
            .find("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}")
            .unwrap();
        let body = format!("{}{delta}{delta}{delta}{}", &STREAM[..split], &STREAM[split..]);
        let sink = Arc::new(RecordingSink::default());
        let relayed_body = relayed(capturing(&sink, chunks(&body, 4096))).await;
        assert_eq!(relayed_body.len(), body.len());
        assert!(sink.offered.lock().unwrap().is_empty());
    }

    #[test]
    fn a_passthrough_json_response_keeps_its_content_without_thinking() {
        let body = br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-test-20261201","content":[{"type":"thinking","thinking":"secret plan","signature":"sig"},{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}"#;
        let (model, output) = anthropic_output(body).unwrap();
        assert_eq!(model.as_deref(), Some("claude-test-20261201"));
        assert_eq!(
            output,
            json!({ "content": [{ "type": "text", "text": "ok" }], "stopReason": "end_turn" })
        );
        assert!(anthropic_output(b"not json").is_none());
    }

    #[tokio::test]
    async fn a_whole_passthrough_body_is_offered_off_the_request_path_and_relayed_unchanged() {
        let json_body = Bytes::from_static(
            br#"{"type":"message","model":"claude-test-20261201","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
        );
        for (content_type, body, output) in [
            (
                "application/json",
                json_body.clone(),
                json!({ "content": [{ "type": "text", "text": "ok" }], "stopReason": "end_turn" }),
            ),
            (
                "text/event-stream",
                Bytes::from_static(STREAM.as_bytes()),
                expected_stream_output(),
            ),
        ] {
            let sink = Arc::new(RecordingSink::default());
            let mut headers = http::HeaderMap::new();
            headers.insert(http::header::CONTENT_TYPE, http::HeaderValue::from_static(content_type));
            let response = pending(&sink, CaptureEndpoint::Messages).watch_passthrough(
                PassthroughResponse {
                    status: http::StatusCode::OK,
                    headers,
                    body: PassthroughBody::Bytes(body.clone()),
                    cost: None,
                },
                "anthropic/claude-test",
            );
            let PassthroughBody::Bytes(relayed_body) = response.body else {
                panic!("a whole body stays whole");
            };
            assert_eq!(relayed_body, body);

            for _ in 0..100 {
                if !sink.offered.lock().unwrap().is_empty() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            let offered = std::mem::take(&mut *sink.offered.lock().unwrap());
            assert_eq!(offered.len(), 1, "{content_type}");
            assert_eq!(offered[0].model, "claude-test-20261201");
            assert_eq!(offered[0].output, output);
        }
    }

    #[tokio::test]
    async fn an_upstream_error_is_not_offered() {
        let sink = Arc::new(RecordingSink::default());
        let body = Bytes::from_static(br#"{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}"#);
        let response = pending(&sink, CaptureEndpoint::Messages).watch_passthrough(
            PassthroughResponse {
                status: http::StatusCode::BAD_REQUEST,
                headers: http::HeaderMap::new(),
                body: PassthroughBody::Bytes(body.clone()),
                cost: None,
            },
            "m",
        );
        assert_eq!(response.status, http::StatusCode::BAD_REQUEST);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert!(sink.offered.lock().unwrap().is_empty());
    }
}
