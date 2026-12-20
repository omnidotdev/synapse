//! Axum route handlers for OpenAI-compatible and Anthropic-compatible endpoints

use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, FromRequest, Request, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, routing};
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use synapse_core::RequestContext;

use crate::capture::{self, CaptureEndpoint, CapturingStream, PendingCapture};
use crate::charge::{CHARGE_ID_HEADER, ChargeLedger};
use crate::convert;
use crate::error::LlmError;
use crate::passthrough::{PassthroughBody, PassthroughOutcome, PassthroughResponse, RequestFeatures};
use crate::protocol::anthropic::{AnthropicRequest, AnthropicResponse};
use crate::protocol::openai::{
    OpenAiModel, OpenAiModelList, OpenAiRequest, OpenAiResponse, SynapseCreditsPerMtok, SynapseModelInfo,
};
use crate::state::LlmState;
use crate::types::{CompletionRequest, RequestCost, StreamEvent};

/// Body limit for completion requests (32 MiB)
///
/// Requests carry inline base64 images and documents, so axum's 2 MiB default
/// refused ordinary multimodal requests. This matches the upstream providers'
/// own request size limits
pub const REQUEST_BODY_LIMIT_BYTES: usize = 32 << 20;

/// A JSON body, read exactly as [`Json`] reads it (same content type check,
/// limits, and rejections), along with its size in bytes as received,
/// whether it came with a `Content-Length` or chunked
struct SizedJson<T>(T, usize);

impl<S, T> FromRequest<S> for SizedJson<T>
where
    S: Send + Sync,
    T: serde::de::DeserializeOwned,
{
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        let (parts, body) = request.into_parts();
        let bytes = Bytes::from_request(Request::from_parts(parts.clone(), body), state)
            .await
            .map_err(IntoResponse::into_response)?;
        let len = bytes.len();
        let Json(value) = Json::<T>::from_request(Request::from_parts(parts, Body::from(bytes)), state)
            .await
            .map_err(IntoResponse::into_response)?;
        Ok(Self(value, len))
    }
}

/// Build the LLM router with all endpoints
pub fn llm_router(state: LlmState) -> Router {
    Router::new()
        // OpenAI-compatible endpoints
        .route(
            "/v1/chat/completions",
            routing::post(openai_chat_completions).layer(DefaultBodyLimit::max(REQUEST_BODY_LIMIT_BYTES)),
        )
        .route("/v1/models", routing::get(openai_list_models))
        // Anthropic-compatible endpoint
        .route(
            "/v1/messages",
            routing::post(anthropic_messages).layer(DefaultBodyLimit::max(REQUEST_BODY_LIMIT_BYTES)),
        )
        .with_state(state)
}

// -- OpenAI-compatible handlers --

/// Handle `POST /v1/chat/completions`
async fn openai_chat_completions(
    State(state): State<LlmState>,
    axum::Extension(context): axum::Extension<RequestContext>,
    SizedJson(wire_request, body_len): SizedJson<OpenAiRequest>,
) -> Response {
    let is_stream = wire_request.stream.unwrap_or(false);

    if wire_request.messages.is_empty() {
        return error_to_openai_response(LlmError::InvalidRequest("messages array cannot be empty".to_owned()));
    }

    let capture = PendingCapture::begin(
        state.sample_sink(),
        &context,
        CaptureEndpoint::ChatCompletions,
        body_len,
        |max_bytes| capture::openai_prompt(&wire_request, max_bytes),
    );
    let internal_request: CompletionRequest = wire_request.into();
    let (context, charges) = with_charge_ledger(context);

    let response = if is_stream {
        match state.complete_stream(internal_request, context).await {
            Ok((actual_model, stream)) => {
                let stream = with_capture(stream, &actual_model, capture);
                openai_stream_response(stream, actual_model, &charges.ids()).into_response()
            }
            Err(e) => error_to_openai_response(e),
        }
    } else {
        match state.complete(internal_request, context).await {
            Ok(response) => {
                if let Some(capture) = capture {
                    capture.finish(response.model.clone(), response.clone());
                }
                let cost = response.usage.as_ref().and_then(|usage| usage.cost);
                let wire_response: OpenAiResponse = response.into();
                with_cost_headers(json_with_charges(wire_response, &charges), cost)
            }
            Err(e) => error_to_openai_response(e),
        }
    };
    with_charge_header(response, &charges)
}

/// Handle `GET /v1/models`
///
/// Lists the models the calling key may use: a product-scoped key sees its
/// product's models with the default flagged, any other key every model the
/// gateway serves. Each entry carries Synapse's display name and the caller's
/// retail price, so model pickers never hardcode them
async fn openai_list_models(
    State(state): State<LlmState>,
    context: Option<axum::Extension<RequestContext>>,
) -> Response {
    let context = context.map(|axum::Extension(context)| context);
    let models = state.models_for(context.as_ref()).await;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let data: Vec<OpenAiModel> = models
        .into_iter()
        .map(|listed| OpenAiModel {
            id: listed.id,
            object: "model".to_owned(),
            created: now,
            owned_by: "synapse".to_owned(),
            synapse: Some(SynapseModelInfo {
                display_name: listed.display_name,
                default: listed.default,
                context_window: listed.context_window,
                credits_per_mtok: listed.credits_per_mtok.map(|price| SynapseCreditsPerMtok {
                    input: price.input,
                    output: price.output,
                }),
            }),
        })
        .collect();

    let response = OpenAiModelList {
        object: "list".to_owned(),
        data,
    };

    Json(response).into_response()
}

/// A completion stream, wrapped to offer its exchange for capture once it
/// completes when the request is being captured
fn with_capture(stream: EventStream, model: &str, capture: Option<PendingCapture>) -> EventStream {
    match capture {
        Some(pending) => Box::pin(CapturingStream::new(stream, model.to_owned(), pending)),
        None => stream,
    }
}

/// A boxed completion event stream
type EventStream = std::pin::Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>;

/// Build a streaming SSE response in `OpenAI` format
///
/// The stream's charge ids are repeated at its end as an SSE comment line
/// (`: x-synapse-charge-id: <ids>`) just before `data: [DONE]`, which every
/// SSE client skips
fn openai_stream_response(
    stream: std::pin::Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>,
    model: String,
    charge_ids: &[String],
) -> Sse<impl Stream<Item = Result<Event, axum::Error>> + use<>> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let response_id = format!("chatcmpl-{now}");

    let marker = ChargeMarker::new(
        (!charge_ids.is_empty())
            .then(|| Event::default().comment(format!("{CHARGE_ID_HEADER}: {}", charge_ids.join(", ")))),
    );
    let end_marker = marker.clone();

    let event_stream = stream
        .flat_map(move |result| {
            let events = match result {
                Ok(StreamEvent::Delta(delta)) => {
                    let chunk = convert::openai::delta_to_openai_chunk(&delta, &response_id, &model, now);
                    let data = serde_json::to_string(&chunk).unwrap_or_default();
                    vec![Event::default().data(data)]
                }
                Ok(StreamEvent::Usage(usage)) => {
                    let chunk = convert::openai::usage_to_openai_chunk(&usage, &response_id, &model, now);
                    let data = serde_json::to_string(&chunk).unwrap_or_default();
                    vec![Event::default().data(data)]
                }
                Ok(StreamEvent::Done) => marker
                    .take()
                    .into_iter()
                    .chain(std::iter::once(Event::default().data("[DONE]")))
                    .collect(),
                // Billing-only, consumed before the stream reaches a handler
                Ok(StreamEvent::PromptTokens(_)) => vec![Event::default().comment("")],
                Err(e) => {
                    use synapse_core::HttpError;

                    let error_data = serde_json::json!({
                        "error": {
                            "message": e.client_message(),
                            "type": "streaming_error"
                        }
                    });
                    vec![Event::default().data(error_data.to_string())]
                }
            };
            futures_util::stream::iter(events.into_iter().map(Ok))
        })
        .chain(end_marker.at_end());

    Sse::new(event_stream).keep_alive(KeepAlive::default())
}

/// The end-of-stream charge marker, emitted once: before the stream's
/// terminal event, or at its end when it has none
#[derive(Clone)]
struct ChargeMarker(std::sync::Arc<std::sync::Mutex<Option<Event>>>);

impl ChargeMarker {
    fn new(event: Option<Event>) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(event)))
    }

    /// The marker, unless it was already emitted
    fn take(&self) -> Option<Event> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }

    /// The marker at the end of a stream that never emitted it
    fn at_end(self) -> impl Stream<Item = Result<Event, axum::Error>> {
        futures_util::stream::iter(std::iter::once(())).filter_map(move |()| {
            let event = self.take().map(Ok);
            std::future::ready(event)
        })
    }
}

/// Convert an LLM error to an `OpenAI`-style JSON error response
#[allow(clippy::needless_pass_by_value)]
fn error_to_openai_response(error: LlmError) -> Response {
    use synapse_core::HttpError;

    let status = error.status_code();
    let body = serde_json::json!({
        "error": {
            "message": error.client_message(),
            "type": error.error_type(),
            "code": serde_json::Value::Null,
        }
    });

    (status, Json(body)).into_response()
}

// -- Anthropic-compatible handler --

/// Handle `POST /v1/messages`
///
/// A request that resolves to an Anthropic upstream is forwarded verbatim and
/// its response relayed unchanged (see [`crate::passthrough`]); any other
/// upstream is served through the internal request type
async fn anthropic_messages(
    State(state): State<LlmState>,
    axum::Extension(context): axum::Extension<RequestContext>,
    body: Bytes,
) -> Response {
    // A body that repeats a field (at any depth) is read differently by
    // parsers that keep the first value and parsers that keep the last, so the
    // gateway's reading (guardrails, limits, billing) could differ from the
    // upstream's
    let value = match parse_strict(&body) {
        Ok(value) => value,
        Err(reason) => return error_to_anthropic_response(LlmError::InvalidRequest(reason)),
    };
    // A limit that is not a whole number is not one the gateway can clamp
    if value
        .get("max_tokens")
        .is_some_and(|tokens| !tokens.is_null() && !tokens.is_u64())
    {
        return error_to_anthropic_response(LlmError::InvalidRequest(
            "max_tokens must be a positive whole number".to_owned(),
        ));
    }
    let is_stream = value
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let max_tokens = value
        .get("max_tokens")
        .and_then(serde_json::Value::as_u64)
        .and_then(|tokens| u32::try_from(tokens).ok());
    let Some(model) = value
        .get("model")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
    else {
        return error_to_anthropic_response(LlmError::InvalidRequest("model is required".to_owned()));
    };
    let features = RequestFeatures::of(&value);

    // The typed request is the gateway's reading of the body, for routing,
    // the spend estimate, and translation. `system` may be an array of
    // blocks: it is read as its text here, while the forwarded body keeps it
    let mut value = value;
    flatten_system(&mut value);
    // Read from the body as the gateway parsed it, which is what a
    // passthrough forwards
    let capture = PendingCapture::begin(
        state.sample_sink(),
        &context,
        CaptureEndpoint::Messages,
        body.len(),
        |max_bytes| capture::anthropic_prompt(&value, max_bytes),
    );
    let (mut internal_request, unreadable) = match AnthropicRequest::deserialize(&value) {
        Ok(wire_request) => {
            if wire_request.messages.is_empty() {
                return error_to_anthropic_response(LlmError::InvalidRequest(
                    "messages array cannot be empty".to_owned(),
                ));
            }
            (CompletionRequest::from(wire_request), None)
        }
        // A body only a native Anthropic upstream understands is still
        // forwarded; its text (inline file data left out) stands in for its
        // content in the spend estimate
        Err(e) => (
            opaque_request(&model, is_stream, max_tokens, value),
            Some(e.to_string()),
        ),
    };

    let (mut context, charges) = with_charge_ledger(context);

    match state
        .anthropic_passthrough(&body, &internal_request, &features, &context)
        .await
    {
        Ok(PassthroughOutcome::Served(passthrough)) => {
            let passthrough = match capture {
                Some(capture) => capture.watch_passthrough(passthrough, &model),
                None => passthrough,
            };
            return with_charge_header(passthrough_response(passthrough), &charges);
        }
        Ok(PassthroughOutcome::Translate(resolved)) => resolved.apply(&mut internal_request, &mut context),
        Err(e) => return with_charge_header(error_to_anthropic_response(e), &charges),
    }

    if let Some(reason) = unreadable {
        return error_to_anthropic_response(LlmError::InvalidRequest(format!("invalid request body: {reason}")));
    }

    let response = if is_stream {
        match state.complete_stream(internal_request, context).await {
            Ok((actual_model, stream)) => {
                let stream = with_capture(stream, &actual_model, capture);
                anthropic_stream_response(stream, actual_model, &charges.ids()).into_response()
            }
            Err(e) => error_to_anthropic_response(e),
        }
    } else {
        match state.complete(internal_request, context).await {
            Ok(response) => {
                if let Some(capture) = capture {
                    capture.finish(response.model.clone(), response.clone());
                }
                let cost = response.usage.as_ref().and_then(|usage| usage.cost);
                let wire_response: AnthropicResponse = response.into();
                with_cost_headers(json_with_charges(wire_response, &charges), cost)
            }
            Err(e) => error_to_anthropic_response(e),
        }
    };
    with_charge_header(response, &charges)
}

/// Deepest JSON nesting accepted in a request body
const MAX_BODY_DEPTH: usize = 100;

/// Parse a JSON body, refusing one that repeats an object field at any depth
fn parse_strict(body: &[u8]) -> Result<serde_json::Value, String> {
    use serde::de::DeserializeSeed;

    let repeated = std::cell::RefCell::new(None);
    let mut deserializer = serde_json::Deserializer::from_slice(body);
    let seed = StrictValue {
        depth: 0,
        repeated: &repeated,
    };
    let value = seed
        .deserialize(&mut deserializer)
        .and_then(|value| deserializer.end().map(|()| value))
        .map_err(|_| "request body is not valid JSON".to_owned())?;
    repeated.into_inner().map_or(Ok(value), |field| {
        Err(format!("request body repeats the `{field}` field"))
    })
}

/// Builds a JSON value, noting the first object field it sees repeated
struct StrictValue<'a> {
    depth: usize,
    repeated: &'a std::cell::RefCell<Option<String>>,
}

impl<'de> serde::de::DeserializeSeed<'de> for StrictValue<'_> {
    type Value = serde_json::Value;

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> serde::de::Visitor<'de> for StrictValue<'_> {
    type Value = serde_json::Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(value.into())
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
        Ok(value.into())
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
        Ok(value.into())
    }

    fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E> {
        Ok(serde_json::Number::from_f64(value).map_or(serde_json::Value::Null, serde_json::Value::Number))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
        Ok(value.into())
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
        Ok(value.into())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(serde_json::Value::Null)
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        if self.depth >= MAX_BODY_DEPTH {
            return Err(serde::de::Error::custom("nested too deeply"));
        }
        let mut items = Vec::new();
        while let Some(item) = seq.next_element_seed(StrictValue {
            depth: self.depth + 1,
            repeated: self.repeated,
        })? {
            items.push(item);
        }
        Ok(serde_json::Value::Array(items))
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        if self.depth >= MAX_BODY_DEPTH {
            return Err(serde::de::Error::custom("nested too deeply"));
        }
        let mut fields = serde_json::Map::new();
        while let Some(key) = access.next_key::<String>()? {
            let value = access.next_value_seed(StrictValue {
                depth: self.depth + 1,
                repeated: self.repeated,
            })?;
            if fields.contains_key(&key) {
                self.repeated.borrow_mut().get_or_insert(key);
            } else {
                fields.insert(key, value);
            }
        }
        Ok(serde_json::Value::Object(fields))
    }
}

/// Read an array `system` as its text blocks joined, the form the typed
/// request carries
fn flatten_system(value: &mut serde_json::Value) {
    let Some(system) = value.get_mut("system") else {
        return;
    };
    let Some(blocks) = system.as_array() else {
        return;
    };
    let text = blocks
        .iter()
        .filter_map(|block| block.get("text").and_then(serde_json::Value::as_str))
        .collect::<Vec<_>>()
        .join("\n\n");
    *system = serde_json::Value::String(text);
}

/// A request standing in for a body the typed request cannot read: its model,
/// stream flag, output limit, and text (inline base64 data left out, since it
/// is not text and would swamp the estimate) as one message
fn opaque_request(
    model: &str,
    stream: bool,
    max_tokens: Option<u32>,
    mut body: serde_json::Value,
) -> CompletionRequest {
    strip_inline_data(&mut body);
    CompletionRequest {
        model: model.to_owned(),
        messages: vec![crate::types::Message {
            role: crate::types::Role::User,
            content: crate::types::Content::Text(body.to_string()),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            is_error: false,
        }],
        params: crate::types::CompletionParams {
            max_tokens,
            ..crate::types::CompletionParams::default()
        },
        tools: None,
        tool_choice: None,
        stream,
    }
}

/// Empty the base64 `data` of every inline source (image, document)
fn strip_inline_data(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            if map.get("type").and_then(serde_json::Value::as_str) == Some("base64")
                && let Some(data) = map.get_mut("data")
            {
                *data = serde_json::Value::Null;
            }
            for child in map.values_mut() {
                strip_inline_data(child);
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(strip_inline_data),
        _ => {}
    }
}

/// Build the response for a relayed Anthropic response
fn passthrough_response(passthrough: PassthroughResponse) -> Response {
    let cost = passthrough.cost;
    let body = match passthrough.body {
        PassthroughBody::Bytes(bytes) => Body::from(bytes),
        PassthroughBody::Stream(stream) => Body::from_stream(stream),
    };
    let mut response = Response::new(body);
    *response.status_mut() = passthrough.status;
    *response.headers_mut() = passthrough.headers;
    with_cost_headers(response, cost)
}

/// Name of the SSE event carrying an Anthropic-format stream's charge ids
pub const CHARGE_EVENT: &str = "synapse_charge";

/// Build a streaming SSE response in Anthropic format
///
/// The stream's charge ids are repeated at its end as a named
/// `synapse_charge` event (`{"type":"synapse_charge","charge_ids":[...]}`)
/// just before `message_stop`. Anthropic-format clients skip event types
/// they do not know
fn anthropic_stream_response(
    stream: std::pin::Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>,
    model: String,
    charge_ids: &[String],
) -> Sse<impl Stream<Item = Result<Event, axum::Error>> + use<>> {
    let response_id = format!("msg_{}", uuid_simple());
    let marker = ChargeMarker::new((!charge_ids.is_empty()).then(|| {
        let data = serde_json::json!({ "type": CHARGE_EVENT, crate::charge::CHARGE_IDS_FIELD: charge_ids });
        Event::default().event(CHARGE_EVENT).data(data.to_string())
    }));
    let end_marker = marker.clone();

    let event_stream = stream
        .flat_map(move |result| match result {
            Ok(event) => {
                let anthropic_events =
                    convert::anthropic::internal_to_anthropic_stream_events(&event, &model, &response_id);

                let mut sse_events: Vec<Result<Event, axum::Error>> = Vec::new();
                if matches!(event, StreamEvent::Done) {
                    sse_events.extend(marker.take().map(Ok));
                }
                if anthropic_events.is_empty() {
                    sse_events.push(Ok(Event::default().comment("")));
                } else {
                    sse_events.extend(anthropic_events.into_iter().map(|anthropic_event| {
                        let event_type = anthropic_event_type(&anthropic_event);
                        let data = serde_json::to_string(&anthropic_event).unwrap_or_default();
                        Ok(Event::default().event(event_type).data(data))
                    }));
                }

                futures_util::stream::iter(sse_events)
            }
            Err(e) => {
                use synapse_core::HttpError;

                let error_data = serde_json::json!({
                    "type": "error",
                    "error": {
                        "type": "streaming_error",
                        "message": e.client_message()
                    }
                });
                futures_util::stream::iter(vec![Ok(Event::default().event("error").data(error_data.to_string()))])
            }
        })
        .chain(end_marker.at_end());

    Sse::new(event_stream).keep_alive(KeepAlive::default())
}

/// Convert an LLM error to an Anthropic-style JSON error response
#[allow(clippy::needless_pass_by_value)]
fn error_to_anthropic_response(error: LlmError) -> Response {
    use synapse_core::HttpError;

    let status = error.status_code();
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": error.error_type(),
            "message": error.client_message(),
        }
    });

    (status, Json(body)).into_response()
}

pub use synapse_core::{COST_USD_HEADER, CREDITS_HEADER, PROVIDER_COST_USD_HEADER};

/// Report a non-streamed request's cost in response headers
///
/// A streamed request carries the same figures as `synapse_cost` on its final
/// usage. Nothing is added for a request that is not billed
fn with_cost_headers(mut response: Response, cost: Option<RequestCost>) -> Response {
    if let Some(cost) = cost {
        synapse_core::write_cost_headers(response.headers_mut(), cost.cost_usd, cost.provider_cost_usd);
    }
    response
}

/// Install a fresh charge ledger on a request, so its wallet charges can be
/// reported back on the response
fn with_charge_ledger(mut context: RequestContext) -> (RequestContext, ChargeLedger) {
    let ledger = ChargeLedger::install(&mut context.parts.extensions);
    (context, ledger)
}

/// Report a request's wallet charges ([`CHARGE_ID_HEADER`]), so the caller
/// can reverse the charge of a call it could not use: a non-streamed
/// response's settled debits, a stream's hold (settled when it ends), or a
/// failed request's partly served attempt. Nothing is added when nothing was
/// charged
fn with_charge_header(mut response: Response, charges: &ChargeLedger) -> Response {
    charges.write_header(response.headers_mut());
    response
}

/// A non-streamed JSON response carrying its charge ids as a top-level
/// `charge_ids` array
fn json_with_charges<T: serde::Serialize>(body: T, charges: &ChargeLedger) -> Response {
    serde_json::to_value(&body).map_or_else(
        |_| Json(&body).into_response(),
        |mut value| {
            charges.write_field(&mut value);
            Json(value).into_response()
        },
    )
}

/// Get the SSE event type name for an Anthropic stream event
const fn anthropic_event_type(event: &crate::protocol::anthropic::AnthropicStreamEvent) -> &'static str {
    use crate::protocol::anthropic::AnthropicStreamEvent;

    match event {
        AnthropicStreamEvent::MessageStart { .. } => "message_start",
        AnthropicStreamEvent::ContentBlockStart { .. } => "content_block_start",
        AnthropicStreamEvent::ContentBlockDelta { .. } => "content_block_delta",
        AnthropicStreamEvent::ContentBlockStop { .. } => "content_block_stop",
        AnthropicStreamEvent::MessageDelta { .. } => "message_delta",
        AnthropicStreamEvent::MessageStop => "message_stop",
        // Unknown only exists for parsing upstream events and is never emitted;
        // if it were, clients ignore pings
        AnthropicStreamEvent::Ping | AnthropicStreamEvent::Unknown => "ping",
    }
}

/// Generate a simple unique ID
fn uuid_simple() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);

    format!("{now:x}{count:04x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_file_data_is_left_out_of_the_spend_estimate() {
        let image = "A".repeat(2 << 20);
        let body = serde_json::json!({
            "model": "m",
            "tools": [{ "type": "web_search_20250305", "name": "web_search" }],
            "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "what is this" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": image } }
            ] }]
        });
        let request = opaque_request("m", false, Some(10), body);
        let tokens = crate::estimate::estimated_input_tokens(&request.messages);
        assert!(tokens < 200, "{tokens}");
    }

    #[test]
    fn a_repeated_field_is_found_at_any_depth() {
        let repeated = |body: &str| parse_strict(body.as_bytes()).unwrap_err();
        assert_eq!(
            repeated(r#"{"a":1,"model":"x","a":{"b":1}}"#),
            "request body repeats the `a` field"
        );
        assert_eq!(
            repeated(r#"{"messages":[{"role":"user","cache_control":{"type":"a","type":"b"}}]}"#),
            "request body repeats the `type` field"
        );
        // The same name in different objects is not a repeat
        assert!(parse_strict(br#"{"a":{"a":1},"b":[{"b":2},{"b":3}]}"#).is_ok());
        assert_eq!(parse_strict(b"not json").unwrap_err(), "request body is not valid JSON");
        let deep = format!("{}1{}", "[".repeat(200), "]".repeat(200));
        assert!(parse_strict(deep.as_bytes()).is_err());
    }

    #[test]
    fn the_strict_parse_reads_the_same_value_as_serde_json() {
        let body = br#"{"n":5e4,"i":-3,"u":18446744073709551615,"s":"\u00e9","z":null,"b":true,"l":[1,{"k":[]}]}"#;
        let strict = parse_strict(body).unwrap();
        assert_eq!(strict, serde_json::from_slice::<serde_json::Value>(body).unwrap());
    }
}
