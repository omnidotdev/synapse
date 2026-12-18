//! Axum route handlers for OpenAI-compatible and Anthropic-compatible endpoints

use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, routing};
use futures_util::{Stream, StreamExt};
use synapse_core::RequestContext;

use crate::charge::{CHARGE_ID_HEADER, ChargeLedger};
use crate::convert;
use crate::error::LlmError;
use crate::passthrough::{PassthroughBody, PassthroughResponse};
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
    Json(wire_request): Json<OpenAiRequest>,
) -> Response {
    let is_stream = wire_request.stream.unwrap_or(false);

    if wire_request.messages.is_empty() {
        return error_to_openai_response(LlmError::InvalidRequest("messages array cannot be empty".to_owned()));
    }

    let internal_request: CompletionRequest = wire_request.into();
    let (context, charges) = with_charge_ledger(context);

    let response = if is_stream {
        match state.complete_stream(internal_request, context).await {
            Ok((actual_model, stream)) => openai_stream_response(stream, actual_model, &charges.ids()).into_response(),
            Err(e) => error_to_openai_response(e),
        }
    } else {
        match state.complete(internal_request, context).await {
            Ok(response) => {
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
    let mut value: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => {
            return error_to_anthropic_response(LlmError::InvalidRequest("request body is not valid JSON".to_owned()));
        }
    };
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

    // The typed request is the gateway's reading of the body, for routing,
    // the spend estimate, and translation. `system` may be an array of
    // blocks: it is read as its text here, while the forwarded body keeps it
    flatten_system(&mut value);
    let (internal_request, unreadable) = match serde_json::from_value::<AnthropicRequest>(value) {
        Ok(wire_request) => {
            if wire_request.messages.is_empty() {
                return error_to_anthropic_response(LlmError::InvalidRequest(
                    "messages array cannot be empty".to_owned(),
                ));
            }
            (CompletionRequest::from(wire_request), None)
        }
        // A body only a native Anthropic upstream understands is still
        // forwarded; its size stands in for its content in the spend estimate
        Err(e) => (
            opaque_request(&model, is_stream, max_tokens, &body),
            Some(e.to_string()),
        ),
    };

    let (context, charges) = with_charge_ledger(context);

    match state.anthropic_passthrough(&body, &internal_request, &context).await {
        Ok(Some(passthrough)) => {
            return with_charge_header(passthrough_response(passthrough), &charges);
        }
        Ok(None) => {}
        Err(e) => return with_charge_header(error_to_anthropic_response(e), &charges),
    }

    if let Some(reason) = unreadable {
        return error_to_anthropic_response(LlmError::InvalidRequest(format!("invalid request body: {reason}")));
    }

    let response = if is_stream {
        match state.complete_stream(internal_request, context).await {
            Ok((actual_model, stream)) => {
                anthropic_stream_response(stream, actual_model, &charges.ids()).into_response()
            }
            Err(e) => error_to_anthropic_response(e),
        }
    } else {
        match state.complete(internal_request, context).await {
            Ok(response) => {
                let cost = response.usage.as_ref().and_then(|usage| usage.cost);
                let wire_response: AnthropicResponse = response.into();
                with_cost_headers(json_with_charges(wire_response, &charges), cost)
            }
            Err(e) => error_to_anthropic_response(e),
        }
    };
    with_charge_header(response, &charges)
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
/// stream flag, output limit, and text as one message
fn opaque_request(model: &str, stream: bool, max_tokens: Option<u32>, body: &Bytes) -> CompletionRequest {
    CompletionRequest {
        model: model.to_owned(),
        messages: vec![crate::types::Message {
            role: crate::types::Role::User,
            content: crate::types::Content::Text(String::from_utf8_lossy(body).into_owned()),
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
