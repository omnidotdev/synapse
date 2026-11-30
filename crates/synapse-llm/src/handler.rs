//! Axum route handlers for OpenAI-compatible and Anthropic-compatible endpoints

use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, routing};
use futures_util::{Stream, StreamExt};
use synapse_core::RequestContext;

use crate::charge::{CHARGE_ID_HEADER, ChargeLedger};
use crate::convert;
use crate::error::LlmError;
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
async fn anthropic_messages(
    State(state): State<LlmState>,
    axum::Extension(context): axum::Extension<RequestContext>,
    Json(wire_request): Json<AnthropicRequest>,
) -> Response {
    let is_stream = wire_request.stream.unwrap_or(false);

    if wire_request.messages.is_empty() {
        return error_to_anthropic_response(LlmError::InvalidRequest("messages array cannot be empty".to_owned()));
    }

    let internal_request: CompletionRequest = wire_request.into();
    let (context, charges) = with_charge_ledger(context);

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

/// Retail amount charged for the request in US dollars
pub const COST_USD_HEADER: &str = "x-synapse-cost-usd";
/// The retail amount in display credits ($0.01 each)
pub const CREDITS_HEADER: &str = "x-synapse-credits";
/// Upstream provider cost in US dollars, before the margin
pub const PROVIDER_COST_USD_HEADER: &str = "x-synapse-provider-cost-usd";

/// Report a non-streamed request's cost in response headers
///
/// A streamed request carries the same figures as `synapse_cost` on its final
/// usage. Nothing is added for a request that is not billed
fn with_cost_headers(mut response: Response, cost: Option<RequestCost>) -> Response {
    let Some(cost) = cost else {
        return response;
    };
    let headers = response.headers_mut();
    for (name, value) in [
        (COST_USD_HEADER, decimal(cost.cost_usd, 4)),
        (CREDITS_HEADER, decimal(cost.credits, 2)),
        (PROVIDER_COST_USD_HEADER, decimal(cost.provider_cost_usd, 10)),
    ] {
        if let Ok(value) = http::HeaderValue::from_str(&value) {
            headers.insert(name, value);
        }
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

/// A non-negative amount as a plain decimal with at most `places` decimal
/// places and no trailing zeros
fn decimal(amount: f64, places: usize) -> String {
    let amount = if amount.is_finite() && amount > 0.0 {
        amount
    } else {
        0.0
    };
    let formatted = format!("{amount:.places$}");
    if formatted.contains('.') {
        formatted.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        formatted
    }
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
