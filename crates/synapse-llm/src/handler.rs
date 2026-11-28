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

    if is_stream {
        match state.complete_stream(internal_request, context).await {
            Ok((actual_model, stream)) => openai_stream_response(stream, actual_model).into_response(),
            Err(e) => error_to_openai_response(e),
        }
    } else {
        let (context, charges) = with_charge_ledger(context);
        match state.complete(internal_request, context).await {
            Ok(response) => {
                let cost = response.usage.as_ref().and_then(|usage| usage.cost);
                let wire_response: OpenAiResponse = response.into();
                with_charge_header(with_cost_headers(Json(wire_response).into_response(), cost), &charges)
            }
            Err(e) => error_to_openai_response(e),
        }
    }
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
fn openai_stream_response(
    stream: std::pin::Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>,
    model: String,
) -> Sse<impl Stream<Item = Result<Event, axum::Error>>> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let response_id = format!("chatcmpl-{now}");

    let event_stream = stream.map(move |result| match result {
        Ok(StreamEvent::Delta(delta)) => {
            let chunk = convert::openai::delta_to_openai_chunk(&delta, &response_id, &model, now);
            let data = serde_json::to_string(&chunk).unwrap_or_default();
            Ok(Event::default().data(data))
        }
        Ok(StreamEvent::Usage(usage)) => {
            let chunk = convert::openai::usage_to_openai_chunk(&usage, &response_id, &model, now);
            let data = serde_json::to_string(&chunk).unwrap_or_default();
            Ok(Event::default().data(data))
        }
        Ok(StreamEvent::Done) => Ok(Event::default().data("[DONE]")),
        // Billing-only, consumed before the stream reaches a handler
        Ok(StreamEvent::PromptTokens(_)) => Ok(Event::default().comment("")),
        Err(e) => {
            use synapse_core::HttpError;

            let error_data = serde_json::json!({
                "error": {
                    "message": e.client_message(),
                    "type": "streaming_error"
                }
            });
            Ok(Event::default().data(error_data.to_string()))
        }
    });

    Sse::new(event_stream).keep_alive(KeepAlive::default())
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

    if is_stream {
        match state.complete_stream(internal_request, context).await {
            Ok((actual_model, stream)) => anthropic_stream_response(stream, actual_model).into_response(),
            Err(e) => error_to_anthropic_response(e),
        }
    } else {
        let (context, charges) = with_charge_ledger(context);
        match state.complete(internal_request, context).await {
            Ok(response) => {
                let cost = response.usage.as_ref().and_then(|usage| usage.cost);
                let wire_response: AnthropicResponse = response.into();
                with_charge_header(with_cost_headers(Json(wire_response).into_response(), cost), &charges)
            }
            Err(e) => error_to_anthropic_response(e),
        }
    }
}

/// Build a streaming SSE response in Anthropic format
fn anthropic_stream_response(
    stream: std::pin::Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>,
    model: String,
) -> Sse<impl Stream<Item = Result<Event, axum::Error>>> {
    let response_id = format!("msg_{}", uuid_simple());

    let event_stream = stream.flat_map(move |result| match result {
        Ok(event) => {
            let anthropic_events =
                convert::anthropic::internal_to_anthropic_stream_events(&event, &model, &response_id);

            let sse_events: Vec<Result<Event, axum::Error>> = if anthropic_events.is_empty() {
                vec![Ok(Event::default().comment(""))]
            } else {
                anthropic_events
                    .into_iter()
                    .map(|anthropic_event| {
                        let event_type = anthropic_event_type(&anthropic_event);
                        let data = serde_json::to_string(&anthropic_event).unwrap_or_default();
                        Ok(Event::default().event(event_type).data(data))
                    })
                    .collect()
            };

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
    });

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

/// Install a fresh charge ledger on a non-streamed request, so the wallet
/// debits its settlement makes can be reported back on the response
fn with_charge_ledger(mut context: RequestContext) -> (RequestContext, ChargeLedger) {
    let ledger = ChargeLedger::default();
    context.parts.extensions.insert(ledger.clone());
    (context, ledger)
}

/// Report a non-streamed request's wallet debits ([`CHARGE_ID_HEADER`]), so
/// the caller can reverse the charge of a call it could not use. Nothing is
/// added when nothing was debited
fn with_charge_header(mut response: Response, charges: &ChargeLedger) -> Response {
    let ids = charges.ids();
    if ids.is_empty() {
        return response;
    }
    if let Ok(value) = http::HeaderValue::from_str(&ids.join(", ")) {
        response.headers_mut().insert(CHARGE_ID_HEADER, value);
    }
    response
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
