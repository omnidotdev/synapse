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
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::{FutureExt, Stream, StreamExt};
use serde::Deserialize;
use synapse_core::RequestContext;
use synapse_routing::RequestFeedback;

use crate::error::LlmError;
use crate::meter::{SETTLE_WAIT, Settle, Settling, spawn};
use crate::provider::Provider;
use crate::state::{LlmState, Served, settle_unserved};
use crate::types::{CompletionRequest, RequestCost, Usage};

/// Upstream response headers relayed to the caller
const RELAYED_RESPONSE_HEADERS: [&str; 4] = ["content-type", "cache-control", "retry-after", "request-id"];

/// Longest SSE line the usage scanner buffers; a longer one is skipped
const MAX_SCANNED_LINE_BYTES: usize = 4 << 20;

/// Longest `retry-after` a passthrough waits out before its one retry
const MAX_RETRY_WAIT: Duration = Duration::from_secs(10);

/// Wait before the retry when the upstream names none
const DEFAULT_RETRY_WAIT: Duration = Duration::from_millis(500);

/// Statuses a managed caller sees as the upstream sent them: errors in the
/// request itself or plain overload, which say nothing about Omni's account
const RELAYED_MANAGED_STATUSES: [u16; 5] = [400, 413, 422, 429, 529];

/// Upstream `error.type` values that are about Omni's account, not the request
const ACCOUNT_ERROR_TYPES: [&str; 3] = ["authentication_error", "permission_error", "billing_error"];

/// Web searches a request that sets no `max_uses` is assumed to run, for the
/// spend hold
const DEFAULT_WEB_SEARCH_USES: u32 = 10;

/// `service_tier` request values served at the standard price
const STANDARD_SERVICE_TIERS: [&str; 2] = ["auto", "standard_only"];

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

/// What a passthrough attempt decided
pub enum PassthroughOutcome {
    /// The request was served by an Anthropic upstream
    Served(PassthroughResponse),
    /// The request resolves to another provider: translate it, using what
    /// was already resolved
    Translate(PreResolved),
}

/// A request's provider resolution, carried on its context so the
/// translating path does not repeat the free allowance check and routing
#[derive(Clone)]
pub struct PreResolved {
    /// The model the request names after the free allowance check
    pub(crate) model: String,
    pub(crate) provider_name: String,
    pub(crate) model_id: String,
    pub(crate) provider: Arc<dyn Provider>,
    pub(crate) explicit_provider: bool,
}

impl PreResolved {
    /// Set what was resolved on the request and its context
    pub fn apply(self, request: &mut CompletionRequest, context: &mut RequestContext) {
        request.model.clone_from(&self.model);
        context.parts.extensions.insert(self);
    }
}

/// What a Messages body asks for beyond tokens, read from its JSON
#[derive(Debug, Default, Clone)]
pub struct RequestFeatures {
    /// Whether the body enables the web search server tool
    pub web_search: bool,
    /// A server tool the gateway cannot price (code execution, MCP)
    pub unpriced_tool: Option<String>,
    /// The `service_tier` the body asks for
    pub service_tier: Option<String>,
    /// The `speed` the body asks for
    pub speed: Option<String>,
    /// The `inference_geo` the body asks for
    pub inference_geo: Option<String>,
    /// Most web searches the body allows across its web search tools
    pub web_search_max_uses: u32,
}

impl RequestFeatures {
    /// Read the features of a Messages body
    pub fn of(body: &serde_json::Value) -> Self {
        let text = |field: &str| body.get(field).and_then(serde_json::Value::as_str).map(str::to_owned);
        let mut features = Self {
            service_tier: text("service_tier"),
            speed: text("speed"),
            inference_geo: text("inference_geo"),
            ..Self::default()
        };
        if body
            .get("mcp_servers")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|servers| !servers.is_empty())
        {
            features.unpriced_tool = Some("mcp_servers".to_owned());
        }
        for tool in body
            .get("tools")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
        {
            let kind = tool.get("type").and_then(serde_json::Value::as_str).unwrap_or("");
            if kind.starts_with("web_search") {
                features.web_search = true;
                let uses = tool
                    .get("max_uses")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(DEFAULT_WEB_SEARCH_USES, |uses| u32::try_from(uses).unwrap_or(u32::MAX));
                features.web_search_max_uses = features.web_search_max_uses.saturating_add(uses);
            } else if kind.starts_with("code_execution") || kind.starts_with("mcp") {
                features.unpriced_tool = Some(kind.to_owned());
            }
        }
        features
    }

    /// Refuse what a managed key cannot be billed for
    fn check_managed(&self, web_search_priced: bool) -> Result<(), LlmError> {
        let refuse = |what: &str| {
            Err(LlmError::InvalidRequest(format!(
                "{what} is not available on this key because its usage cannot be billed"
            )))
        };
        if let Some(tool) = &self.unpriced_tool {
            return refuse(&format!("the `{tool}` tool"));
        }
        if self.web_search && !web_search_priced {
            return refuse("the web search tool");
        }
        if let Some(tier) = self
            .service_tier
            .as_deref()
            .filter(|tier| !STANDARD_SERVICE_TIERS.contains(tier))
        {
            return refuse(&format!("`service_tier` `{tier}`"));
        }
        if let Some(speed) = self.speed.as_deref().filter(|speed| *speed != "standard") {
            return refuse(&format!("`speed` `{speed}`"));
        }
        // Regional inference is priced at a premium
        if let Some(geo) = self.inference_geo.as_deref().filter(|geo| *geo != "global") {
            return refuse(&format!("`inference_geo` `{geo}`"));
        }
        Ok(())
    }
}

impl LlmState {
    /// Forward an Anthropic Messages request to its upstream verbatim, when
    /// the request resolves to an Anthropic upstream
    ///
    /// `request` is the gateway's reading of `raw`, used for model
    /// resolution, routing, and the spend estimate; `raw` is what is
    /// forwarded, and `features` what it asks for beyond tokens. Answers
    /// [`PassthroughOutcome::Translate`] when the request does not resolve to
    /// an Anthropic upstream (the caller translates it as before), before any
    /// spend is reserved
    ///
    /// # Errors
    ///
    /// Returns an error when model or key resolution, or the spend check,
    /// refuses the request, a managed request asks for something that cannot
    /// be billed, or the upstream cannot be reached. An upstream that answers
    /// with an error status is not an error here: its response is relayed
    pub async fn anthropic_passthrough(
        &self,
        raw: &Bytes,
        request: &CompletionRequest,
        features: &RequestFeatures,
        context: &RequestContext,
    ) -> Result<PassthroughOutcome, LlmError> {
        let mut request = request.clone();
        let mut context = context.clone();

        // A card-verified free account is served the product's free model
        #[cfg(feature = "billing")]
        self.hold_free_allowance_to_free_model(&mut request, &context).await;

        let (provider_name, model_id, provider, explicit_provider) =
            self.resolve_provider(&request.model, &request, &context).await?;
        if provider.as_anthropic().is_none() {
            return Ok(PassthroughOutcome::Translate(PreResolved {
                model: request.model,
                provider_name,
                model_id,
                provider,
                explicit_provider,
            }));
        }

        self.resolve_api_key_for_request(&mut context, &provider_name)?;

        let managed = is_managed(&context);
        if managed {
            features.check_managed(self.inner.web_search_usd.is_some())?;
            if let Some(beta) = crate::provider::anthropic::unbillable_beta(context.headers()) {
                return Err(LlmError::InvalidRequest(format!(
                    "the `{beta}` beta is not available on this key because its usage cannot be billed"
                )));
            }
        }
        // The searches the request may run are held with its tokens
        let search_hold_usd = if managed {
            f64::from(features.web_search_max_uses) * self.inner.web_search_usd.unwrap_or(0.0)
        } else {
            0.0
        };

        #[cfg(feature = "billing")]
        let held: crate::state::Held = {
            crate::state::bound_managed_output(&mut request, &context);
            let stages = vec![vec![(provider_name.clone(), model_id.clone())]];
            self.admit_managed(&mut context, &stages, &request, search_hold_usd)
                .await?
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
            managed,
            prompt_estimate,
            started: Instant::now(),
        };

        // Served on its own task, so a caller that disconnects while the
        // upstream is answering cannot cancel it between the reservation and
        // its settlement: the upstream bills Omni either way
        let stream = request.stream;
        let handle = tokio::spawn(async move {
            if stream {
                attempt.stream(&provider, body).await
            } else {
                attempt.complete(&provider, body).await
            }
        });
        handle
            .await
            .map_err(|e| LlmError::Internal(anyhow::anyhow!("passthrough task failed: {e}")))?
            .map(PassthroughOutcome::Served)
    }
}

/// Whether the request is billed to Omni's own provider key
fn is_managed(context: &RequestContext) -> bool {
    context
        .billing_identity
        .as_ref()
        .is_some_and(|identity| identity.mode == synapse_core::BillingMode::Managed)
}

/// One passthrough call, from the upstream request to its settlement
struct Attempt {
    state: LlmState,
    context: RequestContext,
    served: Served,
    held: crate::state::Held,
    /// Whether the request runs on Omni's key
    managed: bool,
    prompt_estimate: u32,
    started: Instant,
}

impl Attempt {
    /// Send the request upstream, retrying once on the same provider when it
    /// is overloaded or erroring and asks to be retried within
    /// [`MAX_RETRY_WAIT`], answering the response or the failure to reach it
    async fn send(&self, provider: &Arc<dyn Provider>, body: Bytes) -> Result<reqwest::Response, LlmError> {
        let Some(anthropic) = provider.as_anthropic() else {
            return Err(LlmError::Internal(anyhow::anyhow!(
                "passthrough provider is not Anthropic"
            )));
        };
        let mut retried = false;
        loop {
            let response = match anthropic.forward_messages(body.clone(), &self.context).await {
                Ok(response) => response,
                Err(e) => {
                    self.record_outcome(false, None);
                    return Err(e);
                }
            };
            let status = response.status();
            let transient = status == http::StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
            if retried || !transient {
                return Ok(response);
            }
            let Some(wait) = retry_wait(response.headers()) else {
                return Ok(response);
            };
            tracing::info!(provider = %self.served.provider, status = %status, "retrying the upstream once");
            // The failed first attempt counts too
            self.record_outcome(false, None);
            retried = true;
            tokio::time::sleep(wait).await;
        }
    }

    /// Record the attempt on the provider's health and the routing feedback
    fn record_outcome(&self, success: bool, usage: Option<&Usage>) {
        let inner = &self.state.inner;
        // Health and routing feedback are shared by every caller of the
        // provider, so only Omni's own traffic can mark it failing: a BYOK
        // caller's bad key or rate limit is theirs alone
        if !success && !self.managed {
            return;
        }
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
    ///
    /// A managed caller sees the upstream's own answer only for errors in its
    /// request and plain overload; an authentication, permission, or billing
    /// failure is Omni's account problem and reaches the caller as a generic
    /// error (the detail is logged), and counts against the provider's health
    async fn relay_error(self, response: reqwest::Response) -> Result<PassthroughResponse, LlmError> {
        let status = response.status();
        let headers = relayed_headers(response.headers());
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(e) => {
                tracing::error!(provider = %self.served.provider, error = %e, "reading the upstream error failed");
                self.record_outcome(false, None);
                settle_unserved(&self.context, self.held);
                return Err(LlmError::Upstream("upstream response could not be read".to_owned()));
            }
        };

        let account_problem = is_account_problem(status, &body);
        let unhealthy = account_problem || status.is_server_error() || status == http::StatusCode::TOO_MANY_REQUESTS;
        self.record_outcome(!unhealthy, None);
        tracing::warn!(
            provider = %self.served.provider,
            status = %status,
            detail = %String::from_utf8_lossy(&body[..body.len().min(500)]),
            "upstream returned error"
        );
        settle_unserved(&self.context, self.held);

        let relay = !self.managed || (RELAYED_MANAGED_STATUSES.contains(&status.as_u16()) && !account_problem);
        if relay {
            return Ok(PassthroughResponse {
                status,
                headers,
                body: PassthroughBody::Bytes(body),
                cost: None,
            });
        }
        let (status, kind) = if (status.is_server_error() && !account_problem) || is_low_balance(status, &body) {
            (http::StatusCode::SERVICE_UNAVAILABLE, "overloaded_error")
        } else {
            (http::StatusCode::BAD_GATEWAY, "api_error")
        };
        let body = serde_json::json!({
            "type": "error",
            "error": { "type": kind, "message": "the model provider is unavailable, try again later" }
        });
        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        Ok(PassthroughResponse {
            status,
            headers,
            body: PassthroughBody::Bytes(Bytes::from(body.to_string())),
            cost: None,
        })
    }

    /// Serve a non-streamed request
    async fn complete(self, provider: &Arc<dyn Provider>, body: Bytes) -> Result<PassthroughResponse, LlmError> {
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
        self.finish_buffered(response).await
    }

    /// Read a whole successful response, bill it, and relay it
    ///
    /// The body's own format decides how its usage is read, whatever the
    /// request asked for: an upstream may answer a non-stream request with
    /// SSE, or a stream request with JSON
    async fn finish_buffered(self, response: reqwest::Response) -> Result<PassthroughResponse, LlmError> {
        let status = response.status();
        let headers = relayed_headers(response.headers());
        let is_sse = is_event_stream(&headers);
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(e) => {
                tracing::error!(provider = %self.served.provider, error = %e, "reading the upstream response failed");
                self.record_outcome(false, None);
                settle_unserved(&self.context, self.held);
                return Err(LlmError::Upstream("upstream response could not be read".to_owned()));
            }
        };

        let usage = if is_sse {
            let mut scanner = UsageScanner::default();
            scanner.push(&body);
            scanner.push(b"\n");
            Some(scanner.billable(self.prompt_estimate)).filter(|_| scanner.usage.is_reported())
        } else {
            response_usage(&body)
        };
        let usage = usage.unwrap_or_else(|| {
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
    async fn stream(self, provider: &Arc<dyn Provider>, body: Bytes) -> Result<PassthroughResponse, LlmError> {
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
        // An upstream that answers a stream request with a whole body is
        // read and billed as one
        if !is_event_stream(response.headers()) {
            return self.finish_buffered(response).await;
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
        let upstream = response
            .bytes_stream()
            .map(|chunk| chunk.map_err(|e| LlmError::Streaming(e.to_string())));
        let stream = PassthroughStream::new(Box::pin(upstream), self.prompt_estimate, settle);
        Ok(PassthroughResponse {
            status,
            headers,
            body: PassthroughBody::Stream(Box::pin(stream)),
            cost: None,
        })
    }
}

/// Whether an upstream error is a problem with Omni's account at the
/// provider (credentials, permission, credit balance) rather than the request
fn is_account_problem(status: http::StatusCode, body: &[u8]) -> bool {
    if matches!(status.as_u16(), 401..=403) {
        return true;
    }
    is_low_balance(status, body)
        || serde_json::from_slice::<serde_json::Value>(body)
            .ok()
            .and_then(|body| {
                body.get("error")?
                    .get("type")?
                    .as_str()
                    .map(|kind| ACCOUNT_ERROR_TYPES.contains(&kind))
            })
            .unwrap_or(false)
}

/// Whether an upstream 400 reports Omni's credit balance as too low, which
/// Anthropic sends as an `invalid_request_error`. Only the upstream's own
/// error message is read, never anything the caller sent
fn is_low_balance(status: http::StatusCode, body: &[u8]) -> bool {
    status == http::StatusCode::BAD_REQUEST
        && serde_json::from_slice::<serde_json::Value>(body)
            .ok()
            .and_then(|body| {
                body.get("error")?
                    .get("message")?
                    .as_str()
                    .map(|message| message.to_ascii_lowercase().contains("credit balance"))
            })
            .unwrap_or(false)
}

/// How long to wait before the one retry, `None` when the upstream asks for
/// longer than [`MAX_RETRY_WAIT`]
fn retry_wait(headers: &http::HeaderMap) -> Option<Duration> {
    let Some(value) = headers.get(http::header::RETRY_AFTER) else {
        return Some(DEFAULT_RETRY_WAIT);
    };
    let seconds = value.to_str().ok()?.trim().parse::<f64>().ok()?;
    let wait = Duration::try_from_secs_f64(seconds.max(0.0)).ok()?;
    (wait <= MAX_RETRY_WAIT).then_some(wait)
}

/// Whether a response is an SSE stream
pub fn is_event_stream(headers: &http::HeaderMap) -> bool {
    headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim_start().to_ascii_lowercase().starts_with("text/event-stream"))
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
    /// The part of the cache writes made to the one hour cache
    cache_write_1h: Option<u32>,
    web_search: Option<u32>,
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
        let nested = |outer: &str, name: &str| {
            usage
                .get(outer)
                .and_then(|inner| inner.get(name))
                .and_then(serde_json::Value::as_u64)
                .map(|tokens| u32::try_from(tokens).unwrap_or(u32::MAX))
        };
        self.cache_write_1h = nested("cache_creation", "ephemeral_1h_input_tokens").or(self.cache_write_1h);
        self.web_search = nested("server_tool_use", "web_search_requests").or(self.web_search);
        // A premium tier is billed by the provider at a rate the gateway does
        // not price, so it is refused on managed keys when requested and
        // flagged here when the provider applied it anyway
        let premium = usage.get("service_tier").and_then(serde_json::Value::as_str) == Some("priority")
            || usage.get("speed").and_then(serde_json::Value::as_str) == Some("fast");
        if premium {
            tracing::error!(
                "upstream applied a premium tier to a request that should not have it, billing it at the standard rate"
            );
        }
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
        cache_write_1h_tokens: wire.cache_write_1h.unwrap_or(0).min(cache_write_tokens),
        web_search_requests: wire.web_search.unwrap_or(0),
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
    /// Web searches started so far, for a stream cut before its final usage
    searches_started: u32,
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
        if !carries(b"\"usage\"") && !carries(b"\"content_block_delta\"") && !carries(b"\"server_tool_use\"") {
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
            Some("content_block_start") => {
                let block = event.get("content_block");
                let text = |field: &str| {
                    block
                        .and_then(|block| block.get(field))
                        .and_then(serde_json::Value::as_str)
                };
                if text("type") == Some("server_tool_use") && text("name") == Some("web_search") {
                    self.searches_started = self.searches_started.saturating_add(1);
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
            wire.web_search = Some(wire.web_search.unwrap_or(0).max(self.searches_started));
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
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, LlmError>> + Send>>,
    scanner: UsageScanner,
    prompt_estimate: u32,
    settle: Option<Settle>,
    failed: bool,
    /// The upstream is finished with, by its end or its failure
    inner_done: bool,
    waiting: Option<(tokio::task::JoinHandle<()>, Pin<Box<tokio::time::Sleep>>)>,
}

/// The SSE event a stream the upstream cut off ends with, in Anthropic's own
/// error format, so the caller sees why it stopped instead of a bare close
const INTERRUPTED_EVENT: &str = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"the upstream connection was interrupted\"}}\n\n";

impl PassthroughStream {
    fn new(
        inner: Pin<Box<dyn Stream<Item = Result<Bytes, LlmError>> + Send>>,
        prompt_estimate: u32,
        settle: Settle,
    ) -> Self {
        Self {
            inner,
            scanner: UsageScanner::default(),
            prompt_estimate,
            settle: Some(settle),
            failed: false,
            inner_done: false,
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

            let next = if this.inner_done {
                Poll::Ready(None)
            } else {
                this.inner.as_mut().poll_next(cx)
            };
            match next {
                Poll::Ready(Some(Ok(chunk))) => {
                    this.scanner.push(&chunk);
                    return Poll::Ready(Some(Ok(chunk)));
                }
                Poll::Ready(Some(Err(e))) => {
                    tracing::warn!(error = %e, "upstream stream failed partway");
                    this.failed = true;
                    this.inner_done = true;
                    return Poll::Ready(Some(Ok(Bytes::from_static(INTERRUPTED_EVENT.as_bytes()))));
                }
                Poll::Ready(None) => {
                    this.inner_done = true;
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
    fn requests_are_checked_for_what_a_managed_key_cannot_bill() {
        let features = |body: serde_json::Value| RequestFeatures::of(&body);
        let ok = features(serde_json::json!({"tools":[{"name":"x","input_schema":{}}],"service_tier":"auto"}));
        assert!(ok.check_managed(false).is_ok());
        assert!(
            features(serde_json::json!({"tools":[{"type":"code_execution_20250522","name":"c"}]}))
                .check_managed(true)
                .is_err()
        );
        assert!(
            features(serde_json::json!({"mcp_servers":[{"name":"m"}]}))
                .check_managed(true)
                .is_err()
        );
        let search = features(serde_json::json!({"tools":[{"type":"web_search_20250305","name":"web_search"}]}));
        assert!(search.check_managed(false).is_err());
        assert!(search.check_managed(true).is_ok());
        assert!(
            features(serde_json::json!({"service_tier":"priority"}))
                .check_managed(true)
                .is_err()
        );
        assert!(
            features(serde_json::json!({"speed":"fast"}))
                .check_managed(true)
                .is_err()
        );
    }

    #[test]
    fn nested_usage_reports_one_hour_cache_writes_and_web_searches() {
        let body = br#"{"usage":{"input_tokens":1,"output_tokens":2,"cache_creation_input_tokens":1000,
            "cache_creation":{"ephemeral_5m_input_tokens":400,"ephemeral_1h_input_tokens":600},
            "server_tool_use":{"web_search_requests":3}}}"#;
        let usage = response_usage(body).unwrap();
        assert_eq!(
            (
                usage.cache_write_tokens,
                usage.cache_write_1h_tokens,
                usage.web_search_requests
            ),
            (1000, 600, 3)
        );
    }

    #[test]
    fn upstream_account_problems_are_told_by_status_and_error_type() {
        let status = |code: u16| http::StatusCode::from_u16(code).unwrap();
        assert!(is_account_problem(status(401), b"{}"));
        assert!(is_account_problem(status(403), b"{}"));
        assert!(is_account_problem(
            status(400),
            br#"{"type":"error","error":{"type":"billing_error","message":"x"}}"#
        ));
        // Anthropic reports a low balance as a plain request error
        assert!(is_account_problem(
            status(400),
            br#"{"type":"error","error":{"type":"invalid_request_error","message":"Your Credit Balance is too low"}}"#
        ));
        assert!(!is_account_problem(
            status(400),
            br#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens is too large"}}"#
        ));
        assert!(!is_account_problem(
            status(429),
            br#"{"type":"error","error":{"type":"rate_limit_error","message":"credit balance"}}"#
        ));
        assert!(!is_account_problem(status(400), b"not json"));
    }

    #[test]
    fn a_stream_cut_before_its_final_usage_counts_the_searches_it_started() {
        let mut scanner = UsageScanner::default();
        scanner.push(
            b"data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
        );
        for _ in 0..2 {
            scanner.push(b"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n\n");
        }
        assert_eq!(scanner.billable(0).web_search_requests, 2);
        // Once the final usage reports its own count, that wins
        scanner.push(b"data: {\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":5,\"server_tool_use\":{\"web_search_requests\":1}}}\n\n");
        assert_eq!(scanner.billable(0).web_search_requests, 1);
    }

    #[test]
    fn a_retry_after_over_ten_seconds_is_not_waited_out() {
        let with = |value: &str| {
            let mut headers = http::HeaderMap::new();
            headers.insert(http::header::RETRY_AFTER, http::HeaderValue::from_str(value).unwrap());
            headers
        };
        assert_eq!(retry_wait(&with("2")), Some(Duration::from_secs(2)));
        assert_eq!(retry_wait(&with("30")), None);
        assert_eq!(retry_wait(&http::HeaderMap::new()), Some(DEFAULT_RETRY_WAIT));
    }

    #[tokio::test]
    async fn an_upstream_cut_off_mid_stream_ends_with_an_error_event_and_is_settled_once() {
        let settled = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = std::sync::Arc::clone(&settled);
        let settle: Settle = Box::new(move |usage| {
            sink.lock().unwrap().push(usage);
            Box::pin(async {})
        });
        let start = Bytes::from_static(
            b"data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":200,\"output_tokens\":1}}}\n\n",
        );
        let inner = futures_util::stream::iter(vec![Ok(start.clone()), Err(LlmError::Streaming("reset".to_owned()))]);
        let mut stream = PassthroughStream::new(Box::pin(inner), 1000, settle);

        let mut items = Vec::new();
        while let Some(item) = stream.next().await {
            items.push(item.unwrap());
        }
        drop(stream);

        assert_eq!(items[0], start);
        assert_eq!(items[1], Bytes::from_static(INTERRUPTED_EVENT.as_bytes()));
        assert_eq!(items.len(), 2);
        let settled = settled.lock().unwrap().clone();
        assert_eq!(settled.len(), 1);
        // Charged what the upstream reported, not the 1000 token estimate
        assert_eq!(settled[0].prompt_tokens, 200);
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
