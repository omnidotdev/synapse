//! Core LLM state and provider resolution logic

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use futures_util::{Stream, StreamExt};
use secrecy::SecretString;
use synapse_config::{FailoverConfig, LlmConfig, LlmProviderType, RoutingConfig};
use synapse_core::RequestContext;
use synapse_routing::{FeedbackTracker, ModelRegistry, RequestFeedback, StrategyRegistry};

use crate::discovery;
use crate::error::LlmError;
use crate::health::ProviderHealthTracker;
use crate::policy::{ProductModelPolicy, ProductPolicies};
use crate::provider::Provider;
use crate::routing::ModelRouter;
use crate::types::{CompletionRequest, CompletionResponse, RequestCost, StreamEvent, Usage};
use synapse_core::MarginPolicy;

/// Virtual model names that trigger smart routing
pub(crate) const ROUTING_CLASSES: &[&str] = &["auto", "fast", "best", "cheap"];

/// A stream of completion events
pub(crate) type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>;

/// A managed request's reserved spend and the tab its billed attempts add to,
/// settled once it is served or released when it is not (nothing without the
/// billing feature)
#[cfg(feature = "billing")]
pub(crate) type Held = Option<(synapse_billing::Reservation, crate::tab::SpendTab)>;
#[cfg(not(feature = "billing"))]
pub(crate) type Held = ();

/// The provider and model that served a request
///
/// Failover and cascade escalation can serve a request from a different model
/// than the one resolved for it, so billing, metering, usage reports, and the
/// cache follow this, never the resolved pair
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Served {
    pub(crate) provider: String,
    pub(crate) model: String,
}

impl Served {
    pub(crate) fn new(provider: &str, model: &str) -> Self {
        Self {
            provider: provider.to_owned(),
            model: model.to_owned(),
        }
    }
}

/// An attempt whose response was thrown away after its provider was paid
///
/// A cascade discards the cheap model's answer when it escalates, but the
/// upstream cost of producing it was incurred, so its usage is billed at its
/// own model's price alongside the attempt that served the request
#[derive(Debug, Clone)]
pub(crate) struct Discarded {
    pub(crate) served: Served,
    pub(crate) usage: Usage,
}

/// Shared state for LLM route handlers
#[derive(Clone)]
pub struct LlmState {
    pub(crate) inner: Arc<LlmStateInner>,
}

pub(crate) struct LlmStateInner {
    pub(crate) router: ModelRouter,
    pub(crate) providers: HashMap<String, Arc<dyn Provider>>,
    pub(crate) health: ProviderHealthTracker,
    pub(crate) failover: FailoverConfig,
    pub(crate) routing_config: RoutingConfig,
    pub(crate) model_registry: ModelRegistry,
    pub(crate) strategy_registry: StrategyRegistry,
    pub(crate) feedback: FeedbackTracker,
    /// Managed provider keys (provider name → API key) for managed billing mode
    pub(crate) managed_keys: HashMap<String, SecretString>,
    /// Markup applied to upstream cost for managed usage
    pub(crate) margins: MarginPolicy,
    /// Price of one web search request, when the gateway bills it
    pub(crate) web_search_usd: Option<f64>,
    /// Chat models each product-scoped key may use
    pub(crate) product_policies: ProductPolicies,
    /// Routing strategies per product with a policy, configured with only the
    /// models that product may use
    pub(crate) product_strategies: HashMap<String, StrategyRegistry>,
    /// Usage recorder for billing metering (billing feature only)
    #[cfg(feature = "billing")]
    pub(crate) usage_recorder: Option<synapse_billing::UsageRecorder>,
    /// Billing client for pre-request credit checks (billing feature only)
    #[cfg(feature = "billing")]
    pub(crate) billing_client: Option<synapse_billing::AetherClient>,
    /// Response cache (cache feature only)
    #[cfg(feature = "cache")]
    pub(crate) response_cache: Option<synapse_cache::ResponseCache>,
    /// Receives successful exchanges for opt-in AI training sample capture
    pub(crate) sample_sink: Option<Arc<dyn crate::capture::SampleSink>>,
}

impl LlmState {
    /// Execute a non-streaming completion with automatic provider
    /// resolution, smart routing, and failover
    ///
    /// # Errors
    ///
    /// Returns an error if model resolution or all provider attempts fail
    pub async fn complete(
        &self,
        request: CompletionRequest,
        context: RequestContext,
    ) -> Result<CompletionResponse, LlmError> {
        // Served on its own task, so a caller that disconnects mid-call cannot
        // cancel it between the provider call and its settlement: the
        // provider bills Omni for the work either way, so the request is
        // always charged what it actually used
        let this = self.clone();
        tokio::spawn(async move { this.complete_detached(request, context).await })
            .await
            .map_err(|e| LlmError::Internal(anyhow::anyhow!("completion task failed: {e}")))?
    }

    #[allow(clippy::cognitive_complexity)]
    async fn complete_detached(
        &self,
        #[cfg_attr(not(feature = "billing"), allow(unused_mut))] mut request: CompletionRequest,
        mut context: RequestContext,
    ) -> Result<CompletionResponse, LlmError> {
        let (provider_name, model_id, provider, explicit_provider) = self.resolve_for(&mut request, &context).await?;

        // Resolve API key based on billing mode
        self.resolve_api_key_for_request(&mut context, &provider_name)?;

        // Pre-request spend reservation for managed billing (a hold on the
        // credit wallet, or a check of the product's included allowance),
        // priced on the most expensive model that may serve the request (a
        // managed request for an unpriced model is refused here)
        #[cfg(feature = "billing")]
        let held: Held = {
            bound_managed_output(&mut request, &context);
            let stages = self.serving_candidates(&context, &provider_name, &model_id, explicit_provider, false);
            self.admit_managed(&mut context, &stages, &request, 0.0).await?
        };
        #[cfg(not(feature = "billing"))]
        let held: Held = ();

        // The cache is consulted only after every check a live request gets
        // (auth and entitlements in middleware, provider and key resolution,
        // the spend check above), and a hit is billed exactly like a served
        // request: the caller receives the full value of the response, so the
        // cache is a gateway cost optimization, never a free tier
        #[cfg(feature = "cache")]
        let cache_key = self.response_cache_key(&request, &context);

        #[cfg(feature = "cache")]
        if let Some(ref key) = cache_key
            && let Some(ref cache) = self.inner.response_cache
        {
            match cache.get(key).await {
                Ok(Some(cached)) => match serde_json::from_str::<CompletionResponse>(&cached.body) {
                    Ok(mut response) => {
                        tracing::info!(
                            provider = %cached.provider,
                            model = %cached.model,
                            "serving cached response"
                        );
                        // Bill on the model that produced the cached response
                        if let Some(ref mut usage) = response.usage {
                            self.record_served_usage(&context, &cached.provider, &cached.model, usage);
                            usage.cost = self.request_cost(&context, &cached.provider, &cached.model, usage);
                        }
                        self.settle_served(&context, held, &cached.provider, &cached.model)
                            .await;
                        return Ok(response);
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "cached response unreadable, proceeding without cache");
                    }
                },
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "cache lookup failed, proceeding without cache");
                }
            }
        }

        // Skip failover when the user explicitly selected a provider (e.g.
        // "nvidia/moonshotai/kimi-k2.5"), surface the error instead of
        // silently routing to a different model
        let outcome = if explicit_provider {
            self.complete_direct(&request, &context, &provider_name, &model_id, &provider)
                .await
        } else {
            self.complete_with_failover(&request, &context, &provider_name, &model_id, &provider)
                .await
        };
        let (served, mut response) = match outcome {
            Ok(served) => served,
            Err(e) => {
                settle_unserved(&context, held);
                return Err(e);
            }
        };

        if let Some(ref mut usage) = response.usage {
            self.record_served_usage(&context, &served.provider, &served.model, usage);
            usage.cost = self.request_cost(&context, &served.provider, &served.model, usage);
        } else {
            // A provider that reports no usage is billed on an estimate rather
            // than served for free
            let usage = crate::meter::estimated_response_usage(&request, &response);
            tracing::info!(?usage, "response without usage, settling on an estimate");
            self.record_served_usage(&context, &served.provider, &served.model, &usage);
        }
        self.settle_served(&context, held, &served.provider, &served.model)
            .await;

        // Store successful response in cache. A response without usage is
        // never stored, since a hit on it could not be billed
        #[cfg(feature = "cache")]
        if let Some(ref key) = cache_key
            && response.usage.is_some()
            && let Some(ref cache) = self.inner.response_cache
            && let Ok(body) = serde_json::to_string(&response)
        {
            let entry = synapse_cache::CachedResponse {
                body,
                model: served.model,
                provider: served.provider,
            };
            if let Err(e) = cache.put(key, &entry, None).await {
                tracing::warn!(error = %e, "failed to cache response");
            }
        }

        Ok(response)
    }

    /// Meter, charge, and report a served completion's usage
    ///
    /// Shared by live responses, cache hits, and discarded cascade attempts so
    /// all are billed the same way: usage events, the attempt's charge on the
    /// request's tab (settled once against its reservation), and the
    /// dashboard usage report
    pub(crate) fn record_served_usage(
        &self,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        usage: &Usage,
    ) {
        // Record usage for billing
        #[cfg(feature = "billing")]
        if let Some(ref recorder) = self.inner.usage_recorder {
            dispatch_usage_event(
                recorder,
                context,
                provider_name,
                model_id,
                usage,
                &self.inner.model_registry,
                &self.inner.margins,
                self.inner.web_search_usd,
            );
        }

        // The attempt's charge, settled with the request's reservation
        #[cfg(feature = "billing")]
        if let Some(tab) = context.parts.extensions.get::<crate::tab::SpendTab>() {
            tab.add(
                self.request_cost(context, provider_name, model_id, usage)
                    .map(|cost| cost.cost_usd),
            );
        }

        // Report usage to synapse-api for dashboard charts and reconciliation
        synapse_core::report_served_usage(
            &context.parts.extensions,
            self.served_usage(context, provider_name, model_id, usage),
        );
    }

    /// The usage report for a served completion attempt, carrying exactly
    /// what the attempt was charged
    fn served_usage(
        &self,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        usage: &Usage,
    ) -> synapse_core::ServedUsage {
        synapse_core::ServedUsage {
            modality: synapse_core::Modality::Completion,
            provider: provider_name.to_owned(),
            model: model_id.to_owned(),
            input_tokens: usage.prompt_total(),
            output_tokens: usage.completion_tokens,
            charged_usd: self
                .request_cost(context, provider_name, model_id, usage)
                .map_or(0.0, |cost| cost.cost_usd),
        }
    }

    /// What a served attempt cost the caller, for reporting on its usage
    ///
    /// Priced on the model that served it. A managed attempt served by a
    /// model with no price of its own is priced from its usage on the model
    /// its reservation was priced on, so it is charged what it used rather
    /// than the whole reserved estimate. `None` when the request is not
    /// billed (no billing identity), or nothing can price it. A BYOK request
    /// costs the caller nothing here: they pay their provider directly
    #[cfg_attr(not(feature = "billing"), allow(clippy::unused_self))]
    pub(crate) fn request_cost(
        &self,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        usage: &Usage,
    ) -> Option<RequestCost> {
        #[cfg(feature = "billing")]
        {
            let priced = |provider_name: &str, model_id: &str| {
                attempt_cost(
                    &self.inner.model_registry,
                    &self.inner.margins,
                    context,
                    provider_name,
                    model_id,
                    usage,
                    self.inner.web_search_usd,
                )
            };
            priced(provider_name, model_id).or_else(|| {
                let tab = context.parts.extensions.get::<crate::tab::SpendTab>()?;
                let (basis_provider, basis_model) = tab.basis()?;
                if (basis_provider, basis_model) == (provider_name, model_id) {
                    return None;
                }
                tracing::warn!(
                    provider = %provider_name,
                    model = %model_id,
                    basis = %format!("{basis_provider}/{basis_model}"),
                    "served model has no price, charging its usage at the reserved model's price"
                );
                priced(basis_provider, basis_model)
            })
        }

        #[cfg(not(feature = "billing"))]
        {
            let _ = (context, provider_name, model_id, usage);
            None
        }
    }

    /// Set the request's cost on the stream's usage event, including the
    /// cost of any attempt billed before the one serving the stream
    fn with_reported_cost(
        &self,
        stream: EventStream,
        context: &RequestContext,
        served: &Served,
        prior_cost: Option<RequestCost>,
    ) -> EventStream {
        let this = self.clone();
        let ctx = context.clone();
        let served = served.clone();
        Box::pin(stream.map(move |mut item| {
            if let Ok(StreamEvent::Usage(ref mut usage)) = item {
                let cost = this.request_cost(&ctx, &served.provider, &served.model, usage);
                usage.cost = match (cost, prior_cost) {
                    (Some(cost), Some(prior)) => Some(prior.plus(cost)),
                    (cost, prior) => cost.or(prior),
                };
            }
            item
        }))
    }

    /// Cache key for a request, when the response cache applies to it
    ///
    /// `None` unless the cache is configured, the caller opted in, the
    /// request is not streamed, and the caller has an identity to scope the
    /// entry to (an anonymous request is never cached)
    #[cfg(feature = "cache")]
    fn response_cache_key(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
    ) -> Option<synapse_cache::CacheKey> {
        self.inner.response_cache.as_ref()?;

        let opted_in = synapse_cache::opt_in_requested(
            context
                .headers()
                .get(synapse_cache::OPT_IN_HEADER)
                .and_then(|v| v.to_str().ok()),
        );
        if !synapse_cache::is_cacheable(opted_in, request.stream) {
            return None;
        }

        let scope = cache_scope(context)?;
        synapse_cache::CacheKey::new(&scope, request)
            .inspect_err(|e| tracing::warn!(error = %e, "cache key derivation failed, proceeding without cache"))
            .ok()
    }

    /// Execute a streaming completion with automatic provider
    /// resolution, smart routing, failover, and optional cascade
    ///
    /// # Errors
    ///
    /// Returns an error if model resolution or all provider attempts fail
    #[allow(clippy::too_many_lines)]
    pub async fn complete_stream(
        &self,
        #[cfg_attr(not(feature = "billing"), allow(unused_mut))] mut request: CompletionRequest,
        mut context: RequestContext,
    ) -> Result<(String, EventStream), LlmError> {
        let (provider_name, model_id, provider, explicit_provider) = self.resolve_for(&mut request, &context).await?;
        let original_model = request.model.clone();

        // Resolve API key based on billing mode
        self.resolve_api_key_for_request(&mut context, &provider_name)?;

        let cascade = !explicit_provider && self.is_cascade_strategy(&original_model);

        // Pre-request spend check for managed billing (the credit wallet, or
        // the product's included allowance), priced on the most expensive
        // model that may serve each attempt, summed over the attempts a
        // cascade may bill (a managed request for an unpriced model is
        // refused here). The reservation is settled when the stream ends
        #[cfg(feature = "billing")]
        let held: Held = {
            bound_managed_output(&mut request, &context);
            let stages = self.serving_candidates(&context, &provider_name, &model_id, explicit_provider, cascade);
            self.admit_managed(&mut context, &stages, &request, 0.0).await?
        };
        #[cfg(not(feature = "billing"))]
        let held: Held = ();

        // What the request cost before the attempt that serves the stream
        // (a discarded cascade attempt), added to the cost it reports
        let mut prior_cost: Option<RequestCost> = None;

        // Skip failover/cascade when the user explicitly selected a
        // provider, surface the error instead of silently routing to a
        // different model
        let outcome = if explicit_provider {
            self.complete_stream_direct(&request, &context, &provider_name, &model_id, &provider)
                .await
        } else if cascade {
            match self
                .complete_stream_with_cascade(
                    &request,
                    &context,
                    &provider_name,
                    &model_id,
                    &provider,
                    &self.inner.routing_config.cascade,
                )
                .await
            {
                Ok((served, stream, discarded)) => {
                    // The escalated stream is metered below; the discarded
                    // first attempt was paid for upstream, so it is billed at
                    // its own price
                    if let Some(Discarded { served, usage }) = discarded {
                        self.record_served_usage(&context, &served.provider, &served.model, &usage);
                        prior_cost = self.request_cost(&context, &served.provider, &served.model, &usage);
                    }
                    Ok((served, stream))
                }
                Err(e) => Err(e),
            }
        } else {
            self.complete_stream_with_failover(&request, &context, &provider_name, &model_id, &provider)
                .await
        };
        // An attempt billed before the failure (a cascade attempt cut off
        // mid-buffer) is charged; otherwise the reservation is freed
        let (served, stream) = match outcome {
            Ok(served) => served,
            Err(e) => {
                settle_unserved(&context, held);
                return Err(e);
            }
        };

        // The stream's charge is named up front, in its response headers:
        // its hold is settled under this key when the stream ends
        #[cfg(feature = "billing")]
        if let Some(charge_id) = held.as_ref().and_then(|(reservation, _)| reservation.charge_id()) {
            crate::charge::record_charge(&context.parts.extensions, charge_id);
        }

        // Report what the request cost on the stream's final usage
        let stream = self.with_reported_cost(stream, &context, &served, prior_cost);

        // Meter, charge, and report the stream exactly once, on the model
        // that served it, whenever it terminates: its normal end, a client
        // disconnect, or a provider error mid-stream
        let tally = crate::meter::UsageTally::new(crate::estimate::estimated_input_tokens(&request.messages));
        let settle = self.stream_settlement(&context, &served, held);
        let stream = crate::meter::MeteredStream::new(stream, tally, settle, None);

        Ok((served.model, Box::pin(stream)))
    }

    /// Settle a served stream's usage: the usage events, the reservation
    /// (at everything the request billed), and the dashboard usage report
    #[cfg_attr(not(feature = "billing"), allow(unused_variables))]
    pub(crate) fn stream_settlement(
        &self,
        context: &RequestContext,
        served: &Served,
        held: Held,
    ) -> crate::meter::Settle {
        let this = self.clone();
        let ctx = context.clone();
        let served = served.clone();
        Box::new(move |usage: Usage| {
            #[cfg(feature = "billing")]
            {
                let inner = &this.inner;
                if let Some(ref recorder) = inner.usage_recorder {
                    dispatch_usage_event(
                        recorder,
                        &ctx,
                        &served.provider,
                        &served.model,
                        &usage,
                        &inner.model_registry,
                        &inner.margins,
                        inner.web_search_usd,
                    );
                }
            }

            // Report usage to synapse-api for dashboard charts and reconciliation
            synapse_core::report_served_usage(
                &ctx.parts.extensions,
                this.served_usage(&ctx, &served.provider, &served.model, &usage),
            );

            // Settle the reservation at everything the request billed, this
            // stream's usage included. The stream waits on it (bounded)
            // before its terminal event, so the debit its charge id names
            // exists once the client sees the stream end; a settlement that
            // fails is retried in the background under the same key
            #[cfg(feature = "billing")]
            if let Some((reservation, tab)) = held {
                tab.add(
                    this.request_cost(&ctx, &served.provider, &served.model, &usage)
                        .map(|cost| cost.cost_usd),
                );
                let amount = tab.amount(reservation.estimated_usd());
                let description = format!("{}/{}", served.provider, served.model);
                return Box::pin(async move {
                    reservation.settle(amount, &description).await;
                });
            }
            Box::pin(async {})
        })
    }

    /// Build `LlmState` from configuration, constructing all providers
    ///
    /// # Errors
    ///
    /// Returns an error if any provider fails to initialize.
    pub async fn from_config(config: LlmConfig) -> Result<Self, LlmError> {
        let mut providers: HashMap<String, Arc<dyn Provider>> = HashMap::new();

        for (name, provider_config) in &config.providers {
            if provider_config.forward_authorization {
                tracing::warn!(
                    provider = %name,
                    "forward_authorization is deprecated and has no effect, the resolved request key is always used"
                );
            }

            let provider: Arc<dyn Provider> = match &provider_config.provider_type {
                LlmProviderType::Openai => Arc::new(crate::provider::openai::OpenAiProvider::new(
                    name.clone(),
                    provider_config,
                )?),
                LlmProviderType::Anthropic => Arc::new(crate::provider::anthropic::AnthropicProvider::new(
                    name.clone(),
                    provider_config,
                )?),
                LlmProviderType::Google => Arc::new(crate::provider::google::GoogleProvider::new(
                    name.clone(),
                    provider_config,
                )?),
                LlmProviderType::Bedrock(_) => {
                    Arc::new(crate::provider::bedrock::BedrockProvider::new(name.clone(), provider_config).await?)
                }
            };

            providers.insert(name.clone(), provider);
        }

        let health = ProviderHealthTracker::new(config.failover.circuit_breaker.clone());
        let failover = config.failover.clone();
        let routing_config = config.routing.clone();
        let web_search_usd = config.server_tools.web_search_usd_per_request;
        let model_registry = ModelRegistry::from_config(&config.routing.models);
        let strategy_registry = StrategyRegistry::from_config(&config.routing);
        let router = ModelRouter::new(&config);
        let feedback = FeedbackTracker::new();

        // Start background model discovery
        discovery::start_discovery(config, router.known_models());

        Ok(Self {
            inner: Arc::new(LlmStateInner {
                router,
                providers,
                health,
                failover,
                routing_config,
                model_registry,
                strategy_registry,
                feedback,
                managed_keys: HashMap::new(),
                margins: MarginPolicy::default(),
                web_search_usd,
                product_policies: ProductPolicies::default(),
                product_strategies: HashMap::new(),
                #[cfg(feature = "billing")]
                usage_recorder: None,
                #[cfg(feature = "billing")]
                billing_client: None,
                #[cfg(feature = "cache")]
                response_cache: None,
                sample_sink: None,
            }),
        })
    }

    /// Configure managed provider keys for billing
    ///
    /// Must be called before the state is shared with handlers.
    ///
    /// # Panics
    ///
    /// Panics if called after the inner `Arc` has been cloned
    pub fn set_managed_keys(&mut self, keys: HashMap<String, SecretString>) {
        let inner = Arc::get_mut(&mut self.inner).expect("set_managed_keys must be called before state is shared");
        inner.managed_keys = keys;
    }

    /// Configure the markup applied to managed usage
    ///
    /// Must be called before the state is shared with handlers.
    ///
    /// # Panics
    ///
    /// Panics if called after the inner `Arc` has been cloned
    pub fn set_margin_policy(&mut self, margins: MarginPolicy) {
        let inner = Arc::get_mut(&mut self.inner).expect("set_margin_policy must be called before state is shared");
        inner.margins = margins;
    }

    /// Configure the chat models each product-scoped key may use
    ///
    /// Must be called before the state is shared with handlers.
    ///
    /// # Panics
    ///
    /// Panics if called after the inner `Arc` has been cloned
    pub fn set_product_policies(&mut self, policies: ProductPolicies) {
        let inner = Arc::get_mut(&mut self.inner).expect("set_product_policies must be called before state is shared");
        inner.product_strategies = policies
            .iter()
            .map(|(product, policy)| {
                let mut config = inner.routing_config.clone();
                restrict_routing_config(&mut config, policy);
                (product.clone(), StrategyRegistry::from_config(&config))
            })
            .collect();
        inner.product_policies = policies;
    }

    /// Attach a usage recorder for billing metering
    ///
    /// Must be called before the state is shared with handlers.
    ///
    /// # Panics
    ///
    /// Panics if called after the inner `Arc` has been cloned (i.e.
    /// after the state has been shared with route handlers)
    #[cfg(feature = "billing")]
    pub fn set_usage_recorder(&mut self, recorder: synapse_billing::UsageRecorder) {
        Arc::get_mut(&mut self.inner)
            .expect("set_usage_recorder must be called before state is shared")
            .usage_recorder = Some(recorder);
    }

    /// Attach a billing client for pre-request credit checks
    ///
    /// Must be called before the state is shared with handlers.
    ///
    /// # Panics
    ///
    /// Panics if called after the inner `Arc` has been cloned
    #[cfg(feature = "billing")]
    pub fn set_billing_client(&mut self, client: synapse_billing::AetherClient) {
        let inner = Arc::get_mut(&mut self.inner).expect("set_billing_client must be called before state is shared");
        inner.billing_client = Some(client);
    }

    /// Attach a response cache for LLM completions
    ///
    /// Must be called before the state is shared with handlers.
    ///
    /// # Panics
    ///
    /// Panics if called after the inner `Arc` has been cloned
    #[cfg(feature = "cache")]
    pub fn set_response_cache(&mut self, cache: synapse_cache::ResponseCache) {
        Arc::get_mut(&mut self.inner)
            .expect("set_response_cache must be called before state is shared")
            .response_cache = Some(cache);
    }

    /// Attach a sink for opt-in AI training sample capture
    ///
    /// Must be called before the state is shared with handlers.
    ///
    /// # Panics
    ///
    /// Panics if called after the inner `Arc` has been cloned
    pub fn set_sample_sink(&mut self, sink: Arc<dyn crate::capture::SampleSink>) {
        Arc::get_mut(&mut self.inner)
            .expect("set_sample_sink must be called before state is shared")
            .sample_sink = Some(sink);
    }

    /// The installed sample sink, if any
    pub(crate) fn sample_sink(&self) -> Option<&Arc<dyn crate::capture::SampleSink>> {
        self.inner.sample_sink.as_ref()
    }

    /// List all available models across providers
    pub async fn list_models(&self) -> Vec<(String, String)> {
        self.inner.router.list_models().await
    }

    /// The models a caller may use, as `GET /v1/models` lists them
    ///
    /// A product-scoped key with a model policy sees exactly its product's
    /// models, in policy order, with its default flagged. Any other caller
    /// sees every model the gateway serves. Each entry is priced in retail
    /// credits per million tokens with the margin the caller is billed at, or
    /// unpriced when the caller is not billed for it (BYOK, no billing
    /// identity, or a model with no price profile)
    pub async fn models_for(&self, context: Option<&RequestContext>) -> Vec<ListedModel> {
        if let Some(policy) = context.and_then(|ctx| self.inner.product_policies.for_context(ctx)) {
            return policy
                .models()
                .iter()
                .map(|(provider, model)| {
                    let mut listed = self.listed_model(context, provider, model, format!("{provider}/{model}"));
                    listed.default = policy.is_default(provider, model);
                    listed
                })
                .collect();
        }

        let mut listed = Vec::new();
        for (id, model) in self.inner.router.list_models().await {
            let provider = match self.inner.router.resolve(&id).await {
                Ok(resolved) => resolved.provider_name,
                Err(_) => id.split_once('/').map(|(p, _)| p.to_owned()).unwrap_or_default(),
            };
            listed.push(self.listed_model(context, &provider, &model, id));
        }
        listed
    }

    /// One listing entry for `provider`/`model`, listed under `id`
    fn listed_model(&self, context: Option<&RequestContext>, provider: &str, model: &str, id: String) -> ListedModel {
        let profile = self.inner.model_registry.find(provider, model);
        let billed = context
            .and_then(|ctx| ctx.billing_identity.as_ref())
            .filter(|identity| identity.mode == synapse_core::BillingMode::Managed);
        let credits_per_mtok = profile.zip(billed).map(|(profile, identity)| {
            let margin = self
                .inner
                .margins
                .resolve(Some(&identity.app_id), identity.plan.as_deref(), provider);
            CreditsPerMtok {
                input: credits(profile.input_per_mtok * margin),
                output: credits(profile.output_per_mtok * margin),
            }
        });
        ListedModel {
            id,
            display_name: profile
                .and_then(|p| p.display_name.clone())
                .unwrap_or_else(|| crate::policy::derived_display_name(model)),
            default: false,
            context_window: profile.map(|p| p.context_window).filter(|window| *window > 0),
            credits_per_mtok,
        }
    }

    /// The model policy of the product a request bills against, if any
    fn product_policy(&self, context: &RequestContext) -> Option<&ProductModelPolicy> {
        self.inner.product_policies.for_context(context)
    }

    /// Whether the request's product may be served `provider_name`/`model_id`
    fn allowed_for(&self, context: &RequestContext, provider_name: &str, model_id: &str) -> bool {
        self.product_policy(context)
            .is_none_or(|policy| policy.allows(provider_name, model_id))
    }

    /// Resolve the product's default model, for `auto` and an unentitled
    /// routing class
    fn resolve_policy_default(
        &self,
        policy: &ProductModelPolicy,
    ) -> Result<(String, String, Arc<dyn Provider>, bool), LlmError> {
        let (provider_name, model_id) = policy.default_model();
        let provider = self
            .inner
            .providers
            .get(provider_name)
            .ok_or_else(|| LlmError::ProviderNotFound {
                provider: provider_name.to_owned(),
            })?;
        // Served like an explicitly selected model: never failed over or
        // cascaded to a model the product did not choose
        Ok((
            provider_name.to_owned(),
            model_id.to_owned(),
            Arc::clone(provider),
            true,
        ))
    }

    /// Hold a free account to its free model and resolve the request's
    /// provider, unless the request was already through both (a passthrough
    /// attempt that fell through to translation)
    async fn resolve_for(
        &self,
        #[cfg_attr(not(feature = "billing"), allow(unused_mut))] request: &mut CompletionRequest,
        context: &RequestContext,
    ) -> Result<(String, String, Arc<dyn Provider>, bool), LlmError> {
        if let Some(pre) = context.parts.extensions.get::<crate::passthrough::PreResolved>() {
            return Ok((
                pre.provider_name.clone(),
                pre.model_id.clone(),
                Arc::clone(&pre.provider),
                pre.explicit_provider,
            ));
        }

        // A card-verified free account is served the product's free model
        #[cfg(feature = "billing")]
        self.hold_free_allowance_to_free_model(request, context).await;

        self.resolve_provider(&request.model, request, context).await
    }

    /// Resolve a model name and get the corresponding provider
    ///
    /// Handles both normal model names and virtual routing classes
    /// ("auto", "fast", "best", "cheap") when smart routing is enabled.
    pub(crate) async fn resolve_provider(
        &self,
        model: &str,
        request: &CompletionRequest,
        context: &RequestContext,
    ) -> Result<(String, String, Arc<dyn Provider>, bool), LlmError> {
        // A model its provider has retired is refused with its replacement,
        // before any hold or provider call
        if let Some(retired) = synapse_core::lifecycle::retired(model) {
            return Err(LlmError::InvalidRequest(retired.message()));
        }

        let policy = self.product_policy(context);

        // Check for virtual routing classes, gated on smart_routing entitlement
        if ROUTING_CLASSES.contains(&model) {
            if self.inner.routing_config.enabled && self.check_smart_routing_entitlement(context).await {
                match policy {
                    None => {
                        let (pn, mi, p) = self.resolve_via_routing(model, request, None, context)?;
                        return Ok((pn, mi, p, false));
                    }
                    // A product routes only among its own models, and falls
                    // back to its default when none fits the request
                    Some(policy) => match self.resolve_via_routing(model, request, Some(policy), context) {
                        Ok((pn, mi, p)) => return Ok((pn, mi, p, false)),
                        Err(e) => {
                            tracing::info!(error = %e, "no product model fits smart routing, using the product default");
                        }
                    },
                }
            }
            // A product's virtual model resolves to its default
            if let Some(policy) = policy {
                return self.resolve_policy_default(policy);
            }
            tracing::debug!("smart routing not entitled, falling back to requested model");
        }

        let resolved = match self.inner.router.resolve(model).await {
            Ok(resolved) => resolved,
            // A product key sees only its own models, so an unknown model is
            // simply one it may not use
            Err(LlmError::ModelNotFound { .. } | LlmError::ProviderNotFound { .. }) if policy.is_some() => {
                return Err(LlmError::ModelNotAllowed {
                    model: model.to_owned(),
                });
            }
            Err(e) => return Err(e),
        };
        if policy.is_some_and(|policy| !policy.allows(&resolved.provider_name, &resolved.model_id)) {
            return Err(LlmError::ModelNotAllowed {
                model: model.to_owned(),
            });
        }
        let provider = self
            .inner
            .providers
            .get(&resolved.provider_name)
            .ok_or_else(|| LlmError::ProviderNotFound {
                provider: resolved.provider_name.clone(),
            })?;
        Ok((
            resolved.provider_name.clone(),
            resolved.model_id,
            Arc::clone(provider),
            resolved.explicit_provider,
        ))
    }

    /// Resolve a virtual model name via the smart routing system
    ///
    /// With a product `policy`, routing chooses only among the product's
    /// models: configured threshold or cascade models outside it are ignored
    fn resolve_via_routing(
        &self,
        routing_class: &str,
        request: &CompletionRequest,
        policy: Option<&ProductModelPolicy>,
        context: &RequestContext,
    ) -> Result<(String, String, Arc<dyn Provider>), LlmError> {
        use crate::types::message::{Content, ContentPart, Role};

        // Convert internal messages to JSON values for analysis
        let messages: Vec<serde_json::Value> = request
            .messages
            .iter()
            .map(|m| {
                serde_json::json!({
                    "role": serde_json::to_value(&m.role).unwrap_or_default(),
                    "content": m.content.as_text()
                })
            })
            .collect();

        let has_tools = request.tools.as_ref().is_some_and(|t| !t.is_empty());

        // Extract conversation signals
        let message_count = request.messages.len();

        let has_system_prompt = request.messages.iter().any(|m| m.role == Role::System);

        let has_images = request.messages.iter().any(|m| {
            matches!(&m.content, Content::Parts(parts) if parts.iter().any(|p| matches!(p, ContentPart::Image { .. })))
        });

        let tool_call_turns = request
            .messages
            .iter()
            .filter(|m| m.role == Role::Assistant && m.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty()))
            .count();

        let user_message_count = request.messages.iter().filter(|m| m.role == Role::User).count();
        let is_multi_turn = user_message_count > 1;

        // Apply routing class overrides
        let mut config = self.map_routing_class(routing_class);
        let restricted;
        let (registry, strategies) = match policy {
            None => (&self.inner.model_registry, &self.inner.strategy_registry),
            Some(policy) => {
                restrict_routing_config(&mut config, policy);
                restricted = self
                    .inner
                    .model_registry
                    .restricted(|profile| policy.allows(&profile.provider, &profile.model));
                let strategies = context
                    .billing_identity
                    .as_ref()
                    .and_then(|identity| self.inner.product_strategies.get(&identity.app_id))
                    .ok_or_else(|| LlmError::InvalidRequest("no routing strategies for this product".to_owned()))?;
                (&restricted, strategies)
            }
        };

        let input = synapse_routing::AnalysisInput {
            messages: &messages,
            has_tools,
            has_images,
            message_count,
            has_system_prompt,
            tool_call_turns,
            is_multi_turn,
        };

        let decision = synapse_routing::route_with_strategy_registry(
            &input,
            registry,
            &config,
            strategies,
            Some(&self.inner.feedback),
        )
        .map_err(|e| LlmError::InvalidRequest(format!("routing failed: {e}")))?;

        if policy.is_some_and(|policy| !policy.allows(&decision.provider, &decision.model)) {
            return Err(LlmError::ModelNotAllowed {
                model: format!("{}/{}", decision.provider, decision.model),
            });
        }

        let provider = self
            .inner
            .providers
            .get(&decision.provider)
            .ok_or_else(|| LlmError::ProviderNotFound {
                provider: decision.provider.clone(),
            })?;

        tracing::info!(
            routing_class,
            provider = %decision.provider,
            model = %decision.model,
            reason = ?decision.reason,
            "smart routing resolved virtual model"
        );

        Ok((decision.provider, decision.model, Arc::clone(provider)))
    }

    /// Map a routing class name to an appropriate routing config
    fn map_routing_class(&self, class: &str) -> RoutingConfig {
        let mut config = self.inner.routing_config.clone();

        match class {
            "fast" | "cheap" => {
                // Force cost strategy for cheap/fast
                config.strategy = synapse_config::RoutingStrategy::Cost;
            }
            "best" => {
                // Force threshold strategy biased toward high quality
                config.strategy = synapse_config::RoutingStrategy::Threshold;
                config.threshold.quality_floor = 0.9;
            }
            // "auto" uses whatever strategy is configured
            _ => {}
        }

        config
    }

    /// Check whether the current user is entitled to smart routing
    ///
    /// Returns `true` when billing is disabled (no entitlement gate) or
    /// when the Aether `smart_routing` entitlement grants access.
    /// Falls back to `false` on errors or missing identity.
    async fn check_smart_routing_entitlement(&self, context: &RequestContext) -> bool {
        #[cfg(feature = "billing")]
        {
            let Some(ref client) = self.inner.billing_client else {
                // No billing client configured, no entitlement gate
                return true;
            };
            let Some(ref identity) = context.billing_identity else {
                // No billing identity, allow routing (auth middleware
                // already permitted the request)
                return true;
            };

            match client
                .check_entitlement(
                    &identity.app_id,
                    &identity.entity_type,
                    &identity.entity_id,
                    "smart_routing",
                )
                .await
            {
                Ok(resp) => resp.has_access,
                Err(e) => {
                    tracing::warn!(error = %e, "failed to check smart_routing entitlement, denying");
                    false
                }
            }
        }

        #[cfg(not(feature = "billing"))]
        {
            let _ = context;
            true
        }
    }

    /// Execute a non-streaming completion without failover
    ///
    /// Used when the user explicitly selected a provider/model; errors
    /// surface directly instead of silently routing to a different model
    pub(crate) async fn complete_direct(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        provider: &Arc<dyn Provider>,
    ) -> Result<(Served, CompletionResponse), LlmError> {
        let mut req = request.clone();
        model_id.clone_into(&mut req.model);

        let start = Instant::now();
        match provider.complete(&req, context).await {
            Ok(response) => {
                self.inner.health.record_success(provider_name);
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: true,
                    input_tokens: response.usage.as_ref().map(|u| u.prompt_tokens),
                    output_tokens: response.usage.as_ref().map(|u| u.completion_tokens),
                });
                Ok((Served::new(provider_name, model_id), response))
            }
            Err(e) => {
                self.inner.health.record_failure(provider_name);
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: false,
                    input_tokens: None,
                    output_tokens: None,
                });
                tracing::warn!(
                    provider = provider_name,
                    model = model_id,
                    error = %e,
                    "explicit provider failed, not failing over"
                );
                Err(e)
            }
        }
    }

    /// Execute a streaming completion without failover
    ///
    /// Used when the user explicitly selected a provider/model
    pub(crate) async fn complete_stream_direct(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        provider: &Arc<dyn Provider>,
    ) -> Result<(Served, EventStream), LlmError> {
        let mut req = request.clone();
        model_id.clone_into(&mut req.model);

        let start = Instant::now();
        match provider.complete_stream(&req, context).await {
            Ok(stream) => {
                self.inner.health.record_success(provider_name);
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: true,
                    input_tokens: None,
                    output_tokens: None,
                });
                Ok((Served::new(provider_name, model_id), stream))
            }
            Err(e) => {
                self.inner.health.record_failure(provider_name);
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: false,
                    input_tokens: None,
                    output_tokens: None,
                });
                tracing::warn!(
                    provider = provider_name,
                    model = model_id,
                    error = %e,
                    "explicit provider streaming failed, not failing over"
                );
                Err(e)
            }
        }
    }

    /// Execute a non-streaming completion with failover support
    #[allow(clippy::cognitive_complexity)]
    pub(crate) async fn complete_with_failover(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        provider: &Arc<dyn Provider>,
    ) -> Result<(Served, CompletionResponse), LlmError> {
        // Try primary provider
        let mut req = request.clone();
        model_id.clone_into(&mut req.model);

        let start = Instant::now();
        match provider.complete(&req, context).await {
            Ok(response) => {
                self.inner.health.record_success(provider_name);
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: true,
                    input_tokens: response.usage.as_ref().map(|u| u.prompt_tokens),
                    output_tokens: response.usage.as_ref().map(|u| u.completion_tokens),
                });
                Ok((Served::new(provider_name, model_id), response))
            }
            Err(e) => {
                self.inner.health.record_failure(provider_name);
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: false,
                    input_tokens: None,
                    output_tokens: None,
                });

                if !self.inner.failover.enabled || !e.is_retryable() {
                    return Err(e);
                }

                tracing::warn!(
                    provider = provider_name,
                    model = model_id,
                    error = %e,
                    "primary provider failed, attempting failover"
                );

                let mut last_error = e;

                for (alt_provider, alt_model) in self.failover_alternatives(context, provider_name, model_id) {
                    if !self.inner.health.is_available(&alt_provider) {
                        tracing::debug!(
                            provider = %alt_provider,
                            "skipping unhealthy provider"
                        );
                        continue;
                    }

                    if !self.can_bill(context, &alt_provider, &alt_model) {
                        tracing::debug!(
                            provider = %alt_provider,
                            model = %alt_model,
                            "skipping unpriced alternative for a managed request"
                        );
                        continue;
                    }

                    let Some(alt_provider_impl) = self.inner.providers.get(&alt_provider) else {
                        continue;
                    };

                    let alt_context = match self.context_for_provider(context, &alt_provider) {
                        Ok(keyed) => keyed,
                        Err(e) => {
                            tracing::debug!(
                                provider = %alt_provider,
                                error = %e,
                                "skipping alternative provider without a usable key"
                            );
                            continue;
                        }
                    };

                    tracing::warn!(
                        from_provider = provider_name,
                        to_provider = %alt_provider,
                        to_model = %alt_model,
                        "failing over to alternative provider"
                    );

                    let mut alt_req = request.clone();
                    alt_req.model.clone_from(&alt_model);

                    match alt_provider_impl.complete(&alt_req, &alt_context).await {
                        Ok(response) => {
                            self.inner.health.record_success(&alt_provider);
                            return Ok((Served::new(&alt_provider, &alt_model), response));
                        }
                        Err(e) => {
                            self.inner.health.record_failure(&alt_provider);
                            tracing::warn!(
                                provider = %alt_provider,
                                error = %e,
                                "failover provider also failed"
                            );
                            last_error = e;
                        }
                    }
                }

                Err(last_error)
            }
        }
    }

    /// Execute a streaming completion with failover support
    ///
    /// Failover is only possible before streaming starts. If the initial
    /// `complete_stream()` call returns an error, alternatives are tried.
    pub(crate) async fn complete_stream_with_failover(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        provider: &Arc<dyn Provider>,
    ) -> Result<(Served, EventStream), LlmError> {
        self.complete_stream_with_failover_excluding(request, context, provider_name, model_id, provider, None)
            .await
    }

    /// Streaming failover that never fails over to `exclude`
    ///
    /// A cascade escalation must not fall back to the model whose answer it
    /// just rejected, which would pay for the same cheap answer twice
    async fn complete_stream_with_failover_excluding(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        provider: &Arc<dyn Provider>,
        exclude: Option<&Served>,
    ) -> Result<(Served, EventStream), LlmError> {
        // Try primary provider
        let mut req = request.clone();
        model_id.clone_into(&mut req.model);

        let start = Instant::now();
        match provider.complete_stream(&req, context).await {
            Ok(stream) => {
                self.inner.health.record_success(provider_name);
                // Record success feedback for stream initiation
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: true,
                    input_tokens: None,
                    output_tokens: None,
                });
                Ok((Served::new(provider_name, model_id), stream))
            }
            Err(e) => {
                self.inner.health.record_failure(provider_name);
                self.inner.feedback.record(&RequestFeedback {
                    provider: provider_name.to_owned(),
                    model: model_id.to_owned(),
                    latency: start.elapsed(),
                    success: false,
                    input_tokens: None,
                    output_tokens: None,
                });

                if !self.inner.failover.enabled || !e.is_retryable() {
                    return Err(e);
                }

                tracing::warn!(
                    provider = provider_name,
                    model = model_id,
                    error = %e,
                    "primary provider streaming failed, attempting failover"
                );

                let mut last_error = e;

                for (alt_provider, alt_model) in self.failover_alternatives(context, provider_name, model_id) {
                    if exclude.is_some_and(|ex| ex.provider == alt_provider && ex.model == alt_model)
                        || !self.inner.health.is_available(&alt_provider)
                        || !self.can_bill(context, &alt_provider, &alt_model)
                    {
                        continue;
                    }

                    let Some(alt_provider_impl) = self.inner.providers.get(&alt_provider) else {
                        continue;
                    };

                    let alt_context = match self.context_for_provider(context, &alt_provider) {
                        Ok(keyed) => keyed,
                        Err(e) => {
                            tracing::debug!(
                                provider = %alt_provider,
                                error = %e,
                                "skipping alternative provider without a usable key"
                            );
                            continue;
                        }
                    };

                    tracing::warn!(
                        from_provider = provider_name,
                        to_provider = %alt_provider,
                        to_model = %alt_model,
                        "failing over streaming to alternative provider"
                    );

                    let mut alt_req = request.clone();
                    alt_req.model.clone_from(&alt_model);

                    match alt_provider_impl.complete_stream(&alt_req, &alt_context).await {
                        Ok(stream) => {
                            self.inner.health.record_success(&alt_provider);
                            return Ok((Served::new(&alt_provider, &alt_model), stream));
                        }
                        Err(e) => {
                            self.inner.health.record_failure(&alt_provider);
                            last_error = e;
                        }
                    }
                }

                Err(last_error)
            }
        }
    }

    /// Execute a streaming cascade: buffer initial model's response, evaluate
    /// confidence, then either replay the buffer or re-request with the
    /// escalation model
    ///
    /// On escalation the initial attempt's usage is returned as `Discarded`
    /// so the caller bills it; the returned stream carries only the usage of
    /// the attempt that served the request
    #[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
    pub(crate) async fn complete_stream_with_cascade(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        provider: &Arc<dyn Provider>,
        cascade_config: &synapse_config::CascadeConfig,
    ) -> Result<(Served, EventStream, Option<Discarded>), LlmError> {
        // Get the escalation model from the routing decision's alternatives
        let escalation = self.resolve_escalation_model(cascade_config)?;

        // Stream from the initial (cheap) model
        let (initial, mut stream) = self
            .complete_stream_with_failover(request, context, provider_name, model_id, provider)
            .await?;

        // Buffer stream events, collecting text content
        let mut buffered_events: Vec<StreamEvent> = Vec::new();
        let mut buffered_text = String::new();
        let mut buffer_bytes: usize = 0;
        let mut committed = false;
        // What the initial attempt has used, billed if it is thrown away
        let mut tally = crate::meter::UsageTally::new(crate::estimate::estimated_input_tokens(&request.messages));

        let timeout = tokio::time::Duration::from_secs(cascade_config.buffer_timeout_secs);
        let deadline = tokio::time::Instant::now() + timeout;

        loop {
            let next = tokio::time::timeout_at(deadline, stream.next()).await;

            match next {
                // Timeout fired, commit to initial model
                Err(_elapsed) => {
                    tracing::debug!(
                        model = %initial.model,
                        buffered_bytes = buffer_bytes,
                        "cascade buffer timeout, committing to initial model"
                    );
                    committed = true;
                    break;
                }
                // Stream ended
                Ok(None) => break,
                // Stream error, propagate. Nothing buffered reached the
                // client, so only usage the provider reported is billed
                Ok(Some(Err(e))) => {
                    let usage = tally.billable_after_failure(false);
                    if usage.prompt_tokens > 0 || usage.completion_tokens > 0 {
                        self.record_served_usage(context, &initial.provider, &initial.model, &usage);
                    }
                    return Err(e);
                }
                // Stream event
                Ok(Some(Ok(event))) => {
                    tally.observe(&event);

                    // Track buffer size
                    if let StreamEvent::Delta(ref delta) = event
                        && let Some(ref content) = delta.content
                    {
                        buffer_bytes += content.len();
                        buffered_text.push_str(content);
                    }

                    buffered_events.push(event.clone());

                    // If buffer limit exceeded, commit
                    if buffer_bytes >= cascade_config.max_buffer_bytes {
                        tracing::debug!(
                            model = %initial.model,
                            buffered_bytes = buffer_bytes,
                            "cascade buffer limit exceeded, committing to initial model"
                        );
                        committed = true;
                        break;
                    }

                    // Done event means stream completed
                    if matches!(event, StreamEvent::Done) {
                        break;
                    }
                }
            }
        }

        // If committed early (buffer limit or timeout), replay buffer + remaining stream
        if committed {
            return Ok((initial, Box::pin(replay(buffered_events).chain(stream)), None));
        }

        // Estimate input tokens for confidence check
        let query_tokens: usize = request.messages.iter().map(|m| m.content.as_text().len() / 4).sum();

        // Evaluate confidence on buffered response
        let is_confident = synapse_routing::strategy::cascade::evaluate_buffered_response(
            &buffered_text,
            query_tokens,
            cascade_config.confidence_threshold,
        );

        if is_confident {
            tracing::debug!(
                model = %initial.model,
                "cascade: initial model response is confident, replaying buffer"
            );
            return Ok((initial, Box::pin(replay(buffered_events)), None));
        }

        // Not confident, escalate to stronger model
        tracing::info!(
            initial_model = %initial.model,
            escalation_provider = %escalation.0,
            escalation_model = %escalation.1,
            "cascade: escalating to stronger model"
        );

        let (esc_provider_name, esc_model_id) = &escalation;

        // A managed request is never escalated to a model it cannot be billed
        // for, nor a product key to a model outside its product's policy
        if !self.can_bill(context, esc_provider_name, esc_model_id)
            || !self.allowed_for(context, esc_provider_name, esc_model_id)
        {
            tracing::info!(
                escalation_provider = %esc_provider_name,
                escalation_model = %esc_model_id,
                "cascade: escalation model is unpriced for a managed request, replaying buffer"
            );
            return Ok((initial, Box::pin(replay(buffered_events)), None));
        }

        let esc_provider = self
            .inner
            .providers
            .get(esc_provider_name)
            .ok_or_else(|| LlmError::ProviderNotFound {
                provider: esc_provider_name.clone(),
            })?;

        // The escalation provider needs its own key; without a usable one,
        // keep the initial model's response rather than send it another key
        let esc_context = match self.context_for_provider(context, esc_provider_name) {
            Ok(keyed) => keyed,
            Err(e) => {
                tracing::info!(
                    escalation_provider = %esc_provider_name,
                    error = %e,
                    "cascade: no usable key for the escalation provider, replaying buffer"
                );
                return Ok((initial, Box::pin(replay(buffered_events)), None));
            }
        };

        match self
            .complete_stream_with_failover_excluding(
                request,
                &esc_context,
                esc_provider_name,
                esc_model_id,
                esc_provider,
                Some(&initial),
            )
            .await
        {
            // The discarded attempt is billed on its reported usage, or on
            // what it streamed when its provider reported none
            Ok((escalated, stream)) => {
                let discarded = Discarded {
                    served: initial.clone(),
                    usage: tally.billable(),
                };
                Ok((escalated, stream, Some(discarded)))
            }
            // The initial answer is complete and already paid for, so a failed
            // escalation serves it rather than surface an error
            Err(e) => {
                tracing::warn!(
                    escalation_provider = %esc_provider_name,
                    error = %e,
                    "cascade: escalation failed, replaying buffer"
                );
                Ok((initial, Box::pin(replay(buffered_events)), None))
            }
        }
    }

    /// Resolve the escalation model for cascade routing
    fn resolve_escalation_model(
        &self,
        cascade_config: &synapse_config::CascadeConfig,
    ) -> Result<(String, String), LlmError> {
        if let Some(ref configured) = cascade_config.escalation_model {
            let (provider, model) = configured
                .split_once('/')
                .ok_or_else(|| LlmError::InvalidRequest("invalid escalation model format".to_owned()))?;
            return Ok((provider.to_owned(), model.to_owned()));
        }

        // Default to best quality model in registry
        let best = self
            .inner
            .model_registry
            .best_quality()
            .ok_or_else(|| LlmError::InvalidRequest("no escalation model available".to_owned()))?;
        Ok((best.provider.clone(), best.model.clone()))
    }

    /// Resolve the upstream key for a request to `provider_name` based on
    /// billing mode, overwriting any key resolved for another provider
    ///
    /// - BYOK: the caller's own key for the provider. A BYOK request is not
    ///   metered, so it must never fall back to the configured key
    /// - Managed: the managed key for the provider, or `None` (the provider's
    ///   configured key) when none is set
    /// - No billing identity: `None`, so the provider uses its configured key
    ///
    /// # Errors
    ///
    /// Returns `LlmError::InvalidRequest` when a BYOK caller has no key
    /// registered for the provider, or the provider cannot carry a caller key
    pub(crate) fn resolve_api_key_for_request(
        &self,
        context: &mut RequestContext,
        provider_name: &str,
    ) -> Result<(), LlmError> {
        use synapse_core::BillingMode;

        context.api_key = match context.billing_identity.as_ref().map(|identity| &identity.mode) {
            None => None,
            Some(BillingMode::Byok) => {
                if self
                    .inner
                    .providers
                    .get(provider_name)
                    .is_some_and(|provider| !provider.accepts_request_api_key())
                {
                    return Err(LlmError::InvalidRequest(format!(
                        "provider '{provider_name}' does not support BYOK keys. Use a managed-mode API key"
                    )));
                }
                let key = synapse_core::byok_provider_key(
                    context.billing_identity.as_ref(),
                    &context.provider_keys,
                    provider_name,
                )
                .map_err(|e| LlmError::InvalidRequest(e.to_string()))?;
                key.cloned()
            }
            Some(BillingMode::Managed) => self.inner.managed_keys.get(provider_name).cloned(),
        };

        Ok(())
    }

    /// A copy of `context` keyed for `provider_name`
    ///
    /// Failover and cascade escalation reach providers other than the one the
    /// request was keyed for, so each attempt is keyed again: a key is only
    /// ever sent to the provider it belongs to
    fn context_for_provider(&self, context: &RequestContext, provider_name: &str) -> Result<RequestContext, LlmError> {
        let mut keyed = context.clone();
        self.resolve_api_key_for_request(&mut keyed, provider_name)?;
        Ok(keyed)
    }

    /// The alternatives failover may try once `provider_name`/`model_id`
    /// fails, in order (`max_attempts` includes the primary)
    ///
    /// A product-scoped key never fails over to a model outside its product's
    /// policy
    fn failover_alternatives(
        &self,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
    ) -> Vec<(String, String)> {
        if !self.inner.failover.enabled {
            return Vec::new();
        }
        let remaining = self.inner.failover.max_attempts.saturating_sub(1);
        ModelRouter::find_equivalents(provider_name, model_id, &self.inner.failover.equivalence_groups)
            .into_iter()
            .filter(|(provider, model)| self.allowed_for(context, provider, model))
            .take(remaining)
            .collect()
    }

    /// The billed attempts a request may make, each with every provider/model
    /// pair that may serve it
    ///
    /// The first stage is the resolved pair followed by the failover
    /// alternatives it can reach. A cascade adds a second stage, the
    /// escalation model and its alternatives, since an escalated request
    /// bills both its discarded first attempt and the escalation
    #[cfg(feature = "billing")]
    fn serving_candidates(
        &self,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        explicit_provider: bool,
        cascade: bool,
    ) -> Vec<Vec<(String, String)>> {
        let mut initial = vec![(provider_name.to_owned(), model_id.to_owned())];
        if explicit_provider {
            return vec![initial];
        }
        initial.extend(self.failover_alternatives(context, provider_name, model_id));
        let mut stages = vec![initial];
        if cascade
            && let Ok((esc_provider, esc_model)) = self.resolve_escalation_model(&self.inner.routing_config.cascade)
            && self.allowed_for(context, &esc_provider, &esc_model)
        {
            let mut escalation = vec![(esc_provider.clone(), esc_model.clone())];
            escalation.extend(self.failover_alternatives(context, &esc_provider, &esc_model));
            stages.push(escalation);
        }
        stages
    }

    /// Whether a request served by `provider_name`/`model_id` can be billed
    ///
    /// Always for an unmetered request. A managed request served by a model
    /// with no price profile would bill nothing, so failover and escalation
    /// never route a managed request to one
    #[cfg_attr(not(feature = "billing"), allow(clippy::unused_self, clippy::missing_const_for_fn))]
    fn can_bill(&self, context: &RequestContext, provider_name: &str, model_id: &str) -> bool {
        #[cfg(feature = "billing")]
        {
            let managed = context
                .billing_identity
                .as_ref()
                .is_some_and(|identity| identity.mode == synapse_core::BillingMode::Managed);
            !managed || self.inner.model_registry.find(provider_name, model_id).is_some()
        }

        #[cfg(not(feature = "billing"))]
        {
            let _ = (context, provider_name, model_id);
            true
        }
    }

    /// Check if the current routing strategy is cascade
    pub(crate) fn is_cascade_strategy(&self, model: &str) -> bool {
        if !self.inner.routing_config.enabled || !ROUTING_CLASSES.contains(&model) {
            return false;
        }
        let config = self.map_routing_class(model);
        matches!(config.strategy, synapse_config::RoutingStrategy::Cascade)
    }
}

/// A model as `GET /v1/models` lists it for a caller
#[derive(Debug, Clone, PartialEq)]
pub struct ListedModel {
    /// Id to send as the request's `model`
    pub id: String,
    /// Human-readable name for model pickers
    pub display_name: String,
    /// Whether this is the caller's default model (what `auto` resolves to)
    pub default: bool,
    /// Context window in tokens, when known
    pub context_window: Option<u32>,
    /// Retail price for the caller, when the caller is billed for the model
    pub credits_per_mtok: Option<CreditsPerMtok>,
}

/// Retail price in credits ($0.01 each) per million tokens, margin included
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreditsPerMtok {
    /// Credits per million input tokens
    pub input: f64,
    /// Credits per million output tokens
    pub output: f64,
}

/// Credits for a US dollar amount, to four decimal places
fn credits(usd: f64) -> f64 {
    (usd * 100.0 * 10_000.0).round() / 10_000.0
}

/// Drop configured routing models a product may not use, so the strategy
/// chooses among the product's own models instead
fn restrict_routing_config(config: &mut RoutingConfig, policy: &ProductModelPolicy) {
    let allowed = |id: &Option<String>| {
        id.as_deref()
            .and_then(|id| id.split_once('/'))
            .is_some_and(|(provider, model)| policy.allows(provider, model))
    };
    // The threshold strategy uses its two models as a pair
    if !(allowed(&config.threshold.low_complexity_model) && allowed(&config.threshold.high_complexity_model)) {
        config.threshold.low_complexity_model = None;
        config.threshold.high_complexity_model = None;
    }
    if !allowed(&config.cascade.initial_model) {
        config.cascade.initial_model = None;
    }
    if !allowed(&config.cascade.escalation_model) {
        config.cascade.escalation_model = None;
    }
}

/// Replay buffered stream events
fn replay(events: Vec<StreamEvent>) -> impl Stream<Item = Result<StreamEvent, LlmError>> + Send {
    futures_util::stream::iter(events.into_iter().map(Ok))
}

/// The tenant a cached response belongs to
///
/// The billing identity (product, entity, managed vs BYOK) plus the API key
/// that made the request, falling back to the resolved key's owner, then the
/// client identity when billing is off. `None` when the request carries no
/// identity at all, so it is never cached
#[cfg(feature = "cache")]
fn cache_scope(context: &RequestContext) -> Option<synapse_cache::CacheScope> {
    use synapse_cache::{CacheBillingMode, CacheScope};

    let resolved = synapse_auth::resolved_key(&context.parts.extensions);
    let principal = resolved.map(|r| format!("{}:{}", r.user_id, r.api_key_id));

    if let Some(identity) = context.billing_identity.as_ref() {
        let mode = match identity.mode {
            synapse_core::BillingMode::Managed => CacheBillingMode::Managed,
            synapse_core::BillingMode::Byok => CacheBillingMode::Byok,
        };
        return CacheScope::new(
            identity.app_id.as_str(),
            identity.entity_type.as_str(),
            identity.entity_id.as_str(),
            mode,
            principal,
        );
    }

    if let Some(resolved) = resolved {
        let mode = match resolved.mode {
            synapse_auth::KeyMode::Byok => CacheBillingMode::Byok,
            synapse_auth::KeyMode::Managed | synapse_auth::KeyMode::Manual => CacheBillingMode::Managed,
        };
        return CacheScope::new(
            resolved.app_id.clone().unwrap_or_default(),
            "user",
            resolved.user_id.as_str(),
            mode,
            principal,
        );
    }

    let client = context.client_identity.as_ref()?;
    CacheScope::new(
        "",
        "client",
        client.client_id.as_str(),
        CacheBillingMode::Unbilled,
        None,
    )
}

/// What the provider charged for one attempt: its tokens (cache reads and
/// writes at their own rates) and its priced tool uses
#[cfg(feature = "billing")]
fn upstream_cost(profile: &synapse_routing::ModelProfile, usage: &Usage, web_search_usd: Option<f64>) -> f64 {
    let tokens = profile.estimate_cost_with_cache(
        usage.prompt_tokens as usize,
        usage.completion_tokens as usize,
        usage.cache(),
    );
    f64::from(usage.web_search_requests).mul_add(web_search_usd.unwrap_or(0.0), tokens)
}

/// What one served attempt cost the caller: the retail charge (rounded up to
/// the ledger precision, exactly as it is deducted) and the upstream cost
#[cfg(feature = "billing")]
fn attempt_cost(
    registry: &ModelRegistry,
    margins: &MarginPolicy,
    context: &RequestContext,
    provider_name: &str,
    model_id: &str,
    usage: &Usage,
    web_search_usd: Option<f64>,
) -> Option<RequestCost> {
    let identity = context.billing_identity.as_ref()?;
    if identity.mode != synapse_core::BillingMode::Managed {
        return Some(RequestCost::default());
    }
    let profile = registry.find(provider_name, model_id)?;
    let upstream = upstream_cost(profile, usage, web_search_usd);
    let margin = margins.resolve(Some(&identity.app_id), identity.plan.as_deref(), provider_name);
    Some(RequestCost::new(
        synapse_billing::round_up_to_ledger_precision(upstream * margin),
        upstream,
    ))
}

/// Output limit set on a managed request that names none
///
/// Matches the free-tier per-request output cap and the limit Anthropic
/// requests already default to. The entitlement middleware sets the caller's
/// tier limit on the request body first, so this applies only when no tier
/// limit was resolved (a request outside the gateway's HTTP middleware)
#[cfg(feature = "billing")]
pub(crate) const DEFAULT_MANAGED_MAX_TOKENS: u32 = 4096;

/// Bound a managed request's output so its spend check estimates on a real
/// limit: without one, an `OpenAI`-format request's output was bounded only
/// by the model while the check assumed 1024 tokens
#[cfg(feature = "billing")]
pub(crate) fn bound_managed_output(request: &mut CompletionRequest, context: &RequestContext) {
    let managed = context
        .billing_identity
        .as_ref()
        .is_some_and(|identity| identity.mode == synapse_core::BillingMode::Managed);
    if managed {
        request.params.max_tokens.get_or_insert(DEFAULT_MANAGED_MAX_TOKENS);
    }
}

/// Price a managed request on the model that will actually serve it
///
/// `model_id` is the resolved, bare model id the registry is keyed by, never
/// the raw request id (`anthropic/...` or a virtual model like `auto`), which
/// never matches and used to price every such request at $0. A model with no
/// price profile is refused: serving it on Omni's key would bill nothing
#[cfg(feature = "billing")]
fn managed_cost(
    registry: &ModelRegistry,
    provider_name: &str,
    model_id: &str,
    input_tokens: usize,
    output_tokens: usize,
    margin: f64,
) -> Result<f64, LlmError> {
    registry
        .find(provider_name, model_id)
        .map(|profile| profile.estimate_cost(input_tokens, output_tokens) * margin)
        .ok_or_else(|| LlmError::ModelNotPriced {
            model: format!("{provider_name}/{model_id}"),
        })
}

/// Estimate the cost of a request based on input tokens
///
/// Returns `Ok(None)` if the user is not in managed billing mode, and an
/// error if a managed request names a model the gateway cannot price
#[cfg(feature = "billing")]
impl LlmState {
    fn estimate_request_cost(
        &self,
        context: &RequestContext,
        stages: &[Vec<(String, String)>],
        request: &CompletionRequest,
        extra_upstream_usd: f64,
    ) -> Result<Option<(f64, Served)>, LlmError> {
        let Some(identity) = context.billing_identity.as_ref() else {
            return Ok(None);
        };
        if identity.mode != synapse_core::BillingMode::Managed {
            return Ok(None);
        }

        // Estimate input tokens from message content, images included (a
        // vision request's image tokens are billed like any other input)
        let estimated_input = crate::estimate::estimated_input_tokens(&request.messages);

        // Estimate output tokens on the request's output limit, which every
        // managed request carries (see `bound_managed_output`)
        let estimated_output = request.params.max_tokens.unwrap_or(DEFAULT_MANAGED_MAX_TOKENS) as usize;

        let cost = |provider_name: &str, model_id: &str| {
            let margin = self
                .inner
                .margins
                .resolve(Some(&identity.app_id), identity.plan.as_deref(), provider_name);
            managed_cost(
                &self.inner.model_registry,
                provider_name,
                model_id,
                estimated_input,
                estimated_output,
                margin,
            )
        };

        // The resolved model must be priced. An unpriced alternative or
        // escalation is never served to a managed request (see `can_bill`),
        // so it is left out
        let Some(((provider_name, model_id), alternatives)) = stages.first().and_then(|stage| stage.split_first())
        else {
            return Ok(None);
        };
        // The first attempt is reserved at its most expensive candidate,
        // which is what an attempt its own model cannot price is charged at
        let primary = cost(provider_name, model_id)?;
        let (first_attempt, basis) = alternatives
            .iter()
            .filter_map(|(provider_name, model_id)| {
                cost(provider_name, model_id)
                    .ok()
                    .map(|cost| (cost, (provider_name, model_id)))
            })
            .fold((primary, (provider_name, model_id)), |best, next| {
                if next.0 > best.0 { next } else { best }
            });

        // Each later attempt (a cascade escalation) is billed on top of the
        // first, at the most expensive model that may serve it
        let later_attempts: f64 = stages
            .iter()
            .skip(1)
            .map(|stage| {
                stage
                    .iter()
                    .filter_map(|(provider_name, model_id)| cost(provider_name, model_id).ok())
                    .fold(0.0, f64::max)
            })
            .sum();

        // Provider-side tool uses the request may make are priced upstream
        // cost, so they carry the margin too
        let extra = extra_upstream_usd
            * self
                .inner
                .margins
                .resolve(Some(&identity.app_id), identity.plan.as_deref(), basis.0);
        Ok(Some((
            first_attempt + later_attempts + extra,
            Served::new(basis.0, basis.1),
        )))
    }

    /// Hold a card-verified free account to its product's free model
    ///
    /// A free account whose owner verified a card may spend its wallet (the
    /// card-verified free allowance), but only on the product's cheapest
    /// adequate model, so whatever model it asks for is replaced with the
    /// product's `free_model`. Anything else is left alone: a paying
    /// customer, a refused free account (the spend check refuses it), a
    /// product without a free model, or an Aether outage (the spend check
    /// follows its fail mode)
    #[cfg(feature = "billing")]
    pub(crate) async fn hold_free_allowance_to_free_model(
        &self,
        request: &mut CompletionRequest,
        context: &RequestContext,
    ) {
        let Some((provider, model)) = self
            .inner
            .product_policies
            .for_context(context)
            .and_then(ProductModelPolicy::free_model)
        else {
            return;
        };
        let (Some(client), Some(identity)) = (&self.inner.billing_client, &context.billing_identity) else {
            return;
        };

        let access = client
            .wallet_access(&identity.app_id, &identity.entity_type, &identity.entity_id)
            .await;
        if matches!(access, Ok(Some(synapse_billing::WalletAccess::FreeAllowance))) {
            request.model = format!("{provider}/{model}");
        }
    }

    /// Whether a request is served by its product's free model, the only one
    /// the card-verified free allowance may spend on: the resolved model is
    /// the free model, in a single billed attempt (no cascade escalation).
    /// Failover alternatives are the gateway's own equivalents of that model
    /// and are priced into the spend check, so they do not disqualify it
    #[cfg(feature = "billing")]
    fn served_only_by_free_model(&self, context: &RequestContext, stages: &[Vec<(String, String)>]) -> bool {
        let Some((_, free_model)) = self
            .inner
            .product_policies
            .for_context(context)
            .and_then(ProductModelPolicy::free_model)
        else {
            return false;
        };
        match stages {
            [only] => only.first().is_some_and(|(_, model)| model == free_model),
            _ => false,
        }
    }

    /// Admit a managed request: reserve its estimated cost (a hold on the
    /// credit wallet, or a check of the product's included allowance) and put
    /// a tab for its billed attempts on the request
    ///
    /// Answers the reservation to settle once the request is served (`None`
    /// when it is not managed). A hold is placed only when the spendable
    /// balance covers it, atomically in Aether, so parallel requests can no
    /// longer each pass the same balance check and together overdraw it
    pub(crate) async fn admit_managed(
        &self,
        context: &mut RequestContext,
        stages: &[Vec<(String, String)>],
        request: &CompletionRequest,
        extra_upstream_usd: f64,
    ) -> Result<Held, LlmError> {
        let Some((cost, basis)) = self.estimate_request_cost(context, stages, request, extra_upstream_usd)? else {
            return Ok(None);
        };
        let on_free_model = self.served_only_by_free_model(context, stages);
        let Some(reservation) = self.reserve_spend(context, cost, on_free_model).await? else {
            return Ok(None);
        };
        let tab = crate::tab::SpendTab::priced_on(&basis.provider, &basis.model);
        context.parts.extensions.insert(tab.clone());
        Ok(Some((reservation, tab)))
    }

    /// Reserve the estimated cost before serving
    ///
    /// Fails closed: when the billing service cannot be reached the managed
    /// request is refused, since its reservation is the only bound on what it
    /// may spend on Omni's provider keys
    async fn reserve_spend(
        &self,
        context: &RequestContext,
        estimated_cost: f64,
        on_free_model: bool,
    ) -> Result<Option<synapse_billing::Reservation>, LlmError> {
        let Some(ref client) = self.inner.billing_client else {
            return Ok(None);
        };

        let Some(ref identity) = context.billing_identity else {
            return Ok(None);
        };

        match client
            .reserve_spend(
                &identity.app_id,
                &identity.entity_type,
                &identity.entity_id,
                estimated_cost,
                on_free_model,
                "completion",
            )
            .await
        {
            Ok(synapse_billing::Reserve::Reserved(reservation)) => Ok(Some(*reservation)),
            Ok(synapse_billing::Reserve::InsufficientCredits { balance }) => Err(LlmError::InsufficientCredits {
                message: format!("estimated cost ${estimated_cost:.4} exceeds available balance ${balance:.4}"),
            }),
            Ok(synapse_billing::Reserve::AllowanceExhausted) => Err(LlmError::AllowanceExhausted),
            // A free account that never bought credits may not spend the wallet
            Ok(synapse_billing::Reserve::PaymentRequired) => Err(LlmError::PaymentRequired),
            Err(e) => {
                tracing::error!(
                    error = %e,
                    app_id = %identity.app_id,
                    entity_id = %identity.entity_id,
                    "spend reservation failed, refusing managed request (fail closed)"
                );
                Err(LlmError::BillingUnavailable)
            }
        }
    }

    /// Settle a served non-streamed request's reservation at everything it
    /// billed, reporting the wallet charge to the caller by its charge id
    pub(crate) async fn settle_served(
        &self,
        context: &RequestContext,
        held: Held,
        provider_name: &str,
        model_id: &str,
    ) {
        let Some((reservation, tab)) = held else {
            return;
        };
        let amount = tab.amount(reservation.estimated_usd());
        if let Some(charge_id) = reservation
            .settle_charge(amount, &format!("{provider_name}/{model_id}"))
            .await
        {
            crate::charge::record_charge(&context.parts.extensions, &charge_id);
        }
    }
}

/// Finish a request that failed: an attempt it already billed is charged
/// (and named on the request's charge ledger), otherwise its reservation is
/// freed uncharged
#[cfg(feature = "billing")]
pub(crate) fn settle_unserved(context: &RequestContext, held: Held) {
    let Some((reservation, tab)) = held else {
        return;
    };
    if tab.billed() {
        let amount = tab.amount(reservation.estimated_usd());
        if let Some(charge_id) = reservation.charge_id()
            && synapse_billing::round_up_to_ledger_precision(amount) > 0.0
        {
            crate::charge::record_charge(&context.parts.extensions, charge_id);
        }
        reservation.settle_in_background(amount, "partly served request".to_owned());
    } else {
        reservation.release();
    }
}

#[cfg(not(feature = "billing"))]
pub(crate) const fn settle_unserved(_context: &RequestContext, _held: Held) {}

#[cfg(not(feature = "billing"))]
impl LlmState {
    #[allow(clippy::unused_async)]
    pub(crate) async fn settle_served(&self, _: &RequestContext, _: Held, _: &str, _: &str) {}
}

/// Dispatch a usage event to the billing recorder
#[cfg(feature = "billing")]
#[allow(clippy::too_many_arguments)]
fn dispatch_usage_event(
    recorder: &synapse_billing::UsageRecorder,
    context: &RequestContext,
    provider_name: &str,
    model_id: &str,
    usage: &Usage,
    model_registry: &ModelRegistry,
    margins: &MarginPolicy,
    web_search_usd: Option<f64>,
) {
    let Some(ref identity) = context.billing_identity else {
        return;
    };

    let is_byok = identity.mode == synapse_core::BillingMode::Byok;
    let (input_tokens, output_tokens) = (usage.prompt_total(), usage.completion_tokens);

    // For BYOK, zero out tokens and cost; only the request count is metered
    // (the recorder always records delta=1 for the requests meter)
    let (metered_input, metered_output) = if is_byok { (0, 0) } else { (input_tokens, output_tokens) };

    let estimated_cost_usd = if is_byok {
        0.0
    } else {
        let plan = identity.plan.as_deref();
        model_registry.find(provider_name, model_id).map_or(0.0, |profile| {
            let base = upstream_cost(profile, usage, web_search_usd);
            let margin = margins.resolve(Some(&identity.app_id), plan, provider_name);
            base * margin
        })
    };

    let idempotency_key = uuid::Uuid::new_v4().to_string();

    recorder.record(synapse_billing::UsageEvent {
        app_id: identity.app_id.clone(),
        entity_type: identity.entity_type.clone(),
        entity_id: identity.entity_id.clone(),
        model: model_id.to_owned(),
        provider: provider_name.to_owned(),
        input_tokens: metered_input,
        output_tokens: metered_output,
        estimated_cost_usd,
        idempotency_key,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verify the public API surface compiles
    #[test]
    fn complete_method_exists() {
        // Type-level check: ensure `complete` method signature is correct
        fn _assert_complete(state: &LlmState, req: CompletionRequest, ctx: RequestContext) {
            let _fut = state.complete(req, ctx);
        }
    }

    #[test]
    fn complete_stream_method_exists() {
        fn _assert_stream(state: &LlmState, req: CompletionRequest, ctx: RequestContext) {
            let _fut = state.complete_stream(req, ctx);
        }
    }

    #[cfg(feature = "billing")]
    fn priced_registry() -> ModelRegistry {
        ModelRegistry::from_config(&[synapse_config::ModelProfileConfig {
            provider: "anthropic".to_owned(),
            model: "claude-sonnet-4-5-20250929".to_owned(),
            display_name: None,
            context_window: 200_000,
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            quality: 0.9,
            capabilities: synapse_config::ModelCapabilities::default(),
            long_context_pricing: None,
        }])
    }

    #[cfg(feature = "billing")]
    #[test]
    fn managed_cost_prices_the_resolved_model_with_margin() {
        let registry = priced_registry();

        // 1M input at $3 + 1M output at $15, times a 2.0 margin
        let cost = managed_cost(
            &registry,
            "anthropic",
            "claude-sonnet-4-5-20250929",
            1_000_000,
            1_000_000,
            2.0,
        );

        assert!(cost.is_ok_and(|c| (c - 36.0).abs() < 1e-9));
    }

    #[cfg(feature = "billing")]
    #[test]
    fn managed_cost_rejects_an_unpriced_model() {
        // Serving a model the gateway cannot price would bill it at $0, so a
        // managed request for one must be refused before reaching the provider
        let registry = priced_registry();

        let cost = managed_cost(&registry, "anthropic", "claude-opus-5-5", 1_000, 1_000, 2.0);

        assert!(matches!(cost, Err(LlmError::ModelNotPriced { .. })));
    }

    #[cfg(feature = "billing")]
    #[test]
    fn managed_cost_does_not_match_a_provider_prefixed_id() {
        // The registry keys bare model ids; callers must pass the resolved id,
        // never the raw request id (`anthropic/...`), which used to price at $0
        let registry = priced_registry();

        let cost = managed_cost(
            &registry,
            "anthropic",
            "anthropic/claude-sonnet-4-5-20250929",
            1_000,
            1_000,
            1.0,
        );

        assert!(cost.is_err());
    }

    #[test]
    fn model_not_priced_is_a_client_error_and_never_retried() {
        use synapse_core::HttpError;

        let err = LlmError::ModelNotPriced {
            model: "anthropic/claude-opus-5-5".to_owned(),
        };

        assert_eq!(err.status_code(), http::StatusCode::BAD_REQUEST);
        assert!(!err.is_retryable());
        assert!(err.client_message().contains("bring your own"));
    }

    #[cfg(feature = "billing")]
    #[tokio::test]
    async fn an_unpriced_attempt_with_usage_is_charged_its_usage_not_the_estimate() {
        use crate::spend_tests::{ACTUAL_USD, MODEL, context, llm_state};

        let (provider, aether) = (wiremock::MockServer::start().await, wiremock::MockServer::start().await);
        let state = llm_state(&provider, &aether).await;
        let mut ctx = context("facet", "user", "usr_1");
        let tab = crate::tab::SpendTab::priced_on("mock", MODEL);
        ctx.parts.extensions.insert(tab.clone());
        let usage = Usage {
            prompt_tokens: 1000,
            completion_tokens: 500,
            total_tokens: 1500,
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            cache_write_1h_tokens: 0,
            web_search_requests: 0,
            cost: None,
        };

        // Served by a model with no price of its own: its reported usage is
        // priced on the model the hold was priced on, not the $18 estimate
        state.record_served_usage(&ctx, "mock", "unpriced-model", &usage);

        assert!((tab.amount(18.0) - ACTUAL_USD).abs() < 1e-9, "{}", tab.amount(18.0));
    }

    #[cfg(feature = "billing")]
    #[tokio::test]
    async fn an_attempt_nothing_can_price_is_charged_the_estimate() {
        use crate::spend_tests::{context, llm_state};

        let (provider, aether) = (wiremock::MockServer::start().await, wiremock::MockServer::start().await);
        let state = llm_state(&provider, &aether).await;
        let mut ctx = context("facet", "user", "usr_1");
        let tab = crate::tab::SpendTab::priced_on("mock", "also-unpriced");
        ctx.parts.extensions.insert(tab.clone());
        let usage = Usage {
            prompt_tokens: 1000,
            completion_tokens: 500,
            total_tokens: 1500,
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            cache_write_1h_tokens: 0,
            web_search_requests: 0,
            cost: None,
        };

        state.record_served_usage(&ctx, "mock", "unpriced-model", &usage);

        assert!((tab.amount(18.0) - 18.0).abs() < 1e-9);
    }
}
