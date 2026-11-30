use secrecy::SecretString;
use synapse_config::{TtsProviderConfig, TtsProviderType};

use crate::{
    error::TtsError,
    provider::{TtsProvider, elevenlabs::ElevenLabsProvider, openai_tts::OpenAiTtsProvider},
    request::RequestContext,
    types::{SpeechRequest, SpeechResponse},
};

/// TTS server that routes requests to the appropriate provider
pub struct Server {
    providers: Vec<Box<dyn TtsProvider>>,
    /// Usage recorder for billing metering
    #[cfg(feature = "billing")]
    usage_recorder: Option<synapse_billing::UsageRecorder>,
    /// Billing client for pre-request credit checks
    #[cfg(feature = "billing")]
    billing_client: Option<synapse_billing::AetherClient>,
    #[cfg(feature = "billing")]
    margins: synapse_core::MarginPolicy,
}

impl Server {
    /// Attach a usage recorder for billing metering
    ///
    /// Must be called before the server is shared with handlers.
    #[cfg(feature = "billing")]
    pub fn set_usage_recorder(&mut self, recorder: synapse_billing::UsageRecorder) {
        self.usage_recorder = Some(recorder);
    }

    /// Attach a billing client for pre-request credit checks
    ///
    /// Must be called before the server is shared with handlers.
    #[cfg(feature = "billing")]
    pub fn set_billing_client(&mut self, client: synapse_billing::AetherClient, margins: synapse_core::MarginPolicy) {
        self.billing_client = Some(client);
        self.margins = margins;
    }

    /// Amount to charge the request's billing identity for usage costing
    /// `base_usd` upstream, marked up for the billed product
    #[cfg(feature = "billing")]
    fn charge(&self, context: &RequestContext, provider_name: &str, base_usd: f64) -> f64 {
        context
            .billing_identity
            .as_ref()
            .map_or(0.0, |identity| self.margins.charge(identity, provider_name, base_usd))
    }

    /// Synthesize text to speech using the appropriate provider
    ///
    /// Routes to a provider based on the model name in the request.
    /// Model format: "provider/model" (e.g. "openai/tts-1" or "elevenlabs/`eleven_multilingual_v2`").
    /// If no provider prefix, uses the first configured provider. A managed
    /// request is priced per character from the model's published rate and
    /// refused when the model has none
    pub async fn synthesize(
        &self,
        request: SpeechRequest,
        context: &RequestContext,
    ) -> crate::error::Result<SpeechResponse> {
        // A model its provider has retired is refused with its replacement,
        // before any hold or provider call
        if let Some(retired) = synapse_core::lifecycle::retired(&request.model) {
            return Err(TtsError::InvalidRequest(retired.message()));
        }

        // Extract provider name from model (format: "provider/model")
        let (provider_name, _model_name) = request.model.split_once('/').unwrap_or(("", &request.model));

        let provider = if provider_name.is_empty() {
            // If no provider prefix, use the first provider
            self.providers
                .first()
                .ok_or_else(|| TtsError::ProviderNotFound("No TTS providers configured".to_string()))?
        } else {
            self.providers
                .iter()
                .find(|p| p.name() == provider_name)
                .ok_or_else(|| TtsError::ProviderNotFound(provider_name.to_string()))?
        };

        // A BYOK request is not metered, so it must run on the caller's own
        // key, never the configured one
        let api_key = synapse_core::byok_provider_key(
            context.billing_identity.as_ref(),
            &context.provider_keys,
            provider.key_provider(),
        )
        .map_err(|e| TtsError::InvalidRequest(e.to_string()))?;

        // A managed synthesis is priced, or refused, before the provider is
        // called. OpenAI bills speech per input character, so the estimate is
        // also the charge
        #[cfg(feature = "billing")]
        let (billing_meta, held) = {
            let per_mchar = managed_speech_price(context, provider.key_provider(), provider.name(), &request.model)?;
            let char_count = request.input.chars().count();
            let base_cost = per_mchar.map_or(0.0, |price| crate::pricing::speech_usd(price, char_count));
            let estimated_cost = self.charge(context, provider.key_provider(), base_cost);
            let held = self.reserve_spend(context, estimated_cost).await?;

            let pname = if provider_name.is_empty() {
                provider.name().to_owned()
            } else {
                provider_name.to_owned()
            };
            let char_count = u32::try_from(char_count).unwrap_or(u32::MAX);
            (
                (
                    pname,
                    request.model.clone(),
                    char_count,
                    provider.key_provider(),
                    base_cost,
                ),
                held,
            )
        };

        let response = match provider.synthesize(request, context, api_key).await {
            Ok(response) => response,
            Err(e) => {
                // Nothing was served, so the reservation is freed uncharged
                #[cfg(feature = "billing")]
                if let Some(reservation) = held {
                    reservation.release();
                }
                return Err(e);
            }
        };

        // Post-request billing: record usage and charge the actual cost
        #[cfg(feature = "billing")]
        {
            let (ref pname, ref model_id, char_count, vendor, base_cost) = billing_meta;
            let request_id = uuid::Uuid::new_v4().to_string();
            // Marked up by the vendor the provider calls, like its BYOK key
            let charged_usd = self.charge(context, vendor, base_cost);
            self.record_usage(context, pname, model_id, char_count, &request_id);
            // Reported in the response's cost headers, exactly as it is
            // debited
            if context.billing_identity.is_some() {
                synapse_core::record_cost(
                    &context.parts.extensions,
                    synapse_billing::round_up_to_ledger_precision(charged_usd),
                    base_cost,
                );
            }
            Self::settle_spend(context, held, pname, model_id, charged_usd).await;
            synapse_core::report_served_usage(
                &context.parts.extensions,
                synapse_core::ServedUsage {
                    modality: synapse_core::Modality::Speech,
                    provider: pname.clone(),
                    model: model_id
                        .split_once('/')
                        .map_or(model_id.as_str(), |(_, name)| name)
                        .to_owned(),
                    input_tokens: char_count,
                    output_tokens: 0,
                    charged_usd: synapse_billing::round_up_to_ledger_precision(charged_usd),
                },
            );
        }

        Ok(response)
    }

    /// Reserve the estimated cost before serving: a hold on the credit
    /// wallet, or a check of the product's included allowance
    ///
    /// Fails closed: a managed request is refused when billing cannot be
    /// reached, since its reservation is the only bound on its spend
    #[cfg(feature = "billing")]
    async fn reserve_spend(
        &self,
        context: &RequestContext,
        estimated_cost: f64,
    ) -> crate::error::Result<Option<synapse_billing::Reservation>> {
        let Some(ref client) = self.billing_client else {
            return Ok(None);
        };

        let Some(ref identity) = context.billing_identity else {
            return Ok(None);
        };

        if identity.mode != synapse_core::BillingMode::Managed {
            return Ok(None);
        }

        match client
            .reserve_spend(
                &identity.app_id,
                &identity.entity_type,
                &identity.entity_id,
                estimated_cost,
                false,
                "speech",
            )
            .await
        {
            Ok(synapse_billing::Reserve::Reserved(reservation)) => Ok(Some(*reservation)),
            Ok(synapse_billing::Reserve::InsufficientCredits { balance }) => Err(TtsError::InvalidRequest(format!(
                "insufficient credits: estimated cost ${estimated_cost:.4} exceeds available balance ${balance:.4}"
            ))),
            Ok(synapse_billing::Reserve::AllowanceExhausted) => Err(TtsError::AllowanceExhausted),
            // A free account that never bought credits may not spend the wallet
            Ok(synapse_billing::Reserve::PaymentRequired) => Err(TtsError::PaymentRequired),
            Err(e) => {
                tracing::error!(
                    error = %e,
                    entity_id = %identity.entity_id,
                    "spend reservation failed, refusing managed speech request (fail closed)"
                );
                Err(TtsError::BillingUnavailable)
            }
        }
    }

    /// Record usage for billing metering
    #[cfg(feature = "billing")]
    fn record_usage(
        &self,
        context: &RequestContext,
        provider_name: &str,
        model_id: &str,
        char_count: u32,
        request_id: &str,
    ) {
        let Some(ref recorder) = self.usage_recorder else {
            return;
        };

        let Some(ref identity) = context.billing_identity else {
            return;
        };

        let is_byok = identity.mode == synapse_core::BillingMode::Byok;

        // Use input_tokens to track character count for TTS
        // For BYOK, zero out tokens; only the request count is metered
        recorder.record(synapse_billing::UsageEvent {
            app_id: identity.app_id.clone(),
            entity_type: identity.entity_type.clone(),
            entity_id: identity.entity_id.clone(),
            model: model_id.to_owned(),
            provider: provider_name.to_owned(),
            input_tokens: if is_byok { 0 } else { char_count },
            output_tokens: 0,
            estimated_cost_usd: 0.0,
            idempotency_key: request_id.to_owned(),
        });
    }

    /// Settle the reservation at the actual cost of the served request,
    /// recording its wallet charge on the request's charge ledger
    #[cfg(feature = "billing")]
    async fn settle_spend(
        context: &RequestContext,
        held: Option<synapse_billing::Reservation>,
        provider_name: &str,
        model_id: &str,
        actual_cost: f64,
    ) {
        if let Some(reservation) = held
            && let Some(charge_id) = reservation
                .settle_charge(actual_cost.max(0.0), &format!("{provider_name}/{model_id}"))
                .await
        {
            synapse_core::record_charge(&context.parts.extensions, &charge_id);
        }
    }
}

/// Upstream price per million characters of a managed synthesis (`None`
/// when the request is not managed, so nothing is charged)
///
/// # Errors
///
/// Returns `ModelNotPriced` for a managed request whose model has no
/// published price: serving it on Omni's key would bill nothing
#[cfg(feature = "billing")]
fn managed_speech_price(
    context: &RequestContext,
    vendor: &str,
    provider_name: &str,
    model: &str,
) -> crate::error::Result<Option<f64>> {
    let managed = context
        .billing_identity
        .as_ref()
        .is_some_and(|identity| identity.mode == synapse_core::BillingMode::Managed);
    if !managed {
        return Ok(None);
    }

    let bare = model.split_once('/').map_or(model, |(_, name)| name);
    crate::pricing::speech_price_per_mchar(vendor, bare)
        .map(Some)
        .ok_or_else(|| TtsError::ModelNotPriced {
            model: format!("{provider_name}/{bare}"),
        })
}

/// Builder for constructing the TTS server from configuration
pub struct TtsServerBuilder<'a> {
    config: &'a synapse_config::Config,
}

impl<'a> TtsServerBuilder<'a> {
    pub const fn new(config: &'a synapse_config::Config) -> Self {
        Self { config }
    }

    pub fn build(self) -> crate::error::Result<Server> {
        let mut providers: Vec<Box<dyn TtsProvider>> = Vec::new();

        for (name, provider_config) in &self.config.tts.providers {
            tracing::debug!("Initializing TTS provider: {name}");

            let provider: Box<dyn TtsProvider> = match &provider_config.provider_type {
                TtsProviderType::OpenaiTts => {
                    let api_key = resolve_api_key(name, provider_config)?;

                    Box::new(OpenAiTtsProvider::new(
                        name.clone(),
                        api_key,
                        provider_config.base_url.clone(),
                    ))
                }
                TtsProviderType::Elevenlabs => {
                    let api_key = resolve_api_key(name, provider_config)?;

                    Box::new(ElevenLabsProvider::new(
                        name.clone(),
                        api_key,
                        provider_config.base_url.clone(),
                    ))
                }
            };

            providers.push(provider);
        }

        if providers.is_empty() {
            tracing::debug!("No TTS providers configured");
        } else {
            tracing::debug!("TTS server initialized with {} provider(s)", providers.len());
        }

        Ok(Server {
            providers,
            #[cfg(feature = "billing")]
            usage_recorder: None,
            #[cfg(feature = "billing")]
            billing_client: None,
            #[cfg(feature = "billing")]
            #[cfg(feature = "billing")]
            margins: synapse_core::MarginPolicy::default(),
        })
    }
}

fn resolve_api_key(name: &str, config: &TtsProviderConfig) -> crate::error::Result<SecretString> {
    config
        .api_key
        .clone()
        .ok_or_else(|| TtsError::ConfigError(format!("API key required for TTS provider '{name}'")))
}

#[cfg(test)]
mod key_tests {
    use secrecy::SecretString;
    use synapse_core::{BillingIdentity, BillingMode};
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::Server;
    use crate::error::TtsError;
    use crate::provider::{TtsProvider, elevenlabs::ElevenLabsProvider, openai_tts::OpenAiTtsProvider};
    use crate::request::RequestContext;
    use crate::types::SpeechRequest;

    fn server(provider: Box<dyn TtsProvider>) -> Server {
        Server {
            providers: vec![provider],
            #[cfg(feature = "billing")]
            usage_recorder: None,
            #[cfg(feature = "billing")]
            billing_client: None,
            #[cfg(feature = "billing")]
            #[cfg(feature = "billing")]
            margins: synapse_core::MarginPolicy::default(),
        }
    }

    fn openai(upstream: &MockServer) -> Server {
        server(Box::new(OpenAiTtsProvider::new(
            "openai".to_owned(),
            SecretString::from("configured-key".to_owned()),
            Some(format!("{}/v1", upstream.uri())),
        )))
    }

    fn elevenlabs(upstream: &MockServer) -> Server {
        server(Box::new(ElevenLabsProvider::new(
            "elevenlabs".to_owned(),
            SecretString::from("configured-key".to_owned()),
            Some(upstream.uri()),
        )))
    }

    async fn mount_audio(upstream: &MockServer) {
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(vec![1, 2, 3]),
            )
            .mount(upstream)
            .await;
    }

    fn request(model: &str) -> SpeechRequest {
        SpeechRequest {
            model: model.to_owned(),
            input: "hello".to_owned(),
            voice: "alloy".to_owned(),
            response_format: None,
            speed: None,
        }
    }

    fn context(mode: Option<BillingMode>, keys: &[(&str, &str)]) -> RequestContext {
        let (parts, ()) = http::Request::new(()).into_parts();
        RequestContext {
            parts,
            // A client-supplied header key is never used upstream
            api_key: Some(SecretString::from("client-header-key")),
            client_identity: None,
            authentication: synapse_core::Authentication::default(),
            billing_identity: mode.map(|mode| BillingIdentity {
                app_id: "synapse".to_owned(),
                entity_type: "user".to_owned(),
                entity_id: "usr_1".to_owned(),
                mode,
                plan: None,
            }),
            provider_keys: keys
                .iter()
                .map(|(name, key)| ((*name).to_owned(), SecretString::from(*key)))
                .collect(),
        }
    }

    async fn header_sent(upstream: &MockServer, header: &str) -> Vec<String> {
        upstream
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter_map(|r| r.headers.get(header).and_then(|v| v.to_str().ok()).map(str::to_owned))
            .collect()
    }

    #[tokio::test]
    async fn byok_request_runs_on_the_callers_openai_key() {
        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;

        openai(&upstream)
            .synthesize(
                request("openai/tts-1"),
                &context(Some(BillingMode::Byok), &[("openai", "byok-openai")]),
            )
            .await
            .unwrap();

        assert_eq!(
            header_sent(&upstream, "authorization").await,
            vec!["Bearer byok-openai"]
        );
    }

    #[tokio::test]
    async fn byok_request_on_a_custom_named_provider_runs_on_the_vendor_key() {
        // A provider configured under its own name (`[tts.providers.voice]`,
        // type `openai_tts`) still runs on the caller's `openai` key
        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;

        server(Box::new(OpenAiTtsProvider::new(
            "voice".to_owned(),
            SecretString::from("configured-key".to_owned()),
            Some(format!("{}/v1", upstream.uri())),
        )))
        .synthesize(
            request("voice/tts-1"),
            &context(Some(BillingMode::Byok), &[("openai", "byok-openai")]),
        )
        .await
        .unwrap();

        assert_eq!(
            header_sent(&upstream, "authorization").await,
            vec!["Bearer byok-openai"]
        );
    }

    #[tokio::test]
    async fn byok_request_runs_on_the_callers_elevenlabs_key() {
        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;

        elevenlabs(&upstream)
            .synthesize(
                request("elevenlabs/eleven_multilingual_v2"),
                &context(Some(BillingMode::Byok), &[("elevenlabs", "byok-elevenlabs")]),
            )
            .await
            .unwrap();

        assert_eq!(header_sent(&upstream, "xi-api-key").await, vec!["byok-elevenlabs"]);
    }

    #[tokio::test]
    async fn byok_request_without_a_key_is_a_400_before_any_upstream_call() {
        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;

        let Err(err) = openai(&upstream)
            .synthesize(
                request("openai/tts-1"),
                &context(Some(BillingMode::Byok), &[("elevenlabs", "byok-other")]),
            )
            .await
        else {
            panic!("a BYOK request without a key must be refused");
        };

        assert!(matches!(err, TtsError::InvalidRequest(_)), "{err:?}");
        assert_eq!(err.status_code(), axum::http::StatusCode::BAD_REQUEST);
        assert!(upstream.received_requests().await.unwrap_or_default().is_empty());
    }

    #[tokio::test]
    async fn managed_request_runs_on_the_configured_key() {
        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;

        openai(&upstream)
            .synthesize(
                request("openai/tts-1"),
                &context(Some(BillingMode::Managed), &[("openai", "byok-ignored")]),
            )
            .await
            .unwrap();

        assert_eq!(
            header_sent(&upstream, "authorization").await,
            vec!["Bearer configured-key"]
        );
    }

    /// Model ids sent upstream on `upstream`
    async fn models_sent(upstream: &MockServer, field: &str) -> Vec<String> {
        upstream
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter_map(|r| serde_json::from_slice::<serde_json::Value>(&r.body).ok())
            .filter_map(|body| body[field].as_str().map(str::to_owned))
            .collect()
    }

    #[tokio::test]
    async fn the_provider_prefix_is_never_sent_upstream() {
        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;
        let server = openai(&upstream);
        for model in ["openai/tts-1", "tts-1"] {
            server.synthesize(request(model), &context(None, &[])).await.unwrap();
        }
        assert_eq!(models_sent(&upstream, "model").await, vec!["tts-1", "tts-1"]);

        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;
        elevenlabs(&upstream)
            .synthesize(
                request("elevenlabs/eleven_multilingual_v2"),
                &context(Some(BillingMode::Byok), &[("elevenlabs", "byok-elevenlabs")]),
            )
            .await
            .unwrap();
        assert_eq!(models_sent(&upstream, "model_id").await, vec!["eleven_multilingual_v2"]);
    }

    #[tokio::test]
    async fn request_without_a_billing_identity_runs_on_the_configured_key() {
        let upstream = MockServer::start().await;
        mount_audio(&upstream).await;

        openai(&upstream)
            .synthesize(request("openai/tts-1"), &context(None, &[]))
            .await
            .unwrap();

        assert_eq!(
            header_sent(&upstream, "authorization").await,
            vec!["Bearer configured-key"]
        );
    }
}

#[cfg(all(test, feature = "billing"))]
mod paying_customer_tests {
    use secrecy::SecretString;
    use synapse_billing::{AetherClient, PayingCustomerGate};
    use synapse_core::{BillingIdentity, BillingMode};
    use wiremock::matchers::{method, path, path_regex};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::Server;
    use crate::error::TtsError;
    use crate::provider::openai_tts::OpenAiTtsProvider;
    use crate::request::RequestContext;
    use crate::types::SpeechRequest;

    #[tokio::test]
    async fn a_free_account_on_the_wallet_is_refused_with_402_before_the_provider_is_called() {
        let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![1, 2, 3]))
            .expect(0)
            .mount(&upstream)
            .await;
        Mock::given(method("GET"))
            .and(path("/entitlements/synapse/user/usr_1/tier/check"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "hasEntitlement": true, "value": "free", "version": 1
            })))
            .expect(1)
            .mount(&aether)
            .await;
        Mock::given(method("GET"))
            .and(path("/credits/synapse/user/usr_1/funding"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "billingAccountId": "ba_1", "paidCreditsUsd": 0, "isPayingCustomer": false
            })))
            .expect(1)
            .mount(&aether)
            .await;
        // Free grants in the wallet must not make it spendable
        Mock::given(path_regex(r"^/credits/.+/(check|deduct|holds|holds/settle)$"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&aether)
            .await;
        let client = AetherClient::new(
            reqwest::Url::parse(&format!("{}/", aether.uri())).unwrap(),
            SecretString::from("aether-key".to_owned()),
        )
        .unwrap()
        .with_paying_customer_gate(PayingCustomerGate::new());
        let server = Server {
            providers: vec![Box::new(OpenAiTtsProvider::new(
                "openai".to_owned(),
                SecretString::from("configured-key".to_owned()),
                Some(format!("{}/v1", upstream.uri())),
            ))],
            usage_recorder: None,
            billing_client: Some(client),
            margins: synapse_core::MarginPolicy::default(),
        };
        let (parts, ()) = http::Request::new(()).into_parts();
        let context = RequestContext {
            parts,
            api_key: None,
            client_identity: None,
            authentication: synapse_core::Authentication::default(),
            billing_identity: Some(BillingIdentity {
                app_id: "synapse".to_owned(),
                entity_type: "user".to_owned(),
                entity_id: "usr_1".to_owned(),
                mode: BillingMode::Managed,
                plan: None,
            }),
            provider_keys: std::collections::HashMap::new(),
        };
        let request = SpeechRequest {
            model: "openai/tts-1".to_owned(),
            input: "hello".repeat(100),
            voice: "alloy".to_owned(),
            response_format: None,
            speed: None,
        };

        let Err(err) = server.synthesize(request, &context).await else {
            panic!("a free account must not be served");
        };

        assert!(matches!(err, TtsError::PaymentRequired));
        assert_eq!(err.status_code(), axum::http::StatusCode::PAYMENT_REQUIRED);
        assert_eq!(err.error_type(), "payment_required");
    }
}

#[cfg(all(test, feature = "billing"))]
mod pricing_tests {
    use std::collections::HashMap;

    use secrecy::SecretString;
    use synapse_billing::AetherClient;
    use synapse_core::{BillingIdentity, BillingMode, MarginPolicy};
    use wiremock::matchers::{method, path, path_regex};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::Server;
    use crate::error::TtsError;
    use crate::provider::{TtsProvider, elevenlabs::ElevenLabsProvider, openai_tts::OpenAiTtsProvider};
    use crate::request::RequestContext;
    use crate::types::SpeechRequest;

    /// The gateway's own product at cost (no margin), so a charge is the
    /// upstream price
    fn server(provider: Box<dyn TtsProvider>, aether: &MockServer) -> Server {
        let client = AetherClient::new(
            reqwest::Url::parse(&format!("{}/", aether.uri())).unwrap(),
            SecretString::from("aether-key".to_owned()),
        )
        .unwrap();
        Server {
            providers: vec![provider],
            usage_recorder: None,
            billing_client: Some(client),
            margins: MarginPolicy {
                default_app_id: "synapse".to_owned(),
                ..MarginPolicy::default()
            },
        }
    }

    fn openai(upstream: &MockServer) -> Box<dyn TtsProvider> {
        Box::new(OpenAiTtsProvider::new(
            "openai".to_owned(),
            SecretString::from("configured-key".to_owned()),
            Some(format!("{}/v1", upstream.uri())),
        ))
    }

    fn context(mode: BillingMode) -> RequestContext {
        let (parts, ()) = http::Request::new(()).into_parts();
        RequestContext {
            parts,
            api_key: None,
            client_identity: None,
            authentication: synapse_core::Authentication::default(),
            billing_identity: Some(BillingIdentity {
                app_id: "synapse".to_owned(),
                entity_type: "user".to_owned(),
                entity_id: "usr_1".to_owned(),
                mode,
                plan: None,
            }),
            provider_keys: HashMap::from([("elevenlabs".to_owned(), SecretString::from("byok-elevenlabs"))]),
        }
    }

    fn request(model: &str, input: String) -> SpeechRequest {
        SpeechRequest {
            model: model.to_owned(),
            input,
            voice: "alloy".to_owned(),
            response_format: None,
            speed: None,
        }
    }

    async fn mount_audio(upstream: &MockServer, times: u64) {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![1, 2, 3]))
            .expect(times)
            .mount(upstream)
            .await;
    }

    /// Serve `model` on a funded wallet and return the amount deducted
    async fn charged(model: &str, input: String) -> f64 {
        let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
        mount_audio(&upstream, 1).await;
        Mock::given(method("POST"))
            .and(path("/credits/synapse/user/usr_1/holds"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 10.0 })),
            )
            .expect(1)
            .mount(&aether)
            .await;
        Mock::given(method("POST"))
            .and(path("/credits/synapse/user/usr_1/holds/settle"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "success": true })))
            .expect(1)
            .mount(&aether)
            .await;

        server(openai(&upstream), &aether)
            .synthesize(request(model, input), &context(BillingMode::Managed))
            .await
            .unwrap();

        let received = aether.received_requests().await.unwrap();
        let deduct = received
            .iter()
            .find(|r| r.url.path().ends_with("/holds/settle"))
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&deduct.body).unwrap();
        assert_eq!(body["referenceType"], "speech");
        body["amount"].as_f64().unwrap()
    }

    #[tokio::test]
    async fn tts_1_is_charged_15_dollars_per_million_characters() {
        let amount = charged("tts-1", "a".repeat(10_000)).await;
        assert!((amount - 0.15).abs() < 1e-9, "{amount}");
    }

    #[tokio::test]
    async fn tts_1_hd_is_charged_at_its_own_higher_price() {
        let amount = charged("openai/tts-1-hd", "a".repeat(10_000)).await;
        assert!((amount - 0.30).abs() < 1e-9, "{amount}");
    }

    #[tokio::test]
    async fn gpt_4o_mini_tts_is_charged_from_its_token_prices() {
        let amount = charged("gpt-4o-mini-tts", "a".repeat(10_000)).await;
        assert!((amount - 0.2015).abs() < 1e-9, "{amount}");
    }

    // 10,000 two-byte characters are 10,000 characters, not 20,000 bytes
    #[tokio::test]
    async fn input_is_counted_in_characters_not_bytes() {
        let amount = charged("tts-1", "é".repeat(10_000)).await;
        assert!((amount - 0.15).abs() < 1e-9, "{amount}");
    }

    #[tokio::test]
    async fn managed_synthesis_on_an_unpriced_model_is_refused_before_billing_or_the_provider() {
        for (provider_model, use_elevenlabs) in
            [("openai/gpt-9-tts", false), ("elevenlabs/eleven_multilingual_v2", true)]
        {
            let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
            mount_audio(&upstream, 0).await;
            Mock::given(path_regex(r"^/(credits|usage|entitlements)/"))
                .respond_with(ResponseTemplate::new(200))
                .expect(0)
                .mount(&aether)
                .await;
            let provider: Box<dyn TtsProvider> = if use_elevenlabs {
                Box::new(ElevenLabsProvider::new(
                    "elevenlabs".to_owned(),
                    SecretString::from("configured-key".to_owned()),
                    Some(upstream.uri()),
                ))
            } else {
                openai(&upstream)
            };

            let Err(err) = server(provider, &aether)
                .synthesize(
                    request(provider_model, "hello".to_owned()),
                    &context(BillingMode::Managed),
                )
                .await
            else {
                panic!("{provider_model} must be refused");
            };

            assert!(matches!(err, TtsError::ModelNotPriced { .. }), "{err:?}");
            assert_eq!(err.status_code(), axum::http::StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn byok_synthesis_on_an_unpriced_model_is_served_uncharged() {
        let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
        mount_audio(&upstream, 1).await;
        Mock::given(path_regex(r"^/(credits|usage)/"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&aether)
            .await;
        let provider = Box::new(ElevenLabsProvider::new(
            "elevenlabs".to_owned(),
            SecretString::from("configured-key".to_owned()),
            Some(upstream.uri()),
        ));

        server(provider, &aether)
            .synthesize(
                request("elevenlabs/eleven_multilingual_v2", "hello".to_owned()),
                &context(BillingMode::Byok),
            )
            .await
            .unwrap();
    }
}
