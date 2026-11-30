use secrecy::SecretString;
use synapse_config::{SttProviderConfig, SttProviderType};

use crate::{
    error::SttError,
    provider::{SttProvider, deepgram::DeepgramProvider, whisper::WhisperProvider},
    request::RequestContext,
    types::{TranscriptionRequest, TranscriptionResponse},
};

/// STT server that routes requests to the appropriate provider
pub struct Server {
    providers: Vec<Box<dyn SttProvider>>,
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

    /// Transcribe audio using the appropriate provider
    ///
    /// Routes to a provider based on the model name in the request.
    /// Model format: "provider/model" (e.g. "openai/whisper-1" or "deepgram/nova-2").
    /// If no provider prefix, uses the first configured provider. A managed
    /// request is spend-checked on an estimate from the upload size, charged
    /// on the duration or token usage the provider reports, and refused when
    /// the model has no published price
    pub async fn transcribe(
        &self,
        request: TranscriptionRequest,
        context: &RequestContext,
    ) -> crate::error::Result<TranscriptionResponse> {
        // A model its provider has retired is refused with its replacement,
        // before any hold or provider call
        if let Some(retired) = synapse_core::lifecycle::retired(&request.model) {
            return Err(SttError::InvalidRequest(retired.message()));
        }

        // Extract provider name from model (format: "provider/model")
        let (provider_name, _model_name) = request.model.split_once('/').unwrap_or(("", &request.model));

        let provider = if provider_name.is_empty() {
            // If no provider prefix, use the first provider
            self.providers
                .first()
                .ok_or_else(|| SttError::ProviderNotFound("No STT providers configured".to_string()))?
        } else {
            self.providers
                .iter()
                .find(|p| p.name() == provider_name)
                .ok_or_else(|| SttError::ProviderNotFound(provider_name.to_string()))?
        };

        // A BYOK request is not metered, so it must run on the caller's own
        // key, never the configured one
        let api_key = synapse_core::byok_provider_key(
            context.billing_identity.as_ref(),
            &context.provider_keys,
            provider.key_provider(),
        )
        .map_err(|e| SttError::InvalidRequest(e.to_string()))?;

        // A managed transcription is priced, or refused, before the provider
        // is called, and spend-checked on an estimate from the upload size
        #[cfg(feature = "billing")]
        let price = managed_stt_price(context, provider.key_provider(), provider.name(), &request.model)?;
        #[cfg(feature = "billing")]
        let estimate = price.map_or(0.0, |price| price.estimate_usd(request.audio.len()));
        #[cfg(feature = "billing")]
        let held = {
            let estimated_cost = self.charge(context, provider.key_provider(), estimate);
            self.reserve_spend(context, estimated_cost).await?
        };

        // Capture billing metadata before request is consumed
        #[cfg(feature = "billing")]
        let billing_meta = {
            let model_id = request.model.clone();
            let audio_bytes: u32 = request.audio.len().try_into().unwrap_or(u32::MAX);
            let pname = if provider_name.is_empty() {
                provider.name().to_owned()
            } else {
                provider_name.to_owned()
            };
            (pname, model_id, audio_bytes, provider.key_provider())
        };

        let response = match provider.transcribe(request, context, api_key).await {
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
            let (ref pname, ref model_id, audio_bytes, vendor) = billing_meta;
            let request_id = uuid::Uuid::new_v4().to_string();
            // Trued up to the duration or usage the provider reports; the
            // upload size estimate stands only when it reports neither.
            // Marked up by the vendor the provider calls (`openai` for
            // Whisper), like its BYOK key, never by its configured name
            let base_cost = price.map_or(0.0, |price| {
                response
                    .usage
                    .as_ref()
                    .and_then(|usage| price.usage_usd(usage))
                    .unwrap_or(estimate)
            });
            let charged_usd = self.charge(context, vendor, base_cost);
            self.record_usage(context, pname, model_id, audio_bytes, &request_id);
            Self::settle_spend(held, pname, model_id, charged_usd).await;
            synapse_core::report_served_usage(
                &context.parts.extensions,
                synapse_core::ServedUsage {
                    modality: synapse_core::Modality::Transcription,
                    provider: pname.clone(),
                    model: model_id
                        .split_once('/')
                        .map_or(model_id.as_str(), |(_, name)| name)
                        .to_owned(),
                    input_tokens: audio_bytes,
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
                "transcription",
            )
            .await
        {
            Ok(synapse_billing::Reserve::Reserved(reservation)) => Ok(Some(*reservation)),
            Ok(synapse_billing::Reserve::InsufficientCredits { balance }) => Err(SttError::InvalidRequest(format!(
                "insufficient credits: estimated cost ${estimated_cost:.4} exceeds available balance ${balance:.4}"
            ))),
            Ok(synapse_billing::Reserve::AllowanceExhausted) => Err(SttError::AllowanceExhausted),
            // A free account that never bought credits may not spend the wallet
            Ok(synapse_billing::Reserve::PaymentRequired) => Err(SttError::PaymentRequired),
            Err(e) => {
                tracing::error!(
                    error = %e,
                    entity_id = %identity.entity_id,
                    "spend reservation failed, refusing managed transcription request (fail closed)"
                );
                Err(SttError::BillingUnavailable)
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
        audio_bytes: u32,
        request_id: &str,
    ) {
        let Some(ref recorder) = self.usage_recorder else {
            return;
        };

        let Some(ref identity) = context.billing_identity else {
            return;
        };

        let is_byok = identity.mode == synapse_core::BillingMode::Byok;

        // For BYOK, zero out tokens; only the request count is metered
        recorder.record(synapse_billing::UsageEvent {
            app_id: identity.app_id.clone(),
            entity_type: identity.entity_type.clone(),
            entity_id: identity.entity_id.clone(),
            model: model_id.to_owned(),
            provider: provider_name.to_owned(),
            input_tokens: if is_byok { 0 } else { audio_bytes },
            output_tokens: 0,
            estimated_cost_usd: 0.0,
            idempotency_key: request_id.to_owned(),
        });
    }

    /// Settle the reservation at the actual cost of the served request
    #[cfg(feature = "billing")]
    async fn settle_spend(
        held: Option<synapse_billing::Reservation>,
        provider_name: &str,
        model_id: &str,
        actual_cost: f64,
    ) {
        if let Some(reservation) = held {
            reservation
                .settle(actual_cost.max(0.0), &format!("{provider_name}/{model_id}"))
                .await;
        }
    }
}

/// Price of a managed transcription (`None` when the request is not managed,
/// so nothing is charged)
///
/// # Errors
///
/// Returns `ModelNotPriced` for a managed request whose model has no
/// published price: serving it on Omni's key would bill nothing
#[cfg(feature = "billing")]
fn managed_stt_price(
    context: &RequestContext,
    vendor: &str,
    provider_name: &str,
    model: &str,
) -> crate::error::Result<Option<&'static crate::pricing::SttPrice>> {
    let managed = context
        .billing_identity
        .as_ref()
        .is_some_and(|identity| identity.mode == synapse_core::BillingMode::Managed);
    if !managed {
        return Ok(None);
    }

    let bare = model.split_once('/').map_or(model, |(_, name)| name);
    crate::pricing::stt_price(vendor, bare)
        .map(Some)
        .ok_or_else(|| SttError::ModelNotPriced {
            model: format!("{provider_name}/{bare}"),
        })
}

/// Builder for constructing the STT server from configuration
pub struct SttServerBuilder<'a> {
    config: &'a synapse_config::Config,
}

impl<'a> SttServerBuilder<'a> {
    pub fn new(config: &'a synapse_config::Config) -> Self {
        Self { config }
    }

    pub fn build(self) -> crate::error::Result<Server> {
        let mut providers: Vec<Box<dyn SttProvider>> = Vec::new();

        for (name, provider_config) in &self.config.stt.providers {
            tracing::debug!("Initializing STT provider: {name}");

            let provider: Box<dyn SttProvider> = match &provider_config.provider_type {
                SttProviderType::Whisper => {
                    let api_key = resolve_api_key(name, provider_config)?;

                    Box::new(WhisperProvider::new(
                        name.clone(),
                        api_key,
                        provider_config.base_url.clone(),
                    ))
                }
                SttProviderType::Deepgram => {
                    let api_key = resolve_api_key(name, provider_config)?;

                    Box::new(DeepgramProvider::new(
                        name.clone(),
                        api_key,
                        provider_config.base_url.clone(),
                    ))
                }
            };

            providers.push(provider);
        }

        if providers.is_empty() {
            tracing::debug!("No STT providers configured");
        } else {
            tracing::debug!("STT server initialized with {} provider(s)", providers.len());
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

fn resolve_api_key(name: &str, config: &SttProviderConfig) -> crate::error::Result<SecretString> {
    config
        .api_key
        .clone()
        .ok_or_else(|| SttError::ConfigError(format!("API key required for STT provider '{name}'")))
}

#[cfg(test)]
mod key_tests {
    use secrecy::SecretString;
    use synapse_core::{BillingIdentity, BillingMode};
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::Server;
    use crate::error::SttError;
    use crate::provider::{SttProvider, deepgram::DeepgramProvider, whisper::WhisperProvider};
    use crate::request::RequestContext;
    use crate::types::TranscriptionRequest;

    fn server(provider: Box<dyn SttProvider>) -> Server {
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

    fn whisper(upstream: &MockServer) -> Server {
        server(Box::new(WhisperProvider::new(
            "whisper".to_owned(),
            SecretString::from("configured-key".to_owned()),
            Some(format!("{}/v1", upstream.uri())),
        )))
    }

    fn deepgram(upstream: &MockServer) -> Server {
        server(Box::new(DeepgramProvider::new(
            "deepgram".to_owned(),
            SecretString::from("configured-key".to_owned()),
            Some(upstream.uri()),
        )))
    }

    async fn mount_transcript(upstream: &MockServer) {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "text": "hello",
                "results": { "channels": [{ "alternatives": [{ "transcript": "hello" }] }] }
            })))
            .mount(upstream)
            .await;
    }

    fn request(model: &str) -> TranscriptionRequest {
        TranscriptionRequest {
            audio: vec![0; 16],
            filename: "a.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            model: model.to_owned(),
            language: None,
            prompt: None,
            response_format: None,
            temperature: None,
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

    async fn authorization_sent(upstream: &MockServer) -> Vec<String> {
        upstream
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter_map(|r| {
                r.headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned)
            })
            .collect()
    }

    #[tokio::test]
    async fn byok_whisper_request_runs_on_the_callers_openai_key() {
        // Whisper is an OpenAI API, and callers register their key under the
        // vendor (`openai`), never under the gateway's provider name
        let upstream = MockServer::start().await;
        mount_transcript(&upstream).await;

        whisper(&upstream)
            .transcribe(
                request("whisper/whisper-1"),
                &context(Some(BillingMode::Byok), &[("openai", "byok-openai")]),
            )
            .await
            .unwrap();

        assert_eq!(authorization_sent(&upstream).await, vec!["Bearer byok-openai"]);
    }

    #[tokio::test]
    async fn byok_request_runs_on_the_callers_deepgram_key() {
        let upstream = MockServer::start().await;
        mount_transcript(&upstream).await;

        deepgram(&upstream)
            .transcribe(
                request("deepgram/nova-2"),
                &context(Some(BillingMode::Byok), &[("deepgram", "byok-deepgram")]),
            )
            .await
            .unwrap();

        assert_eq!(authorization_sent(&upstream).await, vec!["Token byok-deepgram"]);
    }

    #[tokio::test]
    async fn byok_request_without_a_key_is_a_400_before_any_upstream_call() {
        let upstream = MockServer::start().await;
        mount_transcript(&upstream).await;

        let err = whisper(&upstream)
            .transcribe(
                request("whisper/whisper-1"),
                &context(Some(BillingMode::Byok), &[("deepgram", "byok-other")]),
            )
            .await
            .unwrap_err();

        assert!(matches!(err, SttError::InvalidRequest(_)), "{err:?}");
        assert_eq!(err.status_code(), axum::http::StatusCode::BAD_REQUEST);
        assert!(upstream.received_requests().await.unwrap_or_default().is_empty());
    }

    #[tokio::test]
    async fn managed_request_runs_on_the_configured_key() {
        let upstream = MockServer::start().await;
        mount_transcript(&upstream).await;

        whisper(&upstream)
            .transcribe(
                request("whisper/whisper-1"),
                &context(Some(BillingMode::Managed), &[("whisper", "byok-ignored")]),
            )
            .await
            .unwrap();

        assert_eq!(authorization_sent(&upstream).await, vec!["Bearer configured-key"]);
    }

    #[tokio::test]
    async fn request_without_a_billing_identity_runs_on_the_configured_key() {
        let upstream = MockServer::start().await;
        mount_transcript(&upstream).await;

        whisper(&upstream)
            .transcribe(request("whisper/whisper-1"), &context(None, &[]))
            .await
            .unwrap();

        assert_eq!(authorization_sent(&upstream).await, vec!["Bearer configured-key"]);
    }

    /// A multipart transcription upload of `audio_bytes` through the real route
    fn upload(audio_bytes: usize) -> http::Request<axum::body::Body> {
        let boundary = "synapse-test-boundary";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper/whisper-1\r\n\
                 --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
                 Content-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend(std::iter::repeat_n(0u8, audio_bytes));
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        http::Request::post("/v1/audio/transcriptions")
            .header(
                http::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(axum::body::Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn an_upload_above_the_2_mib_default_is_accepted() {
        use tower::ServiceExt;

        let upstream = MockServer::start().await;
        mount_transcript(&upstream).await;
        let router = crate::endpoint_router().with_state(std::sync::Arc::new(whisper(&upstream)));

        // 3 MiB of audio: over axum's 2 MiB default, under the 32 MiB limit
        let audio_bytes = 3 << 20;
        let response = router.oneshot(upload(audio_bytes)).await.unwrap();

        assert_eq!(response.status(), http::StatusCode::OK);
        let received = upstream.received_requests().await.unwrap_or_default();
        assert_eq!(received.len(), 1);
        assert!(
            received[0].body.len() > audio_bytes,
            "the whole file reached the provider"
        );
    }

    #[tokio::test]
    async fn an_upload_above_32_mib_is_refused_before_any_upstream_call() {
        use tower::ServiceExt;

        let upstream = MockServer::start().await;
        mount_transcript(&upstream).await;
        let router = crate::endpoint_router().with_state(std::sync::Arc::new(whisper(&upstream)));

        let response = router.oneshot(upload((32 << 20) + 1)).await.unwrap();

        assert!(response.status().is_client_error(), "{}", response.status());
        assert!(upstream.received_requests().await.unwrap_or_default().is_empty());
    }
}

#[cfg(all(test, feature = "billing"))]
mod spend_tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use secrecy::SecretString;
    use synapse_billing::AetherClient;
    use synapse_core::{BillingIdentity, BillingMode, MarginPolicy, Modality, ServedUsage, UsageReportSink};
    use wiremock::matchers::{method, path, path_regex};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::Server;
    use crate::provider::whisper::WhisperProvider;
    use crate::request::RequestContext;
    use crate::types::TranscriptionRequest;

    /// The gateway's own product with a 1.3 margin on `openai`, the vendor
    /// Whisper calls, and none on the provider's configured name
    fn server(upstream: &MockServer, aether: &MockServer) -> Server {
        let client = AetherClient::new(
            reqwest::Url::parse(&format!("{}/", aether.uri())).unwrap(),
            SecretString::from("aether-key".to_owned()),
        )
        .unwrap();

        Server {
            providers: vec![Box::new(WhisperProvider::new(
                "whisper".to_owned(),
                SecretString::from("configured-key".to_owned()),
                Some(format!("{}/v1", upstream.uri())),
            ))],
            usage_recorder: None,
            billing_client: Some(client),
            margins: MarginPolicy {
                default_app_id: "synapse".to_owned(),
                provider_margins: HashMap::from([("openai".to_owned(), 1.3)]),
                ..MarginPolicy::default()
            },
        }
    }

    fn context(reports: &Arc<Mutex<Vec<ServedUsage>>>) -> RequestContext {
        let (mut parts, ()) = http::Request::new(()).into_parts();
        let sink_reports = Arc::clone(reports);
        parts.extensions.insert(UsageReportSink::new(move |usage| {
            sink_reports.lock().unwrap().push(usage);
        }));
        RequestContext {
            parts,
            api_key: None,
            client_identity: None,
            authentication: synapse_core::Authentication::default(),
            billing_identity: Some(BillingIdentity {
                app_id: "synapse".to_owned(),
                entity_type: "user".to_owned(),
                entity_id: "usr_1".to_owned(),
                mode: BillingMode::Managed,
                plan: Some("enterprise".to_owned()),
            }),
            provider_keys: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn a_free_account_on_the_wallet_is_refused_with_402_before_the_provider_is_called() {
        let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "text": "hello" })))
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
        let mut server = server(&upstream, &aether);
        server.billing_client = server
            .billing_client
            .map(|client| client.with_paying_customer_gate(synapse_billing::PayingCustomerGate::new()));
        let request = TranscriptionRequest {
            audio: vec![0; 160_000],
            filename: "a.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            model: "whisper/whisper-1".to_owned(),
            language: None,
            prompt: None,
            response_format: None,
            temperature: None,
        };

        let err = server
            .transcribe(request, &context(&Arc::new(Mutex::new(Vec::new()))))
            .await
            .unwrap_err();

        assert!(matches!(err, crate::error::SttError::PaymentRequired));
        assert_eq!(err.status_code(), axum::http::StatusCode::PAYMENT_REQUIRED);
        assert_eq!(err.error_type(), "payment_required");
    }

    // 160,000 bytes is 10 seconds of audio: $0.001 upstream, $0.0013 at the
    // `openai` margin. Resolved by the configured name `whisper` it was
    // charged $0.001
    #[tokio::test]
    async fn transcription_is_marked_up_by_its_vendor_and_reported_as_charged() {
        let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "text": "hello" })))
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/credits/.+/holds$"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 10.0 })),
            )
            .mount(&aether)
            .await;
        Mock::given(method("POST"))
            .and(path("/credits/synapse/user/usr_1/holds/settle"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "success": true })))
            .expect(1)
            .mount(&aether)
            .await;

        let reports = Arc::new(Mutex::new(Vec::new()));
        let request = TranscriptionRequest {
            audio: vec![0; 160_000],
            filename: "a.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            model: "whisper/whisper-1".to_owned(),
            language: None,
            prompt: None,
            response_format: None,
            temperature: None,
        };
        server(&upstream, &aether)
            .transcribe(request, &context(&reports))
            .await
            .unwrap();

        let deducts = aether.received_requests().await.unwrap();
        let deduct = deducts
            .iter()
            .find(|r| r.url.path().ends_with("/holds/settle"))
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&deduct.body).unwrap();
        assert_eq!(body["amount"], 0.0013);
        assert_eq!(body["referenceType"], "transcription");

        let reports = std::mem::take(&mut *reports.lock().unwrap());
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].modality, Modality::Transcription);
        assert_eq!(reports[0].model, "whisper-1");
        assert_eq!(reports[0].input_tokens, 160_000);
        assert!((reports[0].charged_usd - 0.0013).abs() < 1e-12);
    }

    fn upload(model: &str, audio_bytes: usize) -> TranscriptionRequest {
        TranscriptionRequest {
            audio: vec![0; audio_bytes],
            filename: "a.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            model: model.to_owned(),
            language: None,
            prompt: None,
            response_format: Some("text".to_owned()),
            temperature: None,
        }
    }

    /// Serve `request` on a funded wallet with the provider answering `body`,
    /// and return the amount deducted and the provider's received request
    async fn charged(request: TranscriptionRequest, body: serde_json::Value) -> (f64, Vec<u8>) {
        let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/credits/.+/holds$"))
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

        let response = server(&upstream, &aether)
            .transcribe(request, &context(&Arc::new(Mutex::new(Vec::new()))))
            .await
            .unwrap();
        assert_eq!(response.text, "hello");

        let deducts = aether.received_requests().await.unwrap();
        let deduct = deducts
            .iter()
            .find(|r| r.url.path().ends_with("/holds/settle"))
            .unwrap();
        let charge: serde_json::Value = serde_json::from_slice(&deduct.body).unwrap();
        let sent = upstream.received_requests().await.unwrap().remove(0).body;
        (charge["amount"].as_f64().unwrap(), sent)
    }

    // The upload estimates 10 seconds, but the provider reports a minute of
    // audio: $0.006 upstream, $0.0078 at the `openai` margin
    #[tokio::test]
    async fn whisper_is_charged_on_the_duration_it_reports_not_the_upload_size() {
        let (amount, sent) = charged(
            upload("whisper/whisper-1", 160_000),
            serde_json::json!({ "text": "hello", "duration": 60.0 }),
        )
        .await;

        assert!((amount - 0.0078).abs() < 1e-12, "{amount}");
        let sent = String::from_utf8_lossy(&sent);
        assert!(sent.contains("verbose_json"), "whisper-1 is asked for its duration");
        assert!(
            !sent.contains("\r\n\r\ntext\r\n"),
            "the caller's non-JSON format is not forwarded"
        );
    }

    // 100,000 audio tokens at $3/M plus 1,000 output tokens at $5/M are
    // $0.305 upstream, $0.3965 at the `openai` margin
    #[tokio::test]
    async fn gpt_4o_mini_transcribe_is_charged_on_the_tokens_it_reports() {
        let (amount, sent) = charged(
            upload("whisper/gpt-4o-mini-transcribe", 16_000),
            serde_json::json!({
                "text": "hello",
                "usage": {
                    "type": "tokens",
                    "input_tokens": 100_000,
                    "input_token_details": { "audio_tokens": 100_000, "text_tokens": 0 },
                    "output_tokens": 1000,
                    "total_tokens": 101_000
                }
            }),
        )
        .await;

        assert!((amount - 0.3965).abs() < 1e-12, "{amount}");
        assert!(!String::from_utf8_lossy(&sent).contains("verbose_json"));
    }

    #[tokio::test]
    async fn managed_transcription_on_an_unpriced_model_is_refused_before_billing_or_the_provider() {
        let (upstream, aether) = (MockServer::start().await, MockServer::start().await);
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "text": "hello" })))
            .expect(0)
            .mount(&upstream)
            .await;
        Mock::given(path_regex(r"^/(credits|usage|entitlements)/"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&aether)
            .await;
        let mut server = server(&upstream, &aether);
        server
            .providers
            .push(Box::new(crate::provider::deepgram::DeepgramProvider::new(
                "deepgram".to_owned(),
                SecretString::from("configured-key".to_owned()),
                Some(upstream.uri()),
            )));
        let reports = Arc::new(Mutex::new(Vec::new()));

        for model in ["whisper/whisper-large-v3", "deepgram/nova-2"] {
            let err = server
                .transcribe(upload(model, 16_000), &context(&reports))
                .await
                .unwrap_err();

            assert!(matches!(err, crate::error::SttError::ModelNotPriced { .. }), "{err:?}");
            assert_eq!(err.status_code(), axum::http::StatusCode::BAD_REQUEST);
        }
        assert!(reports.lock().unwrap().is_empty());
    }
}
