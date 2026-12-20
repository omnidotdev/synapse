//! Opt-in AI training sample capture and erasure
//!
//! Products forward their end user's own Gatekeeper token in
//! `x-omni-user-token`. The token is always stripped from the request before
//! anything else sees it (so it is never forwarded upstream, logged, or
//! stored) and, when capture is enabled, kept as a request extension for the
//! completion handlers. A successful exchange is then verified and written
//! in the background only when the token proves the user turned on "Help
//! improve Omni's AI"; the erasure webhook deletes a user's samples when
//! they turn it off or delete their account

mod consent;
mod jwt;
mod sample;
mod service;
mod store;
mod webhook;

use std::sync::Arc;

use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;
use secrecy::SecretString;
use synapse_config::AiSamplesConfig;
use synapse_llm::capture::{SampleSink, USER_TOKEN_HEADER, UserToken};

pub use store::{MemorySampleStore, S3SampleStore, SampleStore, StoreError};
pub(crate) use webhook::{
    ERASURE_WEBHOOK_PATH, ErasureState, MIN_SECOND_PASS_DELAY, SWEEP_INTERVAL, erasure_webhook_handler,
    second_pass_delay, spawn_erasure_sweeper,
};

/// Longest user token accepted
const MAX_TOKEN_LEN: usize = 8192;

/// Capture and erasure, as configured
pub(crate) struct AiSamples {
    /// Installed on the LLM state when capture is enabled
    pub sink: Option<Arc<dyn SampleSink>>,
    /// State of the erasure webhook
    pub erasure: ErasureState,
}

impl AiSamples {
    /// Set up capture and erasure from `config`, writing to `store_override`
    /// instead of the configured bucket when given
    ///
    /// Capture needs storage, the identity provider, the erasure webhook
    /// secret (a sample is never kept that could not be erased on request),
    /// and the products it may capture for. Anything missing disables it
    /// with one warning; the gateway always boots
    pub fn setup(config: Option<&AiSamplesConfig>, store_override: Option<Arc<dyn SampleStore>>) -> Self {
        let disabled = Self {
            sink: None,
            erasure: ErasureState {
                secret: None,
                store: None,
                consent: None,
                second_pass_delay: MIN_SECOND_PASS_DELAY,
            },
        };
        let Some(config) = config else {
            tracing::warn!("AI_SAMPLES_S3_BUCKET not set, AI training sample capture disabled");
            return disabled;
        };

        let store = store_override.or_else(|| configured_store(&config.storage));
        // Recorded second erasure passes run whenever storage is reachable,
        // including ones recorded before a restart
        if let Some(ref store) = store {
            spawn_erasure_sweeper(Arc::clone(store), SWEEP_INTERVAL);
        }

        let secret = config.has_webhook_secret().then(|| config.webhook_secret.clone());
        if store.is_some() && secret.is_none() {
            tracing::warn!("AI_SAMPLES_WEBHOOK_SECRET not set, AI training sample capture disabled");
        }

        let consent = if config.gatekeeper_url.trim().is_empty() {
            if store.is_some() && secret.is_some() {
                tracing::warn!("GATEKEEPER_URL not set, AI training sample capture disabled");
            }
            None
        } else {
            match consent::ConsentResolver::new(config) {
                Ok(resolver) => Some(Arc::new(resolver)),
                Err(e) => {
                    tracing::warn!(error = %e, "AI training sample capture disabled");
                    None
                }
            }
        };

        let app_ids = config.capture_app_ids();
        if app_ids.is_empty() && store.is_some() && secret.is_some() && consent.is_some() {
            tracing::warn!("AI_SAMPLES_APP_IDS not set, AI training sample capture disabled");
        }

        let sink: Option<Arc<dyn SampleSink>> = match (&store, &secret, &consent) {
            (Some(store), Some(_), Some(consent)) if !app_ids.is_empty() => {
                tracing::info!(
                    products = %app_ids.join(","),
                    "AI training sample capture enabled for consenting users"
                );
                Some(service::CaptureService::spawn(
                    Arc::clone(consent),
                    Arc::clone(store),
                    app_ids,
                    config.max_sample_bytes,
                ))
            }
            _ => None,
        };

        Self {
            sink,
            erasure: ErasureState {
                secret,
                store,
                consent,
                second_pass_delay: second_pass_delay(config.decision_cache_ttl_seconds),
            },
        }
    }
}

/// The configured bucket, `None` (with one warning) when a setting is
/// missing or unusable
fn configured_store(storage: &synapse_config::AiSamplesStorageConfig) -> Option<Arc<dyn SampleStore>> {
    if let Some(var) = storage.missing_setting() {
        tracing::warn!("{var} not set, AI training sample capture disabled");
        return None;
    }
    match S3SampleStore::new(storage) {
        Ok(store) => Some(Arc::new(store)),
        Err(e) => {
            tracing::warn!(error = %e, "AI training sample capture disabled");
            None
        }
    }
}

/// Strip the end user's token from every request, keeping it as a
/// [`UserToken`] extension when capture is enabled
///
/// Runs before the request context is built, so no header forwarding rule,
/// log line, or handler ever sees the header
pub(crate) async fn user_token_middleware(capture_enabled: bool, mut request: Request, next: Next) -> Response {
    let token = request.headers_mut().remove(USER_TOKEN_HEADER);
    if capture_enabled && let Some(token) = token.as_ref().and_then(|v| v.to_str().ok()).map(str::trim) {
        let token = token.strip_prefix("Bearer ").unwrap_or(token).trim();
        if !token.is_empty() && token.len() <= MAX_TOKEN_LEN {
            request
                .extensions_mut()
                .insert(UserToken::new(SecretString::from(token.to_owned())));
        }
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use axum::Router;
    use axum::body::Body;
    use axum::routing::get;
    use tower::ServiceExt;

    use super::*;

    async fn probe(capture_enabled: bool) -> (bool, bool) {
        let app = Router::new()
            .route(
                "/",
                get(|request: Request| async move {
                    let header_seen = request.headers().contains_key(USER_TOKEN_HEADER);
                    let token_kept = request.extensions().get::<UserToken>().is_some();
                    format!("{header_seen},{token_kept}")
                }),
            )
            .layer(axum::middleware::from_fn(move |req, next| {
                user_token_middleware(capture_enabled, req, next)
            }));
        let response = app
            .oneshot(
                http::Request::get("/")
                    .header(USER_TOKEN_HEADER, "eyJ.secret.token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        let (seen, kept) = body.split_once(',').unwrap();
        (seen == "true", kept == "true")
    }

    #[tokio::test]
    async fn the_token_header_never_reaches_handlers() {
        assert_eq!(probe(true).await, (false, true));
        assert_eq!(probe(false).await, (false, false));
    }

    #[tokio::test]
    async fn capture_needs_storage_identity_and_the_webhook_secret() {
        let store: Arc<dyn SampleStore> = Arc::new(MemorySampleStore::default());
        let full: AiSamplesConfig = serde_json::from_value(serde_json::json!({
            "gatekeeper_url": "http://127.0.0.1:9",
            "webhook_secret": "whsec",
            "app_ids": "facet"
        }))
        .unwrap();
        assert!(AiSamples::setup(Some(&full), Some(Arc::clone(&store))).sink.is_some());

        // No product to capture for: nothing is captured, erasure still works
        let no_products: AiSamplesConfig = serde_json::from_value(serde_json::json!({
            "gatekeeper_url": "http://127.0.0.1:9",
            "webhook_secret": "whsec"
        }))
        .unwrap();
        let setup = AiSamples::setup(Some(&no_products), Some(Arc::clone(&store)));
        assert!(setup.sink.is_none());
        assert!(setup.erasure.secret.is_some() && setup.erasure.store.is_some());
        assert!(AiSamples::setup(None, Some(Arc::clone(&store))).sink.is_none());
        assert!(AiSamples::setup(Some(&full), None).sink.is_none());

        let no_secret: AiSamplesConfig =
            serde_json::from_value(serde_json::json!({ "gatekeeper_url": "http://127.0.0.1:9" })).unwrap();
        let setup = AiSamples::setup(Some(&no_secret), Some(Arc::clone(&store)));
        assert!(setup.sink.is_none());
        assert!(setup.erasure.secret.is_none());

        let no_gatekeeper: AiSamplesConfig =
            serde_json::from_value(serde_json::json!({ "webhook_secret": "whsec" })).unwrap();
        let setup = AiSamples::setup(Some(&no_gatekeeper), Some(store));
        assert!(setup.sink.is_none());
        // Erasure still works without the identity provider
        assert!(setup.erasure.secret.is_some() && setup.erasure.store.is_some());
    }
}
