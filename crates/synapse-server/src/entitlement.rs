use std::sync::Arc;

use axum::extract::Request;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use http::StatusCode;
use synapse_billing::AetherClient;
use synapse_config::{BillingConfig, FailMode};
use synapse_core::{BillingIdentity, TokenLimits};

use crate::entitlement_cache::{CachedEntitlement, CachedTokenLimits, CachedUsageCheck, EntitlementCache, Scope};

/// Shared state for the entitlement middleware
#[derive(Clone)]
pub struct EntitlementState {
    client: Arc<AetherClient>,
    config: BillingConfig,
    cache: EntitlementCache,
}

impl EntitlementState {
    /// Create new entitlement state
    pub fn new(client: AetherClient, config: BillingConfig) -> Self {
        let cache = EntitlementCache::new(config.entitlement_cache_ttl_secs);

        Self {
            client: Arc::new(client),
            config,
            cache,
        }
    }

    /// Get a clone of the entitlement cache for sharing with other components
    pub(crate) fn cache(&self) -> EntitlementCache {
        self.cache.clone()
    }
}

/// Middleware that enforces entitlements and usage limits before processing
///
/// 1. Checks `api_access` entitlement → 403 if denied
/// 2. Checks modality entitlement if the route requires one → 403 if denied
/// 3. Checks usage limit for `requests` meter → 429 if exceeded
/// 4. Checks usage limit for `input_tokens` meter → 429 if exceeded
/// 5. Checks usage limit for `output_tokens` meter → 429 if exceeded
/// 6. Resolves per-request token limits from entitlements → sets `TokenLimits` extension
pub async fn entitlement_middleware(state: EntitlementState, mut request: Request, next: Next) -> Response {
    let Some(identity) = request.extensions().get::<BillingIdentity>() else {
        // No billing identity: request is unauthenticated or on a public path;
        // auth middleware already passed it through, so skip entitlement checks
        return next.run(request).await;
    };

    let scope = Scope::of(identity);
    let path = request.uri().path().to_owned();

    // 1. Check api_access entitlement
    match check_entitlement(&state, &scope, &state.config.api_access_feature_key).await {
        Ok(true) => {}
        Ok(false) => {
            let err = synapse_billing::BillingError::EntitlementDenied {
                feature_key: state.config.api_access_feature_key.clone(),
            };
            return (StatusCode::FORBIDDEN, err.to_string()).into_response();
        }
        Err(e) => {
            return handle_aether_error(&state.config.fail_mode, e, request, next).await;
        }
    }

    // 2. Check modality entitlement if the route requires one
    if let Some(feature_key) = state.config.modality_feature_key(&path) {
        match check_entitlement(&state, &scope, feature_key).await {
            Ok(true) => {}
            Ok(false) => {
                let err = synapse_billing::BillingError::EntitlementDenied {
                    feature_key: feature_key.to_string(),
                };
                return (StatusCode::FORBIDDEN, err.to_string()).into_response();
            }
            Err(e) => {
                return handle_aether_error(&state.config.fail_mode, e, request, next).await;
            }
        }
    }

    // 3. Check requests usage limit
    match check_usage(&state, &scope, &state.config.meters.requests, 1.0).await {
        Ok(true) => {}
        Ok(false) => {
            let err = synapse_billing::BillingError::UsageLimitExceeded {
                meter_key: state.config.meters.requests.clone(),
            };
            return (StatusCode::TOO_MANY_REQUESTS, err.to_string()).into_response();
        }
        Err(e) => {
            return handle_aether_error(&state.config.fail_mode, e, request, next).await;
        }
    }

    // 4. Check input tokens usage limit
    // Uses 0.0 because we can't predict token count pre-request; a user who
    // exceeds their limit mid-request gets blocked on the next request
    match check_usage(&state, &scope, &state.config.meters.input_tokens, 0.0).await {
        Ok(true) => {}
        Ok(false) => {
            let err = synapse_billing::BillingError::UsageLimitExceeded {
                meter_key: state.config.meters.input_tokens.clone(),
            };
            return (StatusCode::TOO_MANY_REQUESTS, err.to_string()).into_response();
        }
        Err(e) => {
            return handle_aether_error(&state.config.fail_mode, e, request, next).await;
        }
    }

    // 5. Check output tokens usage limit
    match check_usage(&state, &scope, &state.config.meters.output_tokens, 0.0).await {
        Ok(true) => {}
        Ok(false) => {
            let err = synapse_billing::BillingError::UsageLimitExceeded {
                meter_key: state.config.meters.output_tokens.clone(),
            };
            return (StatusCode::TOO_MANY_REQUESTS, err.to_string()).into_response();
        }
        Err(e) => {
            return handle_aether_error(&state.config.fail_mode, e, request, next).await;
        }
    }

    // 6. Resolve per-request token limits from entitlements so that the
    //    guardrails middleware can enforce tier-specific caps
    let token_limits = resolve_token_limits(&state, &scope).await;
    request.extensions_mut().insert(token_limits);

    next.run(request).await
}

/// Check an entitlement by feature key, using cache when available
async fn check_entitlement(
    state: &EntitlementState,
    scope: &Scope<'_>,
    feature_key: &str,
) -> Result<bool, synapse_billing::BillingError> {
    // Check cache first
    if let Some(cached) = state.cache.get_entitlement(scope, feature_key) {
        return Ok(cached.has_access);
    }

    // Cache miss, call Aether
    let response = state
        .client
        .check_entitlement(scope.app_id, scope.entity_type, scope.entity_id, feature_key)
        .await?;

    // Only cache positive results so plan upgrades take effect immediately
    // rather than being blocked for up to cache TTL seconds
    if response.has_access {
        state.cache.put_entitlement(
            scope,
            feature_key,
            CachedEntitlement {
                has_access: true,
                version: response.entitlement_version,
            },
        );
    }

    Ok(response.has_access)
}

/// Check a usage meter limit, using cache when available
async fn check_usage(
    state: &EntitlementState,
    scope: &Scope<'_>,
    meter_key: &str,
    additional_usage: f64,
) -> Result<bool, synapse_billing::BillingError> {
    // Check cache first
    if let Some(cached) = state.cache.get_usage(scope, meter_key) {
        return Ok(cached.allowed);
    }

    // Cache miss, call Aether
    let response = state
        .client
        .check_usage(
            scope.app_id,
            scope.entity_type,
            scope.entity_id,
            meter_key,
            additional_usage,
        )
        .await?;

    // Cache both positive and negative results. Positive results use the
    // full TTL; negative results use a short TTL (5s) to prevent thundering
    // herd on rate-limited users while allowing limit resets to propagate.
    state.cache.put_usage(
        scope,
        meter_key,
        CachedUsageCheck {
            allowed: response.allowed,
        },
    );

    Ok(response.allowed)
}

/// Entitlement feature key for per-request input token limit
const MAX_INPUT_TOKENS_KEY: &str = "max_input_tokens_per_request";
/// Entitlement feature key for per-request output token limit
const MAX_OUTPUT_TOKENS_KEY: &str = "max_output_tokens_per_request";

/// Token limits to apply when Aether is unreachable. Under `Degraded` (the
/// default) this is the tight emergency ceiling so an outage cannot become
/// unbounded spend; under `Open` (and `Closed`, which never reaches the fallback
/// because the gate rejects first) it is the full free-tier allowance.
fn fallback_token_limits(fail_mode: &FailMode) -> TokenLimits {
    if *fail_mode == FailMode::Degraded {
        TokenLimits::EMERGENCY
    } else {
        TokenLimits::FREE_TIER
    }
}

/// Resolve per-request token limits from Aether entitlements
///
/// Falls back to emergency/free-tier defaults (per fail mode) when Aether is
/// unreachable or the entitlement values are missing
async fn resolve_token_limits(state: &EntitlementState, scope: &Scope<'_>) -> TokenLimits {
    // Check cache first
    if let Some(cached) = state.cache.get_token_limits(scope) {
        return cached.limits;
    }

    // Fetch all entitlements from Aether
    let limits = match state
        .client
        .get_entitlements(scope.app_id, scope.entity_type, scope.entity_id)
        .await
    {
        Ok(response) => {
            let max_input = extract_usize_entitlement(&response.entitlements, MAX_INPUT_TOKENS_KEY)
                .unwrap_or(TokenLimits::FREE_TIER.max_input_tokens);
            let max_output = extract_usize_entitlement(&response.entitlements, MAX_OUTPUT_TOKENS_KEY)
                .unwrap_or(TokenLimits::FREE_TIER.max_output_tokens);

            TokenLimits {
                max_input_tokens: max_input,
                max_output_tokens: max_output,
            }
        }
        Err(e) => {
            // Aether is unreachable. Under Degraded (the default) clamp to the
            // emergency ceiling so outage spend is bounded; otherwise fall back
            // to full free-tier limits. Error-level: a fallback means Aether is
            // down and spend is running on defaults, not real entitlements.
            let limits = fallback_token_limits(&state.config.fail_mode);
            tracing::error!(
                error = %e,
                fail_mode = ?state.config.fail_mode,
                ?limits,
                "failed to fetch entitlements for token limits, using fallback limits"
            );
            limits
        }
    };

    // Cache the result
    state
        .cache
        .put_token_limits(scope, CachedTokenLimits { limits: limits.clone() });

    limits
}

/// Extract a numeric entitlement value as `usize`
fn extract_usize_entitlement(entitlements: &[synapse_billing::types::EntitlementEntry], key: &str) -> Option<usize> {
    entitlements.iter().find(|e| e.feature_key == key).and_then(|e| {
        e.value.as_ref().and_then(|v| match v {
            serde_json::Value::Number(n) => n.as_u64().and_then(|n| usize::try_from(n).ok()),
            serde_json::Value::String(s) => s.parse::<usize>().ok(),
            _ => None,
        })
    })
}

/// Handle an Aether communication error based on fail mode
async fn handle_aether_error(
    fail_mode: &FailMode,
    error: synapse_billing::BillingError,
    request: Request,
    next: Next,
) -> Response {
    match serve_without_aether(fail_mode, &error, request) {
        Ok(request) => next.run(request).await,
        Err(response) => *response,
    }
}

/// Decide how a request is served when Aether is unreachable
///
/// A request let through (`Degraded` or `Open`) carries the fallback token
/// limits for its fail mode, so the guardrails middleware clamps its tokens
/// exactly as it would a request whose entitlements resolved. Without them a
/// degraded request would skip the emergency ceiling entirely, since the
/// limits are otherwise only resolved after every entitlement check passes
fn serve_without_aether(
    fail_mode: &FailMode,
    error: &synapse_billing::BillingError,
    mut request: Request,
) -> Result<Request, Box<Response>> {
    match fail_mode {
        FailMode::Degraded => {
            // Alert-level: a degraded serve means Aether is down and spend is
            // running on the emergency ceiling, not real entitlements.
            tracing::error!(
                error = %error,
                "Aether unreachable, allowing request through under emergency token cap (degraded mode)"
            );
            request.extensions_mut().insert(fallback_token_limits(fail_mode));
            Ok(request)
        }
        FailMode::Open => {
            tracing::warn!(
                error = %error,
                "Aether unreachable, allowing request through (fail-open mode)"
            );
            request.extensions_mut().insert(fallback_token_limits(fail_mode));
            Ok(request)
        }
        FailMode::Closed => {
            tracing::error!(
                error = %error,
                "Aether unreachable, rejecting request (fail-closed mode)"
            );
            Err(Box::new(
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    synapse_core::BILLING_UNAVAILABLE_MESSAGE,
                )
                    .into_response(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_clamps_to_emergency_under_degraded() {
        assert_eq!(fallback_token_limits(&FailMode::Degraded), TokenLimits::EMERGENCY);
    }

    #[test]
    fn fallback_uses_free_tier_under_open() {
        assert_eq!(fallback_token_limits(&FailMode::Open), TokenLimits::FREE_TIER);
    }

    #[test]
    fn fallback_uses_free_tier_under_closed() {
        assert_eq!(fallback_token_limits(&FailMode::Closed), TokenLimits::FREE_TIER);
    }

    fn outage() -> synapse_billing::BillingError {
        synapse_billing::BillingError::CircuitOpen
    }

    #[test]
    fn a_degraded_serve_carries_the_emergency_token_limits() {
        let request = serve_without_aether(&FailMode::Degraded, &outage(), Request::new(axum::body::Body::empty()))
            .expect("degraded serves the request");

        assert_eq!(request.extensions().get::<TokenLimits>(), Some(&TokenLimits::EMERGENCY));
    }

    #[test]
    fn an_open_serve_carries_the_free_tier_token_limits() {
        let request = serve_without_aether(&FailMode::Open, &outage(), Request::new(axum::body::Body::empty()))
            .expect("open serves the request");

        assert_eq!(request.extensions().get::<TokenLimits>(), Some(&TokenLimits::FREE_TIER));
    }

    #[test]
    fn a_closed_outage_is_refused_with_503() {
        let response = serve_without_aether(&FailMode::Closed, &outage(), Request::new(axum::body::Body::empty()))
            .expect_err("closed refuses the request");

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
}
