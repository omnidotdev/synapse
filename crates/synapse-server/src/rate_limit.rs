use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::Request;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use http::StatusCode;
use synapse_core::BillingIdentity;
use synapse_ratelimit::RequestLimiter;

/// Requests in flight per billing identity, capped per gateway replica
#[derive(Debug)]
pub struct ConcurrencyLimiter {
    max: u32,
    in_flight: Arc<Mutex<HashMap<String, u32>>>,
}

/// One admitted request, released when the response body is finished or
/// dropped (a streamed response holds it until the stream ends)
#[derive(Debug)]
pub struct InFlight {
    key: String,
    in_flight: Arc<Mutex<HashMap<String, u32>>>,
}

impl ConcurrencyLimiter {
    /// Allow at most `max` requests in flight per identity
    pub fn new(max: u32) -> Self {
        Self {
            max: max.max(1),
            in_flight: Arc::default(),
        }
    }

    /// Admit one request for `key`, or `None` when it already has the
    /// maximum in flight
    pub fn try_acquire(&self, key: &str) -> Option<InFlight> {
        let mut in_flight = self.in_flight.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = in_flight.entry(key.to_owned()).or_insert(0);
        let admitted = *count < self.max;
        if admitted {
            *count += 1;
        }
        drop(in_flight);
        if !admitted {
            return None;
        }
        Some(InFlight {
            key: key.to_owned(),
            in_flight: Arc::clone(&self.in_flight),
        })
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut in_flight = self.in_flight.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = in_flight.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                in_flight.remove(&self.key);
            }
        }
    }
}

/// The rate limiting key of an authenticated request: its billing identity
fn entity_key(request: &Request) -> Option<String> {
    request
        .extensions()
        .get::<BillingIdentity>()
        .map(|identity| format!("{}:{}:{}", identity.app_id, identity.entity_type, identity.entity_id))
}

/// Rate limiting middleware using an Arc-wrapped limiter
///
/// Runs after authentication, so an authenticated request is limited per
/// billing identity (rate and concurrency) and an unauthenticated one per IP,
/// both under the global limit
pub async fn rate_limit_middleware_arc(
    limiter: Arc<RequestLimiter>,
    concurrency: Option<Arc<ConcurrencyLimiter>>,
    request: Request,
    next: Next,
) -> Response {
    // Check global rate limit
    if let Err(e) = limiter.check_global().await {
        return rate_limit_response(&e);
    }

    // An unauthenticated request is limited per IP. An authenticated one is
    // limited per billing identity instead: products call from their own
    // servers, so one IP carries every user of a product and a per-IP limit
    // would let one user lock the rest out
    let Some(entity) = entity_key(&request) else {
        if let Some(ip) = extract_client_ip(&request)
            && let Err(e) = limiter.check_ip(&ip).await
        {
            return rate_limit_response(&e);
        }
        return next.run(request).await;
    };

    if let Err(e) = limiter.check_entity(&entity).await {
        return rate_limit_response(&e);
    }

    let Some(concurrency) = concurrency else {
        return next.run(request).await;
    };
    let Some(admitted) = concurrency.try_acquire(&entity) else {
        tracing::warn!(entity = %entity, "concurrent request limit reached");
        return too_many_in_flight();
    };

    // Hold the slot until the body is finished, so a stream counts for its
    // whole length
    let (parts, body) = next.run(request).await.into_parts();
    let body = Body::from_stream(body.into_data_stream().map(move |chunk| {
        let _ = &admitted;
        chunk
    }));
    Response::from_parts(parts, body)
}

fn too_many_in_flight() -> Response {
    let body = serde_json::json!({
        "error": {
            "type": "rate_limited",
            "message": "too many requests in progress for this account, wait for one to finish and try again",
        }
    });
    let mut response = (StatusCode::TOO_MANY_REQUESTS, axum::Json(body)).into_response();
    response
        .headers_mut()
        .insert("retry-after", http::HeaderValue::from_static("1"));
    response
}

fn extract_client_ip(request: &Request) -> Option<String> {
    // Try X-Forwarded-For: use the rightmost (last) IP, which is added by the
    // nearest trusted proxy and cannot be spoofed by the client
    if let Some(forwarded) = request.headers().get("x-forwarded-for")
        && let Ok(val) = forwarded.to_str()
        && let Some(last) = val.rsplit(',').next()
    {
        return Some(last.trim().to_string());
    }

    // Try X-Real-IP
    if let Some(real_ip) = request.headers().get("x-real-ip")
        && let Ok(val) = real_ip.to_str()
    {
        return Some(val.trim().to_string());
    }

    None
}

fn rate_limit_response(error: &synapse_ratelimit::RateLimitError) -> Response {
    match error {
        synapse_ratelimit::RateLimitError::Exceeded { retry_after } => {
            let body = serde_json::json!({
                "error": {
                    "type": "rate_limited",
                    "message": format!("rate limit exceeded, retry after {retry_after}s"),
                }
            });

            let mut response = (StatusCode::TOO_MANY_REQUESTS, axum::Json(body)).into_response();

            if let Ok(val) = retry_after.to_string().parse() {
                response.headers_mut().insert("retry-after", val);
            }

            response
        }
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "rate limiter error").into_response(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::Router;
    use axum::body::Body;
    use axum::routing::get;
    use http::{Request as HttpRequest, StatusCode};
    use synapse_config::{RateLimitConfig, RequestRateLimit};
    use synapse_core::{BillingIdentity, BillingMode};
    use tower::ServiceExt;

    use super::{ConcurrencyLimiter, rate_limit_middleware_arc};

    fn limit(requests: u32) -> RequestRateLimit {
        RequestRateLimit {
            requests,
            window: "1m".to_owned(),
        }
    }

    fn router(config: &RateLimitConfig, concurrency: Option<Arc<ConcurrencyLimiter>>) -> Router {
        let limiter = Arc::new(synapse_ratelimit::create_request_limiter(config).unwrap());
        Router::new()
            .route("/", get(|| async { "ok" }))
            .layer(axum::middleware::from_fn(move |req, next| {
                let limiter = Arc::clone(&limiter);
                let concurrency = concurrency.clone();
                async move { rate_limit_middleware_arc(limiter, concurrency, req, next).await }
            }))
    }

    fn config(global: u32, per_ip: u32, per_entity: u32) -> RateLimitConfig {
        RateLimitConfig {
            storage: synapse_config::RateLimitStorage::Memory,
            global: Some(limit(global)),
            per_ip: Some(limit(per_ip)),
            per_entity: Some(limit(per_entity)),
            max_concurrent_per_entity: None,
            tokens: None,
        }
    }

    /// A request from `entity` (authenticated) or anonymous, all from one IP
    fn request(entity: Option<&str>) -> HttpRequest<Body> {
        let mut request = HttpRequest::builder()
            .uri("/")
            .header("x-forwarded-for", "10.0.0.1")
            .body(Body::empty())
            .unwrap();
        if let Some(entity) = entity {
            request.extensions_mut().insert(BillingIdentity {
                app_id: "beacon".to_owned(),
                entity_type: "organization".to_owned(),
                entity_id: entity.to_owned(),
                mode: BillingMode::Managed,
                plan: None,
            });
        }
        request
    }

    async fn status(router: &Router, entity: Option<&str>) -> StatusCode {
        router.clone().oneshot(request(entity)).await.unwrap().status()
    }

    #[tokio::test]
    async fn one_account_over_its_limit_does_not_block_another_on_the_same_ip() {
        let router = router(&config(1000, 2, 3), None);

        for _ in 0..3 {
            assert_eq!(status(&router, Some("org_a")).await, StatusCode::OK);
        }
        let refused = router.clone().oneshot(request(Some("org_a"))).await.unwrap();
        assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(refused.headers().contains_key("retry-after"));

        // Same IP, different account: its own budget, and the per-IP limit
        // (2) does not apply to authenticated requests
        for _ in 0..3 {
            assert_eq!(status(&router, Some("org_b")).await, StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn anonymous_requests_keep_the_per_ip_limit() {
        let router = router(&config(1000, 2, 100), None);

        assert_eq!(status(&router, None).await, StatusCode::OK);
        assert_eq!(status(&router, None).await, StatusCode::OK);
        assert_eq!(status(&router, None).await, StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn the_global_limit_is_a_ceiling_over_every_account() {
        let router = router(&config(4, 100, 100), None);

        for entity in ["org_a", "org_b", "org_c", "org_d"] {
            assert_eq!(status(&router, Some(entity)).await, StatusCode::OK);
        }
        assert_eq!(status(&router, Some("org_e")).await, StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn the_concurrency_cap_holds_a_slot_until_the_body_is_dropped() {
        let concurrency = Arc::new(ConcurrencyLimiter::new(1));
        let router = router(&config(1000, 100, 100), Some(Arc::clone(&concurrency)));

        let first = router.clone().oneshot(request(Some("org_a"))).await.unwrap();
        assert_eq!(first.status(), StatusCode::OK);

        // The first body is still open, so the account is at its cap
        assert_eq!(status(&router, Some("org_a")).await, StatusCode::TOO_MANY_REQUESTS);
        // Another account is unaffected
        let other = router.clone().oneshot(request(Some("org_b"))).await.unwrap();
        assert_eq!(other.status(), StatusCode::OK);

        drop(first);
        let again = router.clone().oneshot(request(Some("org_a"))).await.unwrap();
        assert_eq!(again.status(), StatusCode::OK);
        drop((other, again));
    }
}
