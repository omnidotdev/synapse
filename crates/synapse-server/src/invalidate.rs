use axum::Json;
use axum::extract::State;
use axum::response::IntoResponse;
use http::{HeaderMap, StatusCode};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use synapse_auth::ApiKeyResolver;

/// Constant-time string comparison to prevent timing side-channel attacks
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Shared state for the cache invalidation endpoint
#[derive(Clone)]
pub struct InvalidateState {
    pub resolver: ApiKeyResolver,
    pub gateway_secret: SecretString,
}

/// Request body for cache invalidation: the raw key, or its SHA-256 hex
/// digest (`keyHash`) for a caller that holds only the hash
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InvalidateBody {
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub key_hash: Option<String>,
}

/// Invalidate a cached API key resolution
pub async fn invalidate_key_handler(
    State(state): State<InvalidateState>,
    headers: HeaderMap,
    Json(body): Json<InvalidateBody>,
) -> impl IntoResponse {
    let secret = headers.get("x-gateway-secret").and_then(|v| v.to_str().ok());

    let expected = state.gateway_secret.expose_secret();
    let authorized = secret.is_some_and(|s| constant_time_eq(s, expected));
    if !authorized {
        return StatusCode::UNAUTHORIZED;
    }

    match (body.key.as_deref(), body.key_hash.as_deref()) {
        (Some(key), _) if !key.is_empty() => state.resolver.invalidate(key),
        (_, Some(hash)) if is_sha256_hex(hash) => state.resolver.invalidate_hash(hash),
        _ => return StatusCode::BAD_REQUEST,
    }
    StatusCode::NO_CONTENT
}

/// Whether `value` is a SHA-256 hex digest (64 hex characters)
fn is_sha256_hex(value: &str) -> bool {
    let value = value.trim();
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use axum::Router;
    use axum::body::Body;
    use axum::routing::post;
    use http::{Request, StatusCode};
    use secrecy::SecretString;
    use synapse_auth::ApiKeyResolver;
    use tower::ServiceExt;

    use super::{InvalidateState, invalidate_key_handler};

    fn router() -> Router {
        let resolver = ApiKeyResolver::new(
            "http://127.0.0.1:9/".parse().unwrap(),
            SecretString::from("gw".to_owned()),
            Duration::from_secs(60),
            10,
            false,
        )
        .unwrap();
        Router::new()
            .route("/internal/invalidate-key", post(invalidate_key_handler))
            .with_state(InvalidateState {
                resolver,
                gateway_secret: SecretString::from("gw".to_owned()),
            })
    }

    async fn call(secret: Option<&str>, body: serde_json::Value) -> StatusCode {
        let mut request = Request::post("/internal/invalidate-key").header("content-type", "application/json");
        if let Some(secret) = secret {
            request = request.header("x-gateway-secret", secret);
        }
        router()
            .oneshot(request.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[tokio::test]
    async fn a_key_or_its_hash_is_accepted() {
        assert_eq!(
            call(Some("gw"), serde_json::json!({ "key": "synapse_k1" })).await,
            StatusCode::NO_CONTENT
        );
        assert_eq!(
            call(Some("gw"), serde_json::json!({ "keyHash": "a".repeat(64) })).await,
            StatusCode::NO_CONTENT
        );
    }

    #[tokio::test]
    async fn a_body_without_a_key_or_a_valid_hash_is_refused() {
        assert_eq!(call(Some("gw"), serde_json::json!({})).await, StatusCode::BAD_REQUEST);
        assert_eq!(
            call(Some("gw"), serde_json::json!({ "keyHash": "not-a-hash" })).await,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn the_gateway_secret_is_required() {
        assert_eq!(
            call(None, serde_json::json!({ "keyHash": "a".repeat(64) })).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            call(Some("wrong"), serde_json::json!({ "keyHash": "a".repeat(64) })).await,
            StatusCode::UNAUTHORIZED
        );
    }
}
