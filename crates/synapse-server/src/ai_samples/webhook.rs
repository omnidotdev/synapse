//! Erasure webhook: `POST /webhooks/ai-samples`
//!
//! Vortex delivers `CloudEvents` in envelope mode (`{"type","time","subject",
//! "data"}`), signed with HMAC-SHA256 (lowercase hex of the raw body) in
//! `x-vortex-signature`. A withdrawal of the `ai_training` consent or a
//! deleted account erases every sample of that user, then erases once more
//! a little later to catch a capture that was in flight. Storage failures
//! answer 500 so Vortex retries; erasure is idempotent

use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use http::{HeaderMap, StatusCode};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::Value;

use super::consent::ConsentResolver;
use super::sample::{is_valid_subject, subject_prefix};
use super::store::SampleStore;
use crate::invalidate::constant_time_eq;

/// Path the erasure webhook is served on
pub const ERASURE_WEBHOOK_PATH: &str = "/webhooks/ai-samples";

/// Header carrying the delivery's signature
const SIGNATURE_HEADER: &str = "x-vortex-signature";

/// Delay before the second erasure pass
pub const SECOND_PASS_DELAY: Duration = Duration::from_secs(120);

/// Shared state of the erasure webhook
#[derive(Clone)]
pub struct ErasureState {
    pub secret: Option<SecretString>,
    pub store: Option<Arc<dyn SampleStore>>,
    pub consent: Option<Arc<ConsentResolver>>,
    pub second_pass_delay: Duration,
}

#[derive(Deserialize)]
struct Envelope {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    data: Value,
}

/// What an event asks for
#[derive(Debug, PartialEq, Eq)]
enum Action {
    /// Erase this subject's samples
    Erase(String),
    /// An erasure event whose subject is missing or malformed
    InvalidSubject,
    /// Not an erasure event
    Ignore,
}

/// Classify an event: a withdrawn `ai_training` consent or a deleted user
/// erases that user; anything else is ignored
fn classify(envelope: &Envelope) -> Action {
    let subject = match envelope.event_type.as_str() {
        "platform.consent.changed" => {
            let purpose = envelope.data.get("purposeKey").and_then(Value::as_str);
            let granted = envelope.data.get("granted");
            if purpose != Some("ai_training") || granted != Some(&Value::Bool(false)) {
                return Action::Ignore;
            }
            envelope.data.get("subject")
        }
        "gatekeeper.user.deleted" => envelope.data.get("userId"),
        _ => return Action::Ignore,
    };
    subject
        .and_then(Value::as_str)
        .filter(|s| is_valid_subject(s))
        .map_or(Action::InvalidSubject, |subject| Action::Erase(subject.to_owned()))
}

/// Whether `signature` is the HMAC-SHA256 of `body` under `secret`
fn signature_valid(secret: &SecretString, body: &[u8], signature: &str) -> bool {
    let key = aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, secret.expose_secret().as_bytes());
    let expected = hex::encode(aws_lc_rs::hmac::sign(&key, body).as_ref());
    let provided = signature.trim();
    let provided = provided
        .strip_prefix("sha256=")
        .unwrap_or(provided)
        .to_ascii_lowercase();
    constant_time_eq(&provided, &expected)
}

/// Handle an erasure delivery
pub async fn erasure_webhook_handler(State(state): State<ErasureState>, headers: HeaderMap, body: Bytes) -> StatusCode {
    let (Some(secret), Some(store)) = (state.secret.as_ref(), state.store.as_ref()) else {
        return StatusCode::SERVICE_UNAVAILABLE;
    };

    let signed = headers
        .get(SIGNATURE_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|signature| signature_valid(secret, &body, signature));
    if !signed {
        return StatusCode::UNAUTHORIZED;
    }

    let Ok(envelope) = serde_json::from_slice::<Envelope>(&body) else {
        return StatusCode::BAD_REQUEST;
    };

    let subject = match classify(&envelope) {
        Action::Erase(subject) => subject,
        Action::InvalidSubject => {
            tracing::warn!(event_type = %envelope.event_type, "AI sample erasure event has no valid subject");
            return StatusCode::BAD_REQUEST;
        }
        Action::Ignore => return StatusCode::OK,
    };
    let Some(prefix) = subject_prefix(&subject) else {
        return StatusCode::BAD_REQUEST;
    };

    if let Some(consent) = state.consent.as_ref() {
        consent.forget_subject(&subject);
    }

    match store.delete_prefix(&prefix).await {
        Ok(deleted) => {
            tracing::info!(deleted, event_type = %envelope.event_type, "erased AI training samples");
        }
        Err(e) => {
            tracing::warn!(error = %e, "AI sample erasure failed, delivery will be retried");
            return StatusCode::INTERNAL_SERVER_ERROR;
        }
    }

    // A capture in flight during the withdrawal may still land, so erase
    // once more after it has had time to finish
    let store = Arc::clone(store);
    let delay = state.second_pass_delay;
    tokio::spawn(async move {
        tokio::time::sleep(delay).await;
        match store.delete_prefix(&prefix).await {
            Ok(0) => {}
            Ok(deleted) => tracing::info!(deleted, "erased late AI training samples"),
            Err(e) => tracing::warn!(error = %e, "second AI sample erasure pass failed"),
        }
    });

    StatusCode::OK
}

#[cfg(test)]
mod tests {
    use axum::Router;
    use axum::body::Body;
    use axum::routing::post;
    use serde_json::json;
    use tower::ServiceExt;

    use super::super::store::MemorySampleStore;
    use super::*;

    const SECRET: &str = "whsec_test";

    fn sign(body: &str) -> String {
        let key = aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, SECRET.as_bytes());
        hex::encode(aws_lc_rs::hmac::sign(&key, body.as_bytes()).as_ref())
    }

    fn envelope(value: Value) -> Envelope {
        serde_json::from_value(value).unwrap()
    }

    async fn seeded() -> Arc<MemorySampleStore> {
        let store = Arc::new(MemorySampleStore::default());
        for key in [
            "v1/usr_1/2026/12/17/a.json",
            "v1/usr_1/2026/12/18/b.json",
            "v1/usr_10/2026/12/18/c.json",
        ] {
            store.put(key, b"{}".to_vec()).await.unwrap();
        }
        store
    }

    fn router(secret: Option<&str>, store: Option<Arc<MemorySampleStore>>) -> Router {
        Router::new()
            .route(ERASURE_WEBHOOK_PATH, post(erasure_webhook_handler))
            .with_state(ErasureState {
                secret: secret.map(|s| SecretString::from(s.to_owned())),
                store: store.map(|s| s as Arc<dyn SampleStore>),
                consent: None,
                second_pass_delay: Duration::from_millis(10),
            })
    }

    async fn deliver(router: Router, body: &str, signature: Option<&str>) -> StatusCode {
        let mut request = http::Request::post(ERASURE_WEBHOOK_PATH).header("content-type", "application/json");
        if let Some(signature) = signature {
            request = request.header(SIGNATURE_HEADER, signature);
        }
        router
            .oneshot(request.body(Body::from(body.to_owned())).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[test]
    fn signatures_are_verified() {
        let secret = SecretString::from(SECRET.to_owned());
        let body = br#"{"type":"x"}"#;
        let good = sign(r#"{"type":"x"}"#);
        assert!(signature_valid(&secret, body, &good));
        assert!(signature_valid(&secret, body, &good.to_uppercase()));
        assert!(signature_valid(&secret, body, &format!("sha256={good}")));
        assert!(!signature_valid(&secret, br#"{"type":"y"}"#, &good));
        assert!(!signature_valid(&SecretString::from("other".to_owned()), body, &good));
        assert!(!signature_valid(&secret, body, ""));
    }

    #[test]
    fn only_withdrawals_and_deletions_erase() {
        assert_eq!(
            classify(&envelope(json!({
                "type": "platform.consent.changed",
                "data": { "purposeKey": "ai_training", "granted": false, "subject": "usr_1" }
            }))),
            Action::Erase("usr_1".to_owned())
        );
        assert_eq!(
            classify(&envelope(json!({
                "type": "gatekeeper.user.deleted",
                "data": { "userId": "usr_1" }
            }))),
            Action::Erase("usr_1".to_owned())
        );
        for ignored in [
            json!({ "type": "platform.consent.changed", "data": { "purposeKey": "ai_training", "granted": true, "subject": "usr_1" } }),
            json!({ "type": "platform.consent.changed", "data": { "purposeKey": "marketing", "granted": false, "subject": "usr_1" } }),
            json!({ "type": "platform.consent.changed", "data": { "purposeKey": "ai_training", "granted": "false", "subject": "usr_1" } }),
            json!({ "type": "gatekeeper.user.created", "data": { "userId": "usr_1" } }),
            json!({ "type": "vortex.subscription.test", "data": {} }),
        ] {
            assert_eq!(classify(&envelope(ignored)), Action::Ignore);
        }
        for bad_subject in [json!(""), json!("a/b"), json!(".."), json!(null), json!(42)] {
            assert_eq!(
                classify(&envelope(json!({
                    "type": "gatekeeper.user.deleted",
                    "data": { "userId": bad_subject }
                }))),
                Action::InvalidSubject
            );
        }
    }

    #[tokio::test]
    async fn an_unconfigured_webhook_is_unavailable() {
        let body = r#"{"type":"gatekeeper.user.deleted","data":{"userId":"usr_1"}}"#;
        assert_eq!(
            deliver(router(None, Some(seeded().await)), body, Some(&sign(body))).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            deliver(router(Some(SECRET), None), body, Some(&sign(body))).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn an_unsigned_or_missigned_delivery_is_refused() {
        let store = seeded().await;
        let body = r#"{"type":"gatekeeper.user.deleted","data":{"userId":"usr_1"}}"#;
        assert_eq!(
            deliver(router(Some(SECRET), Some(Arc::clone(&store))), body, None).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            deliver(router(Some(SECRET), Some(Arc::clone(&store))), body, Some("deadbeef")).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(store.keys().len(), 3);
    }

    #[tokio::test]
    async fn bad_json_is_a_bad_request() {
        let body = "not json";
        assert_eq!(
            deliver(router(Some(SECRET), Some(seeded().await)), body, Some(&sign(body))).await,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn a_withdrawal_erases_only_that_user_and_is_idempotent() {
        let store = seeded().await;
        let body = r#"{"type":"platform.consent.changed","time":"2026-12-18T00:00:00Z","subject":"usr_1","data":{"purposeKey":"ai_training","granted":false,"subject":"usr_1"}}"#;
        for _ in 0..2 {
            assert_eq!(
                deliver(router(Some(SECRET), Some(Arc::clone(&store))), body, Some(&sign(body))).await,
                StatusCode::OK
            );
        }
        assert_eq!(store.keys(), ["v1/usr_10/2026/12/18/c.json"]);
    }

    #[tokio::test]
    async fn the_second_pass_erases_a_late_capture() {
        let store = seeded().await;
        let body = r#"{"type":"gatekeeper.user.deleted","data":{"userId":"usr_1"}}"#;
        assert_eq!(
            deliver(router(Some(SECRET), Some(Arc::clone(&store))), body, Some(&sign(body))).await,
            StatusCode::OK
        );
        store
            .put("v1/usr_1/2026/12/18/late.json", b"{}".to_vec())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(store.keys(), ["v1/usr_10/2026/12/18/c.json"]);
    }

    #[tokio::test]
    async fn other_events_are_acknowledged_and_ignored() {
        let store = seeded().await;
        let body = r#"{"type":"vortex.subscription.test","data":{}}"#;
        assert_eq!(
            deliver(router(Some(SECRET), Some(Arc::clone(&store))), body, Some(&sign(body))).await,
            StatusCode::OK
        );
        assert_eq!(store.keys().len(), 3);
    }

    #[tokio::test]
    async fn a_malformed_subject_never_erases_anything() {
        let store = seeded().await;
        let body = r#"{"type":"gatekeeper.user.deleted","data":{"userId":""}}"#;
        assert_eq!(
            deliver(router(Some(SECRET), Some(Arc::clone(&store))), body, Some(&sign(body))).await,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(store.keys().len(), 3);
    }
}
