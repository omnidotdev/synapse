//! Erasure webhook: `POST /webhooks/ai-samples`
//!
//! Vortex delivers `CloudEvents` in envelope mode (`{"type","time","subject",
//! "data"}`). Each delivery is signed with HMAC-SHA256 over
//! `<timestamp>.<raw body>` (lowercase hex in `X-Vortex-Signature-V2`, the
//! Unix-seconds timestamp in `X-Vortex-Timestamp`), and a delivery whose
//! timestamp is outside the replay window is refused. A withdrawal of the
//! `ai_training` consent or a deleted account erases every sample of that
//! user, then records a second pass in storage that the erasure sweeper
//! runs a little later, to catch a capture that was in flight. The second
//! pass is retried until it succeeds, across restarts. Storage failures
//! answer 500 so Vortex retries; erasure is idempotent, so a replay within
//! the window can only erase again

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use http::{HeaderMap, StatusCode};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::Value;

use super::consent::ConsentResolver;
use super::sample::{ScheduledErasure, is_valid_subject, subject_prefix};
use super::store::SampleStore;
use crate::invalidate::constant_time_eq;

/// Path the erasure webhook is served on
pub const ERASURE_WEBHOOK_PATH: &str = "/webhooks/ai-samples";

/// Header carrying the delivery's signing time, in Unix seconds
const TIMESTAMP_HEADER: &str = "x-vortex-timestamp";

/// Header carrying the HMAC over `<timestamp>.<body>`
const SIGNATURE_HEADER: &str = "x-vortex-signature-v2";

/// How far a delivery's timestamp may sit from this server's clock, in
/// seconds (Vortex signs every attempt, retries included, afresh)
const REPLAY_WINDOW_SECS: u64 = 300;

/// Shortest delay before the second erasure pass
pub const MIN_SECOND_PASS_DELAY: Duration = Duration::from_secs(120);

/// Time a capture may take after its consent decision (queue wait, the
/// userinfo check, and the write), beyond how long the decision is cached
const CAPTURE_MARGIN: Duration = Duration::from_secs(60);

/// Delay before the second erasure pass when consent decisions are cached
/// for `decision_ttl_secs`
///
/// Another replica may still hold a cached grant for up to the cache's
/// lifetime after a withdrawal, so a late capture can land until then plus
/// the time a capture takes. The second pass waits past that, never less
/// than [`MIN_SECOND_PASS_DELAY`]
pub fn second_pass_delay(decision_ttl_secs: u64) -> Duration {
    MIN_SECOND_PASS_DELAY.max(Duration::from_secs(decision_ttl_secs).saturating_add(CAPTURE_MARGIN))
}

/// How often the sweeper runs due erasure passes
pub const SWEEP_INTERVAL: Duration = Duration::from_secs(30);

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

/// The current time in Unix seconds
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Whether `signature` is the HMAC-SHA256 of `<timestamp>.<body>` under
/// `secret`, and `timestamp` (whole Unix seconds) is within the replay
/// window of `now`
fn signature_valid(secret: &SecretString, body: &[u8], timestamp: &str, signature: &str, now: u64) -> bool {
    let timestamp = timestamp.trim();
    if timestamp.is_empty() || timestamp.len() > 12 || !timestamp.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Ok(sent) = timestamp.parse::<u64>() else {
        return false;
    };
    if sent.abs_diff(now) > REPLAY_WINDOW_SECS {
        return false;
    }

    let key = aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, secret.expose_secret().as_bytes());
    let mut context = aws_lc_rs::hmac::Context::with_key(&key);
    context.update(timestamp.as_bytes());
    context.update(b".");
    context.update(body);
    let expected = hex::encode(context.sign().as_ref());
    constant_time_eq(&signature.trim().to_ascii_lowercase(), &expected)
}

/// Handle an erasure delivery
pub async fn erasure_webhook_handler(State(state): State<ErasureState>, headers: HeaderMap, body: Bytes) -> StatusCode {
    let (Some(secret), Some(store)) = (state.secret.as_ref(), state.store.as_ref()) else {
        return StatusCode::SERVICE_UNAVAILABLE;
    };

    let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let signed = match (header(TIMESTAMP_HEADER), header(SIGNATURE_HEADER)) {
        (Some(timestamp), Some(signature)) => signature_valid(secret, &body, timestamp, signature, unix_now()),
        _ => false,
    };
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

    // A capture in flight during the withdrawal may still land, so record a
    // second pass for the sweeper. Unrecorded, the delivery is retried
    let due = unix_now().saturating_add(state.second_pass_delay.as_secs());
    let Some(second_pass) = ScheduledErasure::new(&subject, due) else {
        return StatusCode::BAD_REQUEST;
    };
    if let Err(e) = store.schedule_erasure(&second_pass).await {
        tracing::warn!(error = %e, "AI sample second erasure pass not recorded, delivery will be retried");
        return StatusCode::INTERNAL_SERVER_ERROR;
    }

    StatusCode::OK
}

/// Run every recorded erasure pass due by `now`, clearing each one that
/// succeeded; a failed pass stays recorded and runs again on the next sweep.
/// Answers how many passes are still pending among those due
pub async fn sweep_due_erasures(store: &dyn SampleStore, now: u64) -> usize {
    let due = match store.due_erasures(now).await {
        Ok(due) => due,
        Err(e) => {
            tracing::warn!(error = %e, "could not list due AI sample erasures, will retry");
            return 0;
        }
    };
    let mut pending = 0;
    for erasure in due {
        let Some(prefix) = subject_prefix(&erasure.subject) else {
            continue;
        };
        match store.delete_prefix(&prefix).await {
            Ok(deleted) => {
                if deleted > 0 {
                    tracing::info!(deleted, "erased late AI training samples");
                }
                if let Err(e) = store.clear_erasure(&erasure).await {
                    // Running the pass again is harmless
                    tracing::warn!(error = %e, "AI sample erasure pass ran but was not cleared, will rerun");
                    pending += 1;
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "second AI sample erasure pass failed, will retry");
                pending += 1;
            }
        }
    }
    pending
}

/// Run due erasure passes every `interval`, starting at once (so passes
/// recorded before a restart run promptly)
pub fn spawn_erasure_sweeper(store: Arc<dyn SampleStore>, interval: Duration) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticks = tokio::time::interval(interval);
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticks.tick().await;
            sweep_due_erasures(store.as_ref(), unix_now()).await;
        }
    })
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

    /// The V2 signature of `body` at `timestamp`, as Vortex computes it
    fn sign_at(body: &str, timestamp: u64) -> String {
        let key = aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, SECRET.as_bytes());
        hex::encode(aws_lc_rs::hmac::sign(&key, format!("{timestamp}.{body}").as_bytes()).as_ref())
    }

    /// Signature headers for `body`, signed now
    fn sign(body: &str) -> (String, String) {
        let now = unix_now();
        (now.to_string(), sign_at(body, now))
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

    async fn deliver(router: Router, body: &str, signed: Option<&(String, String)>) -> StatusCode {
        let mut request = http::Request::post(ERASURE_WEBHOOK_PATH).header("content-type", "application/json");
        if let Some((timestamp, signature)) = signed {
            request = request
                .header("X-Vortex-Timestamp", timestamp)
                .header("X-Vortex-Signature-V2", signature);
        }
        router
            .oneshot(request.body(Body::from(body.to_owned())).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[test]
    fn signatures_bind_the_timestamp_and_body() {
        let secret = SecretString::from(SECRET.to_owned());
        let body = br#"{"type":"x"}"#;
        let now = 1_766_000_000;
        let good = sign_at(r#"{"type":"x"}"#, now);
        let ts = now.to_string();
        assert!(signature_valid(&secret, body, &ts, &good, now));
        assert!(signature_valid(&secret, body, &ts, &good.to_uppercase(), now));
        // Matches Vortex's signer byte for byte: HMAC-SHA256 over
        // `<timestamp>.<body>`, lowercase hex (vector computed independently)
        assert_eq!(good, "3cfb1274fe55657348facaf4bc958369a9558ea989ab107c2e0e76cdabc8a057");
        assert!(!signature_valid(&secret, br#"{"type":"y"}"#, &ts, &good, now));
        assert!(!signature_valid(&secret, body, &(now + 1).to_string(), &good, now));
        assert!(!signature_valid(
            &SecretString::from("other".to_owned()),
            body,
            &ts,
            &good,
            now
        ));
        assert!(!signature_valid(&secret, body, &ts, "", now));
        for bad_timestamp in ["", "-1", "1.5", "abc", "1766000000000"] {
            assert!(
                !signature_valid(&secret, body, bad_timestamp, &good, now),
                "{bad_timestamp}"
            );
        }
    }

    #[test]
    fn a_delivery_outside_the_replay_window_is_refused() {
        let secret = SecretString::from(SECRET.to_owned());
        let body = br#"{"type":"x"}"#;
        let now = 1_766_000_000;
        for (sent, accepted) in [
            (now - REPLAY_WINDOW_SECS, true),
            (now + REPLAY_WINDOW_SECS, true),
            (now - REPLAY_WINDOW_SECS - 1, false),
            (now + REPLAY_WINDOW_SECS + 1, false),
        ] {
            let signature = sign_at(r#"{"type":"x"}"#, sent);
            assert_eq!(
                signature_valid(&secret, body, &sent.to_string(), &signature, now),
                accepted,
                "sent at {sent}"
            );
        }
    }

    #[test]
    fn the_second_pass_waits_out_cached_consent_decisions() {
        assert_eq!(second_pass_delay(60), MIN_SECOND_PASS_DELAY);
        assert_eq!(second_pass_delay(0), MIN_SECOND_PASS_DELAY);
        assert_eq!(second_pass_delay(600), Duration::from_secs(660));
        assert_eq!(second_pass_delay(u64::MAX), Duration::MAX);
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
        let now = unix_now();
        let refused = [
            // Wrong signature
            (now.to_string(), "deadbeef".to_owned()),
            // The body-only signature is not enough
            (now.to_string(), {
                let key = aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, SECRET.as_bytes());
                hex::encode(aws_lc_rs::hmac::sign(&key, body.as_bytes()).as_ref())
            }),
            // A captured delivery replayed after the window
            ((now - 600).to_string(), sign_at(body, now - 600)),
        ];
        for signed in &refused {
            assert_eq!(
                deliver(router(Some(SECRET), Some(Arc::clone(&store))), body, Some(signed)).await,
                StatusCode::UNAUTHORIZED
            );
        }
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
        assert_eq!(samples(&store), ["v1/usr_10/2026/12/18/c.json"]);
    }

    /// Stored sample keys, leaving out recorded erasure passes
    fn samples(store: &MemorySampleStore) -> Vec<String> {
        store.keys().into_iter().filter(|key| key.starts_with("v1/")).collect()
    }

    #[tokio::test]
    async fn the_second_pass_is_recorded_and_erases_a_late_capture() {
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

        // Not due yet: nothing runs
        let now = unix_now();
        assert_eq!(sweep_due_erasures(store.as_ref(), now - 60).await, 0);
        assert_eq!(samples(&store).len(), 2);

        assert_eq!(sweep_due_erasures(store.as_ref(), now + 60).await, 0);
        assert_eq!(
            store.keys(),
            ["v1/usr_10/2026/12/18/c.json"],
            "the pass ran and was cleared"
        );
    }

    /// A store whose erasures fail a given number of times
    struct FlakyStore {
        inner: MemorySampleStore,
        failures: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl SampleStore for FlakyStore {
        async fn put(&self, key: &str, body: Vec<u8>) -> Result<(), super::super::StoreError> {
            self.inner.put(key, body).await
        }

        async fn delete_prefix(&self, prefix: &str) -> Result<usize, super::super::StoreError> {
            let failing = self
                .failures
                .fetch_update(
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                    |n| n.checked_sub(1),
                )
                .is_ok();
            if failing {
                return Err(super::super::StoreError::Status {
                    status: 503,
                    operation: "list",
                });
            }
            self.inner.delete_prefix(prefix).await
        }

        async fn schedule_erasure(&self, erasure: &ScheduledErasure) -> Result<(), super::super::StoreError> {
            self.inner.schedule_erasure(erasure).await
        }

        async fn due_erasures(&self, now: u64) -> Result<Vec<ScheduledErasure>, super::super::StoreError> {
            self.inner.due_erasures(now).await
        }

        async fn clear_erasure(&self, erasure: &ScheduledErasure) -> Result<(), super::super::StoreError> {
            self.inner.clear_erasure(erasure).await
        }
    }

    #[tokio::test]
    async fn a_failed_second_pass_stays_recorded_until_it_succeeds() {
        let store = FlakyStore {
            inner: MemorySampleStore::default(),
            failures: std::sync::atomic::AtomicUsize::new(2),
        };
        store
            .put("v1/usr_1/2026/12/18/late.json", b"{}".to_vec())
            .await
            .unwrap();
        store
            .schedule_erasure(&ScheduledErasure::new("usr_1", 100).unwrap())
            .await
            .unwrap();

        assert_eq!(sweep_due_erasures(&store, 200).await, 1);
        assert_eq!(sweep_due_erasures(&store, 200).await, 1);
        assert_eq!(store.inner.keys().len(), 2, "still recorded, nothing lost");
        assert_eq!(sweep_due_erasures(&store, 200).await, 0);
        assert!(store.inner.keys().is_empty());
    }

    #[tokio::test]
    async fn the_sweeper_runs_recorded_passes_on_its_own() {
        let store = Arc::new(MemorySampleStore::default());
        store
            .put("v1/usr_1/2026/12/18/late.json", b"{}".to_vec())
            .await
            .unwrap();
        store
            .schedule_erasure(&ScheduledErasure::new("usr_1", 0).unwrap())
            .await
            .unwrap();
        let sweeper = spawn_erasure_sweeper(Arc::clone(&store) as Arc<dyn SampleStore>, Duration::from_secs(30));
        // The first sweep runs at once, so a pass recorded before a restart
        // is not left waiting
        for _ in 0..50 {
            if store.keys().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(store.keys().is_empty());
        sweeper.abort();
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
