//! Whether an end user consented to AI training, from their own token
//!
//! Consent is never read from a request field. A JWT must verify against
//! Gatekeeper's JWKS (issuer and expiry checked) and carry the consent claim
//! as `true`; it, or an opaque token, is then confirmed live at Gatekeeper's
//! userinfo endpoint, which must answer 200 for the same subject with the
//! claim `true`, so a withdrawal is honored before a JWT expires. Decisions
//! are cached per token (by its SHA-256) for a short while

use std::sync::Arc;
use std::time::{Duration, Instant};

use mini_moka::sync::Cache;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Map, Value};
use synapse_config::AiSamplesConfig;

use super::jwt::{self, Jwk, JwkSet, JwtError};

/// How long a fetched JWKS is used before it is refetched
const JWKS_TTL: Duration = Duration::from_secs(600);

/// Least time between two JWKS fetches forced by an unknown key id
const JWKS_MIN_REFRESH: Duration = Duration::from_secs(30);

/// How long a subject whose consent was withdrawn is never captured on this
/// replica, whatever a cached decision says
const WITHDRAWN_TTL: Duration = Duration::from_secs(300);

/// Timeout of one call to Gatekeeper
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Most cached decisions
const DECISION_CAPACITY: u64 = 10_000;

/// A user's consent
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Consent {
    /// Consented, as this subject
    Granted(String),
    /// Not consented, or the token was refused
    Withheld,
}

/// Consent could not be decided right now (nothing is captured)
#[derive(Debug, thiserror::Error)]
pub enum ConsentError {
    #[error("identity provider unavailable: {0}")]
    Unavailable(String),
}

#[derive(Debug, Clone)]
enum Decision {
    Granted { sub: String, expires_at: Option<u64> },
    Withheld,
}

#[derive(Default)]
struct JwksCache {
    keys: Arc<Vec<Jwk>>,
    fetched_at: Option<Instant>,
}

/// Resolves and caches consent decisions
pub struct ConsentResolver {
    http: reqwest::Client,
    jwks_url: String,
    userinfo_url: String,
    issuer: String,
    claim: String,
    decisions: Cache<[u8; 32], Decision>,
    withdrawn: Cache<String, ()>,
    jwks: tokio::sync::Mutex<JwksCache>,
}

impl ConsentResolver {
    /// Build a resolver for the configured identity provider
    ///
    /// # Errors
    ///
    /// Returns an error when the HTTP client cannot be built
    pub fn new(config: &AiSamplesConfig) -> Result<Self, reqwest::Error> {
        let base = config.gatekeeper_url.trim().trim_end_matches('/');
        let http = reqwest::Client::builder().timeout(REQUEST_TIMEOUT).build()?;
        Ok(Self {
            http,
            jwks_url: format!("{base}/jwks"),
            userinfo_url: format!("{base}/oauth2/userinfo"),
            issuer: config.expected_issuer(),
            claim: config.consent_claim(),
            decisions: Cache::builder()
                .max_capacity(DECISION_CAPACITY)
                .time_to_live(Duration::from_secs(config.decision_cache_ttl_seconds.max(1)))
                .build(),
            withdrawn: Cache::builder()
                .max_capacity(DECISION_CAPACITY)
                .time_to_live(WITHDRAWN_TTL)
                .build(),
            jwks: tokio::sync::Mutex::new(JwksCache::default()),
        })
    }

    /// Whether a request carrying `token` could be captured, without any
    /// network call: false when a cached decision withheld consent, or a JWT
    /// does not even claim consent (unverified, so it can only ever skip)
    pub fn precheck(&self, token: &SecretString) -> bool {
        let token = token.expose_secret();
        if let Some(decision) = self.decisions.get(&token_hash(token)) {
            return self.granted_subject(&decision).is_some();
        }
        jwt::unverified_claims(token).is_none_or(|claims| {
            claims_consent(&claims, &self.claim)
                && claims
                    .get("exp")
                    .and_then(Value::as_u64)
                    .is_none_or(|exp| exp > unix_now())
        })
    }

    /// Decide whether the holder of `token` consented
    ///
    /// # Errors
    ///
    /// Returns [`ConsentError::Unavailable`] when Gatekeeper could not be
    /// reached; the decision is not cached and nothing is captured
    pub async fn resolve(&self, token: &SecretString) -> Result<Consent, ConsentError> {
        let token = token.expose_secret();
        let hash = token_hash(token);
        if let Some(decision) = self.decisions.get(&hash) {
            return Ok(self
                .granted_subject(&decision)
                .map_or(Consent::Withheld, Consent::Granted));
        }

        let decision = self.decide(token).await?;
        self.decisions.insert(hash, decision.clone());
        Ok(self
            .granted_subject(&decision)
            .map_or(Consent::Withheld, Consent::Granted))
    }

    /// Never capture `subject` on this replica for a while, whatever a
    /// cached decision says (its consent was withdrawn or it was deleted)
    pub fn forget_subject(&self, subject: &str) {
        self.withdrawn.insert(subject.to_owned(), ());
    }

    fn granted_subject(&self, decision: &Decision) -> Option<String> {
        match decision {
            Decision::Granted { sub, expires_at } => {
                let live = expires_at.is_none_or(|exp| exp > unix_now());
                (live && !self.withdrawn.contains_key(sub)).then(|| sub.clone())
            }
            Decision::Withheld => None,
        }
    }

    async fn decide(&self, token: &str) -> Result<Decision, ConsentError> {
        let (expected_sub, expires_at) = if jwt::is_jwt(token) {
            let verified = match self.verify_jwt(token).await? {
                Ok(verified) => verified,
                Err(e) => {
                    tracing::debug!(reason = %e, "user token refused, AI sample not captured");
                    return Ok(Decision::Withheld);
                }
            };
            if !claims_consent(&verified.claims, &self.claim) {
                return Ok(Decision::Withheld);
            }
            (Some(verified.sub), Some(verified.exp))
        } else {
            (None, None)
        };

        let Some(sub) = self.userinfo_consent(token).await? else {
            return Ok(Decision::Withheld);
        };
        if expected_sub.as_ref().is_some_and(|expected| *expected != sub) {
            tracing::warn!("userinfo subject does not match the user token, AI sample not captured");
            return Ok(Decision::Withheld);
        }
        Ok(Decision::Granted { sub, expires_at })
    }

    /// Verify a JWT, refetching the JWKS once when it names an unknown key.
    /// The outer error is a transient failure, the inner a refused token
    async fn verify_jwt(&self, token: &str) -> Result<Result<jwt::VerifiedToken, JwtError>, ConsentError> {
        let now = unix_now();
        let keys = self.jwks(false).await?;
        match jwt::verify(token, &keys, &self.issuer, now) {
            Err(JwtError::UnknownKey) => {
                let keys = self.jwks(true).await?;
                Ok(jwt::verify(token, &keys, &self.issuer, now))
            }
            result => Ok(result),
        }
    }

    /// The JWKS, fetched when stale (or when `refresh` and not fetched in
    /// the last [`JWKS_MIN_REFRESH`]). A failed fetch falls back to the keys
    /// already held, if any
    async fn jwks(&self, refresh: bool) -> Result<Arc<Vec<Jwk>>, ConsentError> {
        let mut cache = self.jwks.lock().await;
        let age = cache.fetched_at.map(|at| at.elapsed());
        let fresh = age.is_some_and(|age| age < JWKS_TTL);
        let recently = age.is_some_and(|age| age < JWKS_MIN_REFRESH);
        if (fresh && !refresh) || (refresh && recently) {
            return Ok(Arc::clone(&cache.keys));
        }

        match self.fetch_jwks().await {
            Ok(keys) => {
                cache.keys = Arc::new(keys);
                cache.fetched_at = Some(Instant::now());
                Ok(Arc::clone(&cache.keys))
            }
            Err(e) if cache.fetched_at.is_some() => {
                tracing::warn!(error = %e, "JWKS refresh failed, using the keys already held");
                Ok(Arc::clone(&cache.keys))
            }
            Err(e) => Err(e),
        }
    }

    async fn fetch_jwks(&self) -> Result<Vec<Jwk>, ConsentError> {
        let response = self
            .http
            .get(&self.jwks_url)
            .send()
            .await
            .map_err(|e| ConsentError::Unavailable(format!("JWKS: {}", e.without_url())))?;
        if !response.status().is_success() {
            return Err(ConsentError::Unavailable(format!("JWKS: HTTP {}", response.status())));
        }
        let bytes = response
            .bytes()
            .await
            .map_err(|e| ConsentError::Unavailable(format!("JWKS: {}", e.without_url())))?;
        serde_json::from_slice::<JwkSet>(&bytes)
            .map(|set| set.keys)
            .map_err(|_| ConsentError::Unavailable("JWKS: malformed key set".to_owned()))
    }

    /// The subject the userinfo endpoint reports consent for, `None` when
    /// it refuses the token or the claim is not `true`
    async fn userinfo_consent(&self, token: &str) -> Result<Option<String>, ConsentError> {
        let response = self
            .http
            .get(&self.userinfo_url)
            .bearer_auth(token)
            .send()
            .await
            .map_err(|e| ConsentError::Unavailable(format!("userinfo: {}", e.without_url())))?;
        let status = response.status();
        if status.is_server_error() || status == http::StatusCode::TOO_MANY_REQUESTS {
            return Err(ConsentError::Unavailable(format!("userinfo: HTTP {status}")));
        }
        if status != http::StatusCode::OK {
            return Ok(None);
        }
        let bytes = response
            .bytes()
            .await
            .map_err(|e| ConsentError::Unavailable(format!("userinfo: {}", e.without_url())))?;
        let Ok(claims) = serde_json::from_slice::<Map<String, Value>>(&bytes) else {
            return Ok(None);
        };
        if !claims_consent(&claims, &self.claim) {
            return Ok(None);
        }
        Ok(claims
            .get("sub")
            .and_then(Value::as_str)
            .filter(|sub| !sub.is_empty())
            .map(str::to_owned))
    }
}

/// Whether `claims` carry the consent claim as exactly `true`
fn claims_consent(claims: &Map<String, Value>, claim: &str) -> bool {
    claims.get(claim) == Some(&Value::Bool(true))
}

fn token_hash(token: &str) -> [u8; 32] {
    let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, token.as_bytes());
    let mut hash = [0u8; 32];
    hash.copy_from_slice(digest.as_ref());
    hash
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::super::jwt::test_support::{TestKey, now};
    use super::*;

    const CLAIM: &str = "https://manifold.omni.dev/@omni/claims/ai_training";

    struct Gatekeeper {
        server: MockServer,
        key: TestKey,
    }

    impl Gatekeeper {
        async fn start() -> Self {
            let server = MockServer::start().await;
            let key = TestKey::generate("k1");
            Mock::given(method("GET"))
                .and(path("/jwks"))
                .respond_with(ResponseTemplate::new(200).set_body_json(key.jwks()))
                .mount(&server)
                .await;
            Self { server, key }
        }

        fn resolver(&self) -> ConsentResolver {
            let config: AiSamplesConfig = serde_json::from_value(json!({
                "gatekeeper_url": self.server.uri(),
                "issuer": "https://identity.omni.dev",
            }))
            .unwrap();
            ConsentResolver::new(&config).unwrap()
        }

        fn token(&self, sub: &str, consent: Option<bool>) -> String {
            let mut claims = json!({ "iss": "https://identity.omni.dev", "sub": sub, "exp": now() + 300 });
            if let Some(consent) = consent {
                claims[CLAIM] = json!(consent);
            }
            self.key.sign(&claims)
        }

        async fn userinfo(&self, token: &str, status: u16, body: Value) {
            Mock::given(method("GET"))
                .and(path("/oauth2/userinfo"))
                .and(header("authorization", format!("Bearer {token}").as_str()))
                .respond_with(ResponseTemplate::new(status).set_body_json(body))
                .mount(&self.server)
                .await;
        }
    }

    fn secret(token: &str) -> SecretString {
        SecretString::from(token.to_owned())
    }

    #[tokio::test]
    async fn a_consenting_jwt_confirmed_live_is_granted() {
        let gk = Gatekeeper::start().await;
        let token = gk.token("usr_1", Some(true));
        gk.userinfo(&token, 200, json!({ "sub": "usr_1", CLAIM: true })).await;
        let resolver = gk.resolver();
        assert!(resolver.precheck(&secret(&token)));
        assert_eq!(
            resolver.resolve(&secret(&token)).await.unwrap(),
            Consent::Granted("usr_1".to_owned())
        );
    }

    #[tokio::test]
    async fn a_jwt_without_the_claim_is_withheld_without_calling_userinfo() {
        let gk = Gatekeeper::start().await;
        let resolver = gk.resolver();
        for consent in [None, Some(false)] {
            let token = gk.token("usr_1", consent);
            assert!(!resolver.precheck(&secret(&token)));
            assert_eq!(resolver.resolve(&secret(&token)).await.unwrap(), Consent::Withheld);
        }
        let userinfo_calls = gk
            .server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .filter(|r| r.url.path() == "/oauth2/userinfo")
            .count();
        assert_eq!(userinfo_calls, 0);
    }

    #[tokio::test]
    async fn a_withdrawal_seen_live_overrides_the_jwt_claim() {
        let gk = Gatekeeper::start().await;
        let token = gk.token("usr_1", Some(true));
        gk.userinfo(&token, 200, json!({ "sub": "usr_1", CLAIM: false })).await;
        assert_eq!(gk.resolver().resolve(&secret(&token)).await.unwrap(), Consent::Withheld);
    }

    #[tokio::test]
    async fn a_userinfo_subject_mismatch_is_withheld() {
        let gk = Gatekeeper::start().await;
        let token = gk.token("usr_1", Some(true));
        gk.userinfo(&token, 200, json!({ "sub": "usr_2", CLAIM: true })).await;
        assert_eq!(gk.resolver().resolve(&secret(&token)).await.unwrap(), Consent::Withheld);
    }

    #[tokio::test]
    async fn a_forged_jwt_is_withheld() {
        let gk = Gatekeeper::start().await;
        let forger = TestKey::generate("k1");
        let token = forger.sign(&json!({
            "iss": "https://identity.omni.dev", "sub": "usr_1", "exp": now() + 300, CLAIM: true
        }));
        gk.userinfo(&token, 200, json!({ "sub": "usr_1", CLAIM: true })).await;
        assert_eq!(gk.resolver().resolve(&secret(&token)).await.unwrap(), Consent::Withheld);
    }

    #[tokio::test]
    async fn an_opaque_token_is_decided_by_userinfo_alone() {
        let gk = Gatekeeper::start().await;
        gk.userinfo("opaque_yes", 200, json!({ "sub": "usr_1", CLAIM: true }))
            .await;
        gk.userinfo("opaque_no", 200, json!({ "sub": "usr_2" })).await;
        gk.userinfo("opaque_bad", 401, json!({ "error": "invalid_token" }))
            .await;
        let resolver = gk.resolver();
        assert!(resolver.precheck(&secret("opaque_yes")));
        assert_eq!(
            resolver.resolve(&secret("opaque_yes")).await.unwrap(),
            Consent::Granted("usr_1".to_owned())
        );
        assert_eq!(resolver.resolve(&secret("opaque_no")).await.unwrap(), Consent::Withheld);
        assert_eq!(
            resolver.resolve(&secret("opaque_bad")).await.unwrap(),
            Consent::Withheld
        );
        // A cached refusal skips the prompt copy on later requests
        assert!(!resolver.precheck(&secret("opaque_no")));
    }

    #[tokio::test]
    async fn an_unreachable_provider_is_an_error_and_not_cached() {
        let gk = Gatekeeper::start().await;
        gk.userinfo("opaque", 503, json!({})).await;
        let resolver = gk.resolver();
        assert!(resolver.resolve(&secret("opaque")).await.is_err());
        assert!(resolver.precheck(&secret("opaque")));
    }

    #[tokio::test]
    async fn decisions_are_cached_and_a_forgotten_subject_is_withheld() {
        let gk = Gatekeeper::start().await;
        let token = gk.token("usr_1", Some(true));
        Mock::given(method("GET"))
            .and(path("/oauth2/userinfo"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "sub": "usr_1", CLAIM: true })))
            .expect(1)
            .mount(&gk.server)
            .await;
        let resolver = gk.resolver();
        for _ in 0..3 {
            assert_eq!(
                resolver.resolve(&secret(&token)).await.unwrap(),
                Consent::Granted("usr_1".to_owned())
            );
        }
        resolver.forget_subject("usr_1");
        assert_eq!(resolver.resolve(&secret(&token)).await.unwrap(), Consent::Withheld);
        assert!(!resolver.precheck(&secret(&token)));
    }
}
