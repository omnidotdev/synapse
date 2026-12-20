use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;

/// Default namespace of Omni's custom identity claims
pub const DEFAULT_CLAIMS_NAMESPACE: &str = "https://manifold.omni.dev/@omni/claims";

/// Opt-in AI training sample capture
///
/// Prompts and responses are kept only for end users whose own identity
/// token says they turned on "Help improve Omni's AI", and only on calls
/// made with a key provisioned for one of Omni's own products (`app_ids`).
/// Every value may be empty (an unset environment variable), which disables
/// the part that needs it: capture needs storage, the identity provider, the
/// erasure webhook secret, and at least one product, and erasure needs
/// storage and the webhook secret
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AiSamplesConfig {
    /// Base URL of the identity provider (Gatekeeper), which serves the
    /// JWKS at `/jwks` and the userinfo endpoint at `/oauth2/userinfo`
    #[serde(default)]
    pub gatekeeper_url: String,

    /// Expected `iss` of user tokens; defaults to `gatekeeper_url`
    #[serde(default)]
    pub issuer: String,

    /// Namespace of the consent claim (`{namespace}/ai_training`)
    #[serde(default = "default_claims_namespace")]
    pub claims_namespace: String,

    /// HMAC-SHA256 secret Vortex signs erasure deliveries with
    #[serde(default = "empty_secret")]
    pub webhook_secret: SecretString,

    /// How long a consent decision is cached, in seconds
    #[serde(default = "default_decision_ttl")]
    pub decision_cache_ttl_seconds: u64,

    /// Omni products whose calls may be captured: the app ids of their
    /// product-scoped keys, comma-separated (`AI_SAMPLES_APP_IDS`, e.g.
    /// `facet,keystone`). Calls with any other key, or a key without an app
    /// id (a direct customer or a third-party app), are never captured
    #[serde(default)]
    pub app_ids: String,

    /// Largest serialized sample kept, in bytes
    #[serde(default = "default_max_sample_bytes")]
    pub max_sample_bytes: usize,

    /// Private S3-compatible bucket the samples are written to
    #[serde(default)]
    pub storage: AiSamplesStorageConfig,
}

/// S3-compatible bucket for AI training samples (path-style addressing)
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AiSamplesStorageConfig {
    /// Endpoint URL, e.g. `http://rustfs.storage.svc:9000`
    #[serde(default)]
    pub endpoint: String,

    /// Bucket name
    #[serde(default)]
    pub bucket: String,

    /// Access key id
    #[serde(default)]
    pub access_key_id: String,

    /// Secret access key
    #[serde(default = "empty_secret")]
    pub secret_access_key: SecretString,

    /// Signing region
    #[serde(default = "default_region")]
    pub region: String,
}

impl Default for AiSamplesStorageConfig {
    fn default() -> Self {
        Self {
            endpoint: String::new(),
            bucket: String::new(),
            access_key_id: String::new(),
            secret_access_key: empty_secret(),
            region: default_region(),
        }
    }
}

impl AiSamplesStorageConfig {
    /// The environment variable of the first missing storage setting, or
    /// `None` when the bucket is fully configured
    pub fn missing_setting(&self) -> Option<&'static str> {
        if self.bucket.trim().is_empty() {
            Some("AI_SAMPLES_S3_BUCKET")
        } else if self.endpoint.trim().is_empty() {
            Some("AI_SAMPLES_S3_ENDPOINT")
        } else if self.access_key_id.trim().is_empty() {
            Some("AI_SAMPLES_S3_ACCESS_KEY_ID")
        } else if self.secret_access_key.expose_secret().trim().is_empty() {
            Some("AI_SAMPLES_S3_SECRET_ACCESS_KEY")
        } else {
            None
        }
    }
}

impl AiSamplesConfig {
    /// Whether the erasure webhook secret is set
    pub fn has_webhook_secret(&self) -> bool {
        !self.webhook_secret.expose_secret().trim().is_empty()
    }

    /// The expected token issuer: `issuer`, else `gatekeeper_url` without a
    /// trailing slash
    pub fn expected_issuer(&self) -> String {
        let issuer = self.issuer.trim();
        if issuer.is_empty() {
            self.gatekeeper_url.trim().trim_end_matches('/').to_owned()
        } else {
            issuer.to_owned()
        }
    }

    /// The products whose calls may be captured: each listed app id that is
    /// a valid slug, lowercase, in order, without repeats
    pub fn capture_app_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = Vec::new();
        for id in self.app_ids.split(',').map(|id| id.trim().to_ascii_lowercase()) {
            if is_app_id(&id) && !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    /// Full name of the consent claim
    pub fn consent_claim(&self) -> String {
        let namespace = self.claims_namespace.trim().trim_end_matches('/');
        let namespace = if namespace.is_empty() {
            DEFAULT_CLAIMS_NAMESPACE
        } else {
            namespace
        };
        format!("{namespace}/ai_training")
    }
}

/// Whether `id` has the shape of a product app id (a lowercase slug, as
/// synapse-api stores it)
fn is_app_id(id: &str) -> bool {
    let mut bytes = id.bytes();
    bytes.next().is_some_and(|b| b.is_ascii_lowercase())
        && id.len() <= 63
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn default_claims_namespace() -> String {
    DEFAULT_CLAIMS_NAMESPACE.to_owned()
}

fn default_region() -> String {
    "us-east-1".to_owned()
}

fn empty_secret() -> SecretString {
    SecretString::from(String::new())
}

#[allow(clippy::missing_const_for_fn)]
fn default_decision_ttl() -> u64 {
    60
}

#[allow(clippy::missing_const_for_fn)]
fn default_max_sample_bytes() -> usize {
    1 << 20
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_section_is_fully_disabled() {
        let config: AiSamplesConfig = toml::from_str("").unwrap();
        assert_eq!(config.storage.missing_setting(), Some("AI_SAMPLES_S3_BUCKET"));
        assert!(!config.has_webhook_secret());
        assert_eq!(config.storage.region, "us-east-1");
        assert_eq!(
            config.consent_claim(),
            "https://manifold.omni.dev/@omni/claims/ai_training"
        );
        assert_eq!(config.max_sample_bytes, 1 << 20);
        assert!(config.capture_app_ids().is_empty());
    }

    #[test]
    fn capture_app_ids_are_a_clean_whitelist() {
        let config: AiSamplesConfig = toml::from_str(r#"app_ids = " facet, Keystone,,facet, bad id,9x,-x ""#).unwrap();
        assert_eq!(config.capture_app_ids(), ["facet", "keystone"]);
    }

    #[test]
    fn issuer_defaults_to_the_gatekeeper_url() {
        let config: AiSamplesConfig = toml::from_str(r#"gatekeeper_url = "https://identity.omni.dev/""#).unwrap();
        assert_eq!(config.expected_issuer(), "https://identity.omni.dev");

        let config: AiSamplesConfig = toml::from_str(
            r#"
            gatekeeper_url = "http://gatekeeper.internal"
            issuer = "https://identity.omni.dev"
            "#,
        )
        .unwrap();
        assert_eq!(config.expected_issuer(), "https://identity.omni.dev");
    }

    #[test]
    fn claims_namespace_is_configurable() {
        let config: AiSamplesConfig = toml::from_str(r#"claims_namespace = "https://example.test/claims/""#).unwrap();
        assert_eq!(config.consent_claim(), "https://example.test/claims/ai_training");
    }

    #[test]
    fn storage_reports_the_first_missing_setting() {
        let config: AiSamplesConfig = toml::from_str(
            r#"
            [storage]
            bucket = "synapse-ai-samples"
            endpoint = "http://rustfs:9000"
            access_key_id = "ak"
            "#,
        )
        .unwrap();
        assert_eq!(
            config.storage.missing_setting(),
            Some("AI_SAMPLES_S3_SECRET_ACCESS_KEY")
        );
    }
}
