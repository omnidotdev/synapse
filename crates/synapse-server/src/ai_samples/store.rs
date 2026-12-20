//! Where AI training samples are kept
//!
//! Production writes to a private S3-compatible bucket (Fractal object
//! storage) with path-style addressing and `SigV4` signing; tests use the
//! in-memory store

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use aws_credential_types::Credentials;
use aws_sigv4::http_request::{
    PayloadChecksumKind, PercentEncodingMode, SignableBody, SignableRequest, SigningSettings, UriPathNormalizationMode,
    sign,
};
use aws_sigv4::sign::v4;
use aws_smithy_runtime_api::client::identity::Identity;
use futures_util::StreamExt;
use secrecy::ExposeSecret;
use synapse_config::AiSamplesStorageConfig;

use super::sample::{ERASURE_MARKER_PREFIX, ScheduledErasure, is_subject_prefix};

/// Objects deleted concurrently while erasing
const DELETE_CONCURRENCY: usize = 8;

/// Most listing pages one erasure walks before giving up (a page holds up to
/// 1000 keys)
const MAX_ERASE_PAGES: usize = 1000;

/// Timeout of one storage request
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// A storage failure
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// The storage settings are unusable
    #[error("invalid AI sample storage configuration: {0}")]
    Config(String),
    /// Refused to erase anything but a single subject's prefix
    #[error("refusing to erase a prefix that is not a single subject's")]
    UnsafePrefix,
    /// The request could not be signed
    #[error("AI sample storage request could not be signed")]
    Signing,
    /// The request failed in transit
    #[error("AI sample storage request failed: {0}")]
    Transport(String),
    /// Storage answered with an error status
    #[error("AI sample storage returned HTTP {status} on {operation}")]
    Status { status: u16, operation: &'static str },
    /// Erasure stopped before the prefix was empty
    #[error("AI sample erasure did not converge")]
    Incomplete,
}

/// Keeps samples by key
#[async_trait]
pub trait SampleStore: Send + Sync {
    /// Write one sample
    async fn put(&self, key: &str, body: Vec<u8>) -> Result<(), StoreError>;

    /// Delete every object under `prefix`, which must be exactly one
    /// subject's prefix (`v1/{subject}/`); answers how many were deleted
    async fn delete_prefix(&self, prefix: &str) -> Result<usize, StoreError>;

    /// Record a later erasure pass, kept until [`Self::clear_erasure`]
    async fn schedule_erasure(&self, erasure: &ScheduledErasure) -> Result<(), StoreError>;

    /// The recorded erasure passes due by `now` (Unix seconds), earliest
    /// first, up to one listing page
    async fn due_erasures(&self, now: u64) -> Result<Vec<ScheduledErasure>, StoreError>;

    /// Remove a recorded erasure pass once it ran
    async fn clear_erasure(&self, erasure: &ScheduledErasure) -> Result<(), StoreError>;
}

/// The erasures among `keys` that are due by `now`
fn due_among(keys: impl IntoIterator<Item = String>, now: u64) -> Vec<ScheduledErasure> {
    keys.into_iter()
        .filter_map(|key| ScheduledErasure::parse(&key))
        .filter(|erasure| erasure.due <= now)
        .collect()
}

/// In-memory store, for tests and local development
#[derive(Debug, Default)]
pub struct MemorySampleStore {
    objects: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl MemorySampleStore {
    /// Every stored key, in order
    pub fn keys(&self) -> Vec<String> {
        self.lock().keys().cloned().collect()
    }

    /// The object at `key`
    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        self.lock().get(key).cloned()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Vec<u8>>> {
        self.objects.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[async_trait]
impl SampleStore for MemorySampleStore {
    async fn put(&self, key: &str, body: Vec<u8>) -> Result<(), StoreError> {
        self.lock().insert(key.to_owned(), body);
        Ok(())
    }

    async fn delete_prefix(&self, prefix: &str) -> Result<usize, StoreError> {
        if !is_subject_prefix(prefix) {
            return Err(StoreError::UnsafePrefix);
        }
        let mut objects = self.lock();
        let before = objects.len();
        objects.retain(|key, _| !key.starts_with(prefix));
        Ok(before - objects.len())
    }

    async fn schedule_erasure(&self, erasure: &ScheduledErasure) -> Result<(), StoreError> {
        self.lock().insert(erasure.key.clone(), Vec::new());
        Ok(())
    }

    async fn due_erasures(&self, now: u64) -> Result<Vec<ScheduledErasure>, StoreError> {
        let keys: Vec<String> = self
            .lock()
            .keys()
            .filter(|key| key.starts_with(ERASURE_MARKER_PREFIX))
            .cloned()
            .collect();
        Ok(due_among(keys, now))
    }

    async fn clear_erasure(&self, erasure: &ScheduledErasure) -> Result<(), StoreError> {
        self.lock().remove(&erasure.key);
        Ok(())
    }
}

/// S3-compatible bucket, path-style (`{endpoint}/{bucket}/{key}`)
pub struct S3SampleStore {
    http: reqwest::Client,
    base: String,
    region: String,
    identity: Identity,
}

impl S3SampleStore {
    /// Build a store from its settings
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Config`] when the endpoint is not an http(s)
    /// URL with a host, the bucket name is not a plain name, or the HTTP
    /// client cannot be built
    pub fn new(config: &AiSamplesStorageConfig) -> Result<Self, StoreError> {
        let endpoint = url::Url::parse(config.endpoint.trim())
            .map_err(|_| StoreError::Config("endpoint is not a URL".to_owned()))?;
        if !matches!(endpoint.scheme(), "http" | "https") || endpoint.host_str().is_none() {
            return Err(StoreError::Config(
                "endpoint must be an http(s) URL with a host".to_owned(),
            ));
        }
        let bucket = config.bucket.trim();
        if bucket.is_empty()
            || !bucket
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.')
        {
            return Err(StoreError::Config("bucket is not a valid bucket name".to_owned()));
        }
        let http = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| StoreError::Config(format!("HTTP client: {e}")))?;
        let credentials = Credentials::new(
            config.access_key_id.trim(),
            config.secret_access_key.expose_secret().trim(),
            None,
            None,
            "synapse-ai-samples",
        );

        Ok(Self {
            http,
            base: format!("{}/{bucket}", endpoint.as_str().trim_end_matches('/')),
            region: config.region.trim().to_owned(),
            identity: credentials.into(),
        })
    }

    /// Send a signed request
    async fn send(
        &self,
        method: http::Method,
        url: &str,
        content_type: Option<&str>,
        body: Vec<u8>,
    ) -> Result<reqwest::Response, StoreError> {
        let mut settings = SigningSettings::default();
        settings.payload_checksum_kind = PayloadChecksumKind::XAmzSha256;
        settings.percent_encoding_mode = PercentEncodingMode::Single;
        settings.uri_path_normalization_mode = UriPathNormalizationMode::Disabled;
        let params = v4::SigningParams::builder()
            .identity(&self.identity)
            .region(&self.region)
            .name("s3")
            .time(SystemTime::now())
            .settings(settings)
            .build()
            .map_err(|_| StoreError::Signing)?
            .into();

        let signed_headers: Vec<(&str, &str)> = content_type.map(|ct| ("content-type", ct)).into_iter().collect();
        let signable = SignableRequest::new(
            method.as_str(),
            url,
            signed_headers.iter().copied(),
            SignableBody::Bytes(&body),
        )
        .map_err(|_| StoreError::Signing)?;
        let (instructions, _signature) = sign(signable, &params).map_err(|_| StoreError::Signing)?.into_parts();

        let mut builder = http::Request::builder().method(method).uri(url);
        if let Some(ct) = content_type {
            builder = builder.header(http::header::CONTENT_TYPE, ct);
        }
        let mut request = builder.body(body).map_err(|_| StoreError::Signing)?;
        instructions.apply_to_request_http1x(&mut request);
        let request = reqwest::Request::try_from(request).map_err(|e| StoreError::Transport(e.to_string()))?;

        self.http
            .execute(request)
            .await
            .map_err(|e| StoreError::Transport(e.without_url().to_string()))
    }

    /// The first page of keys under `prefix`
    async fn list(&self, prefix: &str) -> Result<Vec<String>, StoreError> {
        let mut url = url::Url::parse(&self.base).map_err(|_| StoreError::Config("endpoint".to_owned()))?;
        url.query_pairs_mut()
            .append_pair("list-type", "2")
            .append_pair("max-keys", "1000")
            .append_pair("prefix", prefix);
        let response = self.send(http::Method::GET, url.as_str(), None, Vec::new()).await?;
        let status = response.status();
        if !status.is_success() {
            return Err(StoreError::Status {
                status: status.as_u16(),
                operation: "list",
            });
        }
        let body = response
            .text()
            .await
            .map_err(|e| StoreError::Transport(e.without_url().to_string()))?;
        Ok(parse_list_keys(&body)
            .into_iter()
            .filter(|key| key.starts_with(prefix))
            .collect())
    }

    async fn delete(&self, key: &str) -> Result<(), StoreError> {
        let url = format!("{}/{key}", self.base);
        let response = self.send(http::Method::DELETE, &url, None, Vec::new()).await?;
        let status = response.status();
        if status.is_success() || status == http::StatusCode::NOT_FOUND {
            Ok(())
        } else {
            Err(StoreError::Status {
                status: status.as_u16(),
                operation: "delete",
            })
        }
    }
}

#[async_trait]
impl SampleStore for S3SampleStore {
    async fn put(&self, key: &str, body: Vec<u8>) -> Result<(), StoreError> {
        let url = format!("{}/{key}", self.base);
        let response = self
            .send(http::Method::PUT, &url, Some("application/json"), body)
            .await?;
        let status = response.status();
        if status.is_success() {
            Ok(())
        } else {
            Err(StoreError::Status {
                status: status.as_u16(),
                operation: "put",
            })
        }
    }

    async fn delete_prefix(&self, prefix: &str) -> Result<usize, StoreError> {
        if !is_subject_prefix(prefix) {
            return Err(StoreError::UnsafePrefix);
        }
        let mut deleted = 0;
        let mut previous_first: Option<String> = None;
        for _ in 0..MAX_ERASE_PAGES {
            let keys = self.list(prefix).await?;
            if keys.is_empty() {
                return Ok(deleted);
            }
            // A page that starts where the last one did means deletes are
            // not taking effect, so stop rather than loop
            if previous_first.as_deref() == keys.first().map(String::as_str) {
                return Err(StoreError::Incomplete);
            }
            previous_first = keys.first().cloned();

            let results: Vec<Result<(), StoreError>> = futures_util::stream::iter(keys)
                .map(|key: String| async move { self.delete(&key).await })
                .buffer_unordered(DELETE_CONCURRENCY)
                .collect()
                .await;
            for result in results {
                result?;
                deleted += 1;
            }
        }
        Err(StoreError::Incomplete)
    }

    async fn schedule_erasure(&self, erasure: &ScheduledErasure) -> Result<(), StoreError> {
        self.put(&erasure.key, b"{}".to_vec()).await
    }

    async fn due_erasures(&self, now: u64) -> Result<Vec<ScheduledErasure>, StoreError> {
        Ok(due_among(self.list(ERASURE_MARKER_PREFIX).await?, now))
    }

    async fn clear_erasure(&self, erasure: &ScheduledErasure) -> Result<(), StoreError> {
        // Only ever a marker key, never a sample
        if ScheduledErasure::parse(&erasure.key).is_none() {
            return Err(StoreError::UnsafePrefix);
        }
        self.delete(&erasure.key).await
    }
}

/// The `<Key>` values of a `ListObjectsV2` response
fn parse_list_keys(xml: &str) -> Vec<String> {
    let mut keys = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<Key>") {
        rest = &rest[start + "<Key>".len()..];
        let Some(end) = rest.find("</Key>") else {
            break;
        };
        keys.push(unescape_xml(&rest[..end]));
        rest = &rest[end + "</Key>".len()..];
    }
    keys
}

fn unescape_xml(value: &str) -> String {
    value
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use secrecy::SecretString;
    use wiremock::matchers::{header_exists, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn config(endpoint: &str) -> AiSamplesStorageConfig {
        AiSamplesStorageConfig {
            endpoint: endpoint.to_owned(),
            bucket: "synapse-ai-samples".to_owned(),
            access_key_id: "ak".to_owned(),
            secret_access_key: SecretString::from("sk".to_owned()),
            region: "us-east-1".to_owned(),
        }
    }

    #[test]
    fn list_keys_are_parsed() {
        let xml = "<ListBucketResult><Contents><Key>v1/u/2026/12/18/a.json</Key></Contents>\
                   <Contents><Key>v1/u/a&amp;b.json</Key></Contents></ListBucketResult>";
        assert_eq!(parse_list_keys(xml), ["v1/u/2026/12/18/a.json", "v1/u/a&b.json"]);
        assert!(parse_list_keys("<ListBucketResult/>").is_empty());
    }

    #[test]
    fn bad_settings_are_refused() {
        assert!(S3SampleStore::new(&config("not a url")).is_err());
        assert!(S3SampleStore::new(&config("ftp://host")).is_err());
        let mut bad_bucket = config("http://rustfs:9000");
        bad_bucket.bucket = "a/b".to_owned();
        assert!(S3SampleStore::new(&bad_bucket).is_err());
        assert!(S3SampleStore::new(&config("http://rustfs:9000")).is_ok());
    }

    #[tokio::test]
    async fn memory_store_erases_only_the_subject() {
        let store = MemorySampleStore::default();
        store.put("v1/usr_1/2026/12/18/a.json", vec![1]).await.unwrap();
        store.put("v1/usr_10/2026/12/18/b.json", vec![2]).await.unwrap();
        assert_eq!(store.delete_prefix("v1/usr_1/").await.unwrap(), 1);
        assert_eq!(store.keys(), ["v1/usr_10/2026/12/18/b.json"]);
        assert!(matches!(
            store.delete_prefix("v1/").await,
            Err(StoreError::UnsafePrefix)
        ));
    }

    #[tokio::test]
    async fn s3_put_is_signed_and_path_style() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/synapse-ai-samples/v1/usr_1/2026/12/18/a.json"))
            .and(header_exists("authorization"))
            .and(header_exists("x-amz-content-sha256"))
            .and(header_exists("x-amz-date"))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;
        let store = S3SampleStore::new(&config(&server.uri())).unwrap();
        store.put("v1/usr_1/2026/12/18/a.json", b"{}".to_vec()).await.unwrap();
    }

    #[tokio::test]
    async fn s3_erase_lists_and_deletes_every_key_under_the_prefix() {
        let server = MockServer::start().await;
        let page = "<ListBucketResult><Contents><Key>v1/usr_1/2026/12/18/a.json</Key></Contents>\
                    <Contents><Key>v1/usr_1/2026/12/19/b.json</Key></Contents></ListBucketResult>";
        Mock::given(method("GET"))
            .and(path("/synapse-ai-samples"))
            .and(query_param("prefix", "v1/usr_1/"))
            .respond_with(ResponseTemplate::new(200).set_body_string(page))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/synapse-ai-samples"))
            .and(query_param("prefix", "v1/usr_1/"))
            .respond_with(ResponseTemplate::new(200).set_body_string("<ListBucketResult></ListBucketResult>"))
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/synapse-ai-samples/v1/usr_1/2026/12/18/a.json"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/synapse-ai-samples/v1/usr_1/2026/12/19/b.json"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;

        let store = S3SampleStore::new(&config(&server.uri())).unwrap();
        assert_eq!(store.delete_prefix("v1/usr_1/").await.unwrap(), 2);
    }

    #[tokio::test]
    async fn s3_erase_failure_is_reported() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let store = S3SampleStore::new(&config(&server.uri())).unwrap();
        assert!(matches!(
            store.delete_prefix("v1/usr_1/").await,
            Err(StoreError::Status { status: 503, .. })
        ));
        assert!(matches!(
            store.delete_prefix("v1/").await,
            Err(StoreError::UnsafePrefix)
        ));
    }

    #[tokio::test]
    async fn s3_scheduled_erasures_are_listed_due_first_and_cleared() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/synapse-ai-samples/erasures/000000000100/usr_1"))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;
        let page = "<ListBucketResult><Contents><Key>erasures/000000000100/usr_1</Key></Contents>\
                    <Contents><Key>erasures/000000000500/usr_2</Key></Contents>\
                    <Contents><Key>erasures/junk</Key></Contents></ListBucketResult>";
        Mock::given(method("GET"))
            .and(path("/synapse-ai-samples"))
            .and(query_param("prefix", "erasures/"))
            .respond_with(ResponseTemplate::new(200).set_body_string(page))
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/synapse-ai-samples/erasures/000000000100/usr_1"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;

        let store = S3SampleStore::new(&config(&server.uri())).unwrap();
        let erasure = ScheduledErasure::new("usr_1", 100).unwrap();
        store.schedule_erasure(&erasure).await.unwrap();
        assert_eq!(store.due_erasures(200).await.unwrap(), std::slice::from_ref(&erasure));
        store.clear_erasure(&erasure).await.unwrap();

        let forged = ScheduledErasure {
            key: "v1/usr_1/2026/12/18/a.json".to_owned(),
            subject: "usr_1".to_owned(),
            due: 0,
        };
        assert!(matches!(
            store.clear_erasure(&forged).await,
            Err(StoreError::UnsafePrefix)
        ));
    }
}
