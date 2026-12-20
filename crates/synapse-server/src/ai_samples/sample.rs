//! The stored shape of an AI training sample and where it is kept

use serde::Serialize;
use serde_json::Value;
use synapse_llm::capture::Exchange;

/// Schema of every stored sample
pub const SCHEMA: &str = "omni-ai-sample/v1";

/// Longest subject accepted
const MAX_SUBJECT_LEN: usize = 128;

/// Whether `subject` is safe to build a storage prefix from: non-empty,
/// bounded, and only `[A-Za-z0-9_-]`, so it can never widen or escape the
/// prefix (no `/`, `.`, wildcard, or empty segment)
pub fn is_valid_subject(subject: &str) -> bool {
    !subject.is_empty()
        && subject.len() <= MAX_SUBJECT_LEN
        && subject
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// The prefix holding every sample of `subject`, `None` when the subject is
/// not a valid identifier
pub fn subject_prefix(subject: &str) -> Option<String> {
    is_valid_subject(subject).then(|| format!("v1/{subject}/"))
}

/// Whether `prefix` is exactly one subject's prefix, the only prefix ever
/// erased
pub fn is_subject_prefix(prefix: &str) -> bool {
    prefix
        .strip_prefix("v1/")
        .and_then(|rest| rest.strip_suffix('/'))
        .is_some_and(is_valid_subject)
}

/// Where scheduled erasures are recorded, apart from every sample
pub const ERASURE_MARKER_PREFIX: &str = "erasures/";

/// A later erasure pass recorded for a subject, kept in storage until it
/// runs so it survives a restart and a failed attempt
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledErasure {
    /// The marker's storage key
    pub key: String,
    /// Whose samples are erased
    pub subject: String,
    /// When the pass is due, in Unix seconds
    pub due: u64,
}

impl ScheduledErasure {
    /// A pass for `subject` due at `due`, `None` when the subject is not a
    /// valid identifier
    ///
    /// The key leads with the zero-padded due time, so a listing returns the
    /// earliest passes first
    pub fn new(subject: &str, due: u64) -> Option<Self> {
        is_valid_subject(subject).then(|| Self {
            key: format!("{ERASURE_MARKER_PREFIX}{due:012}/{subject}"),
            subject: subject.to_owned(),
            due,
        })
    }

    /// Read a marker back from its storage key, `None` for any other key
    pub fn parse(key: &str) -> Option<Self> {
        let (due, subject) = key.strip_prefix(ERASURE_MARKER_PREFIX)?.split_once('/')?;
        if due.len() != 12 || !due.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Self::new(subject, due.parse().ok()?).filter(|erasure| erasure.key == key)
    }
}

/// Why a sample was not built
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SampleError {
    #[error("subject is not a valid identifier")]
    InvalidSubject,
    #[error("sample is {size} bytes, over the {limit} byte limit")]
    TooLarge { size: usize, limit: usize },
    #[error("sample could not be serialized")]
    Serialize,
}

/// A serialized sample and its object key
#[derive(Debug)]
pub struct BuiltSample {
    pub key: String,
    pub body: Vec<u8>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Sample<'a> {
    schema: &'static str,
    id: String,
    subject: &'a str,
    product: &'a str,
    model: &'a str,
    endpoint: &'static str,
    captured_at: String,
    prompt: &'a Value,
    output: &'a Value,
}

/// Serialize `exchange` as `subject`'s sample, captured at `now` with `id`,
/// keyed `v1/{subject}/{YYYY}/{MM}/{DD}/{id}.json`
///
/// Only the subject, product, model, endpoint, prompt, and output are kept:
/// no key ids, addresses, headers, or billing data
pub fn build_sample(
    subject: &str,
    exchange: &Exchange,
    now: jiff::Timestamp,
    id: uuid::Uuid,
    max_bytes: usize,
) -> Result<BuiltSample, SampleError> {
    if !is_valid_subject(subject) {
        return Err(SampleError::InvalidSubject);
    }
    let utc = now.to_zoned(jiff::tz::TimeZone::UTC);
    let (year, month, day) = (utc.year(), utc.month(), utc.day());
    let captured_at = format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        utc.hour(),
        utc.minute(),
        utc.second()
    );

    let id = id.to_string();
    let sample = Sample {
        schema: SCHEMA,
        id: id.clone(),
        subject,
        product: &exchange.product,
        model: &exchange.model,
        endpoint: exchange.endpoint.as_str(),
        captured_at,
        prompt: &exchange.prompt,
        output: &exchange.output,
    };
    let body = serde_json::to_vec(&sample).map_err(|_| SampleError::Serialize)?;
    if body.len() > max_bytes {
        return Err(SampleError::TooLarge {
            size: body.len(),
            limit: max_bytes,
        });
    }

    Ok(BuiltSample {
        key: format!("v1/{subject}/{year:04}/{month:02}/{day:02}/{id}.json"),
        body,
    })
}

#[cfg(test)]
mod tests {
    use secrecy::SecretString;
    use serde_json::json;
    use synapse_llm::capture::{CaptureEndpoint, UserToken};

    use super::*;

    fn exchange(prompt: Value) -> Exchange {
        Exchange {
            token: UserToken::new(SecretString::from("eyJ.secret.token".to_owned())),
            product: "facet".to_owned(),
            endpoint: CaptureEndpoint::Messages,
            model: "claude-sonnet-5-5".to_owned(),
            prompt,
            output: json!({ "content": [{ "type": "text", "text": "hi" }], "stopReason": "end_turn" }),
        }
    }

    #[test]
    fn subjects_are_validated_strictly() {
        assert!(is_valid_subject("usr_01HXYZ-abc"));
        assert!(is_valid_subject("3f2c1a9e-1b2c-4d5e-8f90-123456789abc"));
        for bad in ["", "a/b", "..", "a.b", "a b", "*", "a%2F", "ü", &"a".repeat(129)] {
            assert!(!is_valid_subject(bad), "{bad:?} must be refused");
            assert!(subject_prefix(bad).is_none());
        }
        assert_eq!(subject_prefix("usr_1").as_deref(), Some("v1/usr_1/"));
    }

    #[test]
    fn scheduled_erasures_round_trip_through_their_key() {
        let erasure = ScheduledErasure::new("usr_1", 1_766_000_000).unwrap();
        assert_eq!(erasure.key, "erasures/001766000000/usr_1");
        assert_eq!(ScheduledErasure::parse(&erasure.key), Some(erasure));
        assert!(ScheduledErasure::new("a/b", 1).is_none());
        for key in [
            "erasures/1766000000/usr_1",
            "erasures/001766000000/",
            "erasures/001766000000/a/b",
            "erasures/00176600000x/usr_1",
            "v1/usr_1/2026/12/18/a.json",
        ] {
            assert!(ScheduledErasure::parse(key).is_none(), "{key}");
        }
    }

    #[test]
    fn only_a_single_subject_prefix_is_erasable() {
        assert!(is_subject_prefix("v1/usr_1/"));
        assert!(!is_subject_prefix("v1/"));
        assert!(!is_subject_prefix("v1//"));
        assert!(!is_subject_prefix("v1/usr_1"));
        assert!(!is_subject_prefix("v1/a/b/"));
        assert!(!is_subject_prefix(""));
    }

    #[test]
    fn a_sample_has_the_documented_shape_and_key() {
        let now: jiff::Timestamp = "2026-12-18T09:08:07Z".parse().unwrap();
        let id = uuid::Uuid::nil();
        let built = build_sample(
            "usr_1",
            &exchange(json!({ "messages": [{ "role": "user", "content": "hello" }] })),
            now,
            id,
            1 << 20,
        )
        .unwrap();
        assert_eq!(
            built.key,
            "v1/usr_1/2026/12/18/00000000-0000-0000-0000-000000000000.json"
        );
        let sample: Value = serde_json::from_slice(&built.body).unwrap();
        assert_eq!(sample["schema"], "omni-ai-sample/v1");
        assert_eq!(sample["subject"], "usr_1");
        assert_eq!(sample["product"], "facet");
        assert_eq!(sample["model"], "claude-sonnet-5-5");
        assert_eq!(sample["endpoint"], "messages");
        assert_eq!(sample["capturedAt"], "2026-12-18T09:08:07Z");
        assert_eq!(sample["prompt"]["messages"][0]["content"], "hello");
        assert_eq!(sample["output"]["stopReason"], "end_turn");
        let keys: Vec<&String> = sample.as_object().unwrap().keys().collect();
        assert_eq!(keys.len(), 9, "no extra fields: {keys:?}");
        assert!(!String::from_utf8(built.body).unwrap().contains("secret"));
    }

    #[test]
    fn an_oversized_sample_is_refused() {
        let big = "x".repeat(2048);
        let err = build_sample(
            "usr_1",
            &exchange(json!({ "messages": [{ "role": "user", "content": big }] })),
            jiff::Timestamp::now(),
            uuid::Uuid::new_v4(),
            1024,
        )
        .unwrap_err();
        assert!(matches!(err, SampleError::TooLarge { limit: 1024, .. }));
    }

    #[test]
    fn a_sample_for_an_invalid_subject_is_refused() {
        let err = build_sample(
            "../other",
            &exchange(json!({})),
            jiff::Timestamp::now(),
            uuid::Uuid::new_v4(),
            1 << 20,
        )
        .unwrap_err();
        assert_eq!(err, SampleError::InvalidSubject);
    }
}
