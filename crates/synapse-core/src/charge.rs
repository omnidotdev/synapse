//! Charge ids reported back to the caller of a billed request
//!
//! A managed request that spends the credit wallet places one credit hold,
//! keyed by a fresh id, and settles it under that same key: the key is the
//! idempotency key of the wallet debit Aether writes. Reporting it lets a
//! product refund the charge of a call it could not use (Aether's
//! `credits/.../reverse` route undoes one debit, at most once, by its key).
//!
//! Every billed modality reports its charge ids in [`CHARGE_ID_HEADER`]:
//!
//! - a non-streamed chat completion and an image generation or edit, once
//!   the debit is settled, also as a top-level `charge_ids` JSON array
//! - a streamed chat completion in its initial response headers (the hold is
//!   placed before the stream starts, and settled under that key when it
//!   ends), and again at the end of the stream (see `synapse-llm`)
//! - a speech synthesis, whose body is binary audio, in the header only
//!
//! An id names a debit only once it is settled, and a request that ends up
//! costing nothing settles no debit at all, so reversing an id can answer
//! not found: a consumer retries that a few times with a short backoff, and
//! otherwise treats it as nothing to refund

use std::sync::{Arc, Mutex, PoisonError};

use http::{HeaderMap, HeaderValue};

/// Response header listing a request's wallet charges
///
/// Comma-separated idempotency keys, in settlement order. Absent when the
/// request spends no wallet (BYOK, an included-allowance product, or a
/// request outside managed billing)
pub const CHARGE_ID_HEADER: &str = "x-synapse-charge-id";

/// Top-level JSON field listing a response's wallet charges
pub const CHARGE_IDS_FIELD: &str = "charge_ids";

/// The wallet charges of one request, installed on its extensions by the
/// handler that serves it
#[derive(Debug, Clone, Default)]
pub struct ChargeLedger(Arc<Mutex<Vec<String>>>);

impl ChargeLedger {
    /// Record a wallet charge by its idempotency key, once
    pub fn record(&self, charge_id: String) {
        let mut ids = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if !ids.contains(&charge_id) {
            ids.push(charge_id);
        }
    }

    /// The recorded charges, in order
    #[must_use]
    pub fn ids(&self) -> Vec<String> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Install a fresh ledger on a request's extensions, answering it
    #[must_use]
    pub fn install(extensions: &mut http::Extensions) -> Self {
        let ledger = Self::default();
        extensions.insert(ledger.clone());
        ledger
    }

    /// Set [`CHARGE_ID_HEADER`] to the recorded charges. Nothing is added
    /// when none was recorded
    pub fn write_header(&self, headers: &mut HeaderMap) {
        let ids = self.ids();
        if ids.is_empty() {
            return;
        }
        if let Ok(value) = HeaderValue::from_str(&ids.join(", ")) {
            headers.insert(CHARGE_ID_HEADER, value);
        }
    }

    /// Set the top-level [`CHARGE_IDS_FIELD`] on a JSON object response
    /// body (an empty array when nothing was charged)
    pub fn write_field(&self, body: &mut serde_json::Value) {
        if let Some(fields) = body.as_object_mut() {
            fields.insert(CHARGE_IDS_FIELD.to_owned(), serde_json::Value::from(self.ids()));
        }
    }
}

/// Record a wallet charge on the request's ledger, if it has one
pub fn record_charge(extensions: &http::Extensions, charge_id: &str) {
    if let Some(ledger) = extensions.get::<ChargeLedger>() {
        ledger.record(charge_id.to_owned());
    }
}

/// Parse the charge ids of a [`CHARGE_ID_HEADER`] value
#[must_use]
pub fn parse_charge_ids(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_every_charge_in_order_once() {
        let mut extensions = http::Extensions::new();
        let ledger = ChargeLedger::install(&mut extensions);

        record_charge(&extensions, "charge-1");
        record_charge(&extensions, "charge-2");
        record_charge(&extensions, "charge-1");

        assert_eq!(ledger.ids(), vec!["charge-1".to_owned(), "charge-2".to_owned()]);
    }

    #[test]
    fn a_request_without_a_ledger_records_nothing() {
        record_charge(&http::Extensions::new(), "charge-1");
    }

    #[test]
    fn the_header_lists_every_charge_and_is_absent_without_one() {
        let ledger = ChargeLedger::default();
        let mut headers = HeaderMap::new();
        ledger.write_header(&mut headers);
        assert!(headers.get(CHARGE_ID_HEADER).is_none());

        ledger.record("a".to_owned());
        ledger.record("b".to_owned());
        ledger.write_header(&mut headers);
        let value = headers.get(CHARGE_ID_HEADER).unwrap().to_str().unwrap();
        assert_eq!(value, "a, b");
        assert_eq!(parse_charge_ids(value), vec!["a".to_owned(), "b".to_owned()]);
    }

    #[test]
    fn the_field_is_always_an_array() {
        let ledger = ChargeLedger::default();
        let mut body = serde_json::json!({ "id": "r" });
        ledger.write_field(&mut body);
        assert_eq!(body[CHARGE_IDS_FIELD], serde_json::json!([]));

        ledger.record("a".to_owned());
        ledger.write_field(&mut body);
        assert_eq!(body[CHARGE_IDS_FIELD], serde_json::json!(["a"]));
    }

    #[test]
    fn a_blank_header_has_no_ids() {
        assert!(parse_charge_ids(" , ").is_empty());
    }
}
