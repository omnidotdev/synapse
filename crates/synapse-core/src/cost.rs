//! What a billed request cost, reported back in response headers
//!
//! Chat completions, image generations and edits, and speech all report the
//! same three headers. The retail amount is what the wallet debit is
//! settled at: the upstream cost times the product margin, rounded up to the
//! ledger's $0.0001

use std::sync::{Arc, Mutex, PoisonError};

use http::{HeaderMap, HeaderValue};

/// Retail amount charged for the request in US dollars
pub const COST_USD_HEADER: &str = "x-synapse-cost-usd";
/// The retail amount in display credits ($0.01 each)
pub const CREDITS_HEADER: &str = "x-synapse-credits";
/// Upstream provider cost in US dollars, before the margin
pub const PROVIDER_COST_USD_HEADER: &str = "x-synapse-provider-cost-usd";

/// Set the cost headers for a request charged `cost_usd` (already rounded to
/// the ledger precision) for `provider_cost_usd` of upstream spend
pub fn write_cost_headers(headers: &mut HeaderMap, cost_usd: f64, provider_cost_usd: f64) {
    let credits = (cost_usd * 10_000.0).round() / 100.0;
    for (name, value) in [
        (COST_USD_HEADER, decimal(cost_usd, 4)),
        (CREDITS_HEADER, decimal(credits, 2)),
        (PROVIDER_COST_USD_HEADER, decimal(provider_cost_usd, 10)),
    ] {
        if let Ok(value) = HeaderValue::from_str(&value) {
            headers.insert(name, value);
        }
    }
}

/// A non-negative amount as a plain decimal with at most `places` decimal
/// places and no trailing zeros
#[must_use]
pub fn decimal(amount: f64, places: usize) -> String {
    let amount = if amount.is_finite() && amount > 0.0 {
        amount
    } else {
        0.0
    };
    let formatted = format!("{amount:.places$}");
    if formatted.contains('.') {
        formatted.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        formatted
    }
}

/// The cost of one request, installed on its extensions by the handler that
/// serves it and recorded by the server that bills it
#[derive(Debug, Clone, Default)]
pub struct CostRecord(Arc<Mutex<Option<(f64, f64)>>>);

impl CostRecord {
    /// Install a fresh record on a request's extensions, answering it
    #[must_use]
    pub fn install(extensions: &mut http::Extensions) -> Self {
        let record = Self::default();
        extensions.insert(record.clone());
        record
    }

    /// The recorded retail charge and upstream cost, in US dollars
    #[must_use]
    pub fn get(&self) -> Option<(f64, f64)> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Set the cost headers, when a cost was recorded (a request without a
    /// billing identity records none)
    pub fn write_headers(&self, headers: &mut HeaderMap) {
        if let Some((cost_usd, provider_cost_usd)) = self.get() {
            write_cost_headers(headers, cost_usd, provider_cost_usd);
        }
    }
}

/// Record what a request was charged (`cost_usd`, rounded to the ledger
/// precision) for `provider_cost_usd` of upstream spend, if it has a record
pub fn record_cost(extensions: &http::Extensions, cost_usd: f64, provider_cost_usd: f64) {
    if let Some(record) = extensions.get::<CostRecord>() {
        *record.0.lock().unwrap_or_else(PoisonError::into_inner) = Some((cost_usd, provider_cost_usd));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
        headers.get(name).and_then(|v| v.to_str().ok())
    }

    #[test]
    fn a_recorded_cost_is_reported_in_headers() {
        let mut extensions = http::Extensions::new();
        let record = CostRecord::install(&mut extensions);
        record_cost(&extensions, 0.0003, 0.000_15);

        let mut headers = HeaderMap::new();
        record.write_headers(&mut headers);

        assert_eq!(header(&headers, COST_USD_HEADER), Some("0.0003"));
        assert_eq!(header(&headers, CREDITS_HEADER), Some("0.03"));
        assert_eq!(header(&headers, PROVIDER_COST_USD_HEADER), Some("0.00015"));
    }

    #[test]
    fn nothing_is_reported_without_a_recorded_cost() {
        let mut headers = HeaderMap::new();
        CostRecord::default().write_headers(&mut headers);
        assert!(headers.is_empty());
        record_cost(&http::Extensions::new(), 1.0, 1.0);
    }

    #[test]
    fn decimals_drop_trailing_zeros() {
        assert_eq!(decimal(4.0, 4), "4");
        assert_eq!(decimal(0.012_34, 4), "0.0123");
        assert_eq!(decimal(-1.0, 2), "0");
        assert_eq!(decimal(f64::NAN, 2), "0");
    }
}
