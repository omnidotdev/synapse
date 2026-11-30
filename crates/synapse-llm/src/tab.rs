//! What a managed request has been charged so far, settled once against its
//! reservation
//!
//! A request can bill more than one attempt (a cascade bills its discarded
//! first attempt alongside the escalation), but its credit hold is settled
//! exactly once. Each billed attempt adds its charge to the request's tab,
//! carried on the request's extensions, and the tab's total is what the
//! reservation settles at

use std::sync::{Arc, Mutex, PoisonError};

#[derive(Debug, Default)]
struct Totals {
    charged_usd: f64,
    attempts: u32,
    unpriced: bool,
}

/// The running charge of one managed request
#[derive(Debug, Clone, Default)]
pub struct SpendTab {
    totals: Arc<Mutex<Totals>>,
    /// The provider and model the request's reservation was priced on
    basis: Option<Arc<(String, String)>>,
}

impl SpendTab {
    /// A tab for a request whose reservation was priced on `provider/model`
    ///
    /// An attempt served by a model with no price of its own (never
    /// expected: an unpriced model is not served to a managed request) is
    /// charged its reported usage at this model's price, rather than the
    /// whole reserved estimate
    pub fn priced_on(provider: &str, model: &str) -> Self {
        Self {
            totals: Arc::default(),
            basis: Some(Arc::new((provider.to_owned(), model.to_owned()))),
        }
    }

    /// The provider and model the reservation was priced on
    pub fn basis(&self) -> Option<(&str, &str)> {
        self.basis
            .as_deref()
            .map(|(provider, model)| (provider.as_str(), model.as_str()))
    }

    /// Add one billed attempt's retail charge, or `None` when it could not be
    /// priced at all (it is then charged at the reserved estimate)
    pub fn add(&self, charge_usd: Option<f64>) {
        let mut totals = self.totals.lock().unwrap_or_else(PoisonError::into_inner);
        totals.attempts += 1;
        match charge_usd {
            Some(charge) => totals.charged_usd += charge.max(0.0),
            None => totals.unpriced = true,
        }
    }

    /// Whether any attempt was billed
    pub fn billed(&self) -> bool {
        self.totals.lock().unwrap_or_else(PoisonError::into_inner).attempts > 0
    }

    /// The amount to settle a reservation of `estimate_usd` at: the billed
    /// total, or the estimate when an attempt could not be priced at all or
    /// none was recorded for a served request
    pub fn amount(&self, estimate_usd: f64) -> f64 {
        let totals = self.totals.lock().unwrap_or_else(PoisonError::into_inner);
        if totals.unpriced || totals.attempts == 0 {
            totals.charged_usd.max(estimate_usd)
        } else {
            totals.charged_usd
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpendTab;

    #[test]
    fn a_tab_sums_every_billed_attempt() {
        let tab = SpendTab::default();
        tab.add(Some(0.25));
        tab.add(Some(0.5));
        assert!(tab.billed());
        assert!((tab.amount(9.0) - 0.75).abs() < 1e-9);
    }

    #[test]
    fn an_attempt_that_cannot_be_priced_at_all_charges_at_least_the_estimate() {
        let tab = SpendTab::default();
        tab.add(Some(0.25));
        tab.add(None);
        assert!((tab.amount(2.0) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn a_served_request_with_no_recorded_attempt_charges_the_estimate() {
        let tab = SpendTab::default();
        assert!(!tab.billed());
        assert!((tab.amount(1.5) - 1.5).abs() < 1e-9);
    }

    #[test]
    fn a_tab_remembers_the_model_its_reservation_was_priced_on() {
        assert_eq!(SpendTab::priced_on("openai", "gpt").basis(), Some(("openai", "gpt")));
        assert_eq!(SpendTab::default().basis(), None);
    }
}
