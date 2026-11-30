//! Reserve, then settle: managed spend is held before a request is served
//!
//! A wallet-billed request places a credit hold in Aether for its estimated
//! cost before the provider is called. Aether places the hold only when the
//! spendable balance (the balance less holds already in flight) covers it, in
//! one atomic update, so a burst of concurrent requests can never together
//! spend past zero. Once served, the hold is settled at the actual cost under
//! the same key, which is generated once per request and reused by every
//! retry, so a settlement is applied exactly once.
//!
//! Settlement is durable: a settlement Aether cannot take right now is retried
//! in the background through the hold's lifetime, and a hold whose settlement
//! never lands (the gateway restarted) is charged in full by Aether when it
//! expires. A request that was never served releases its hold instead. A
//! reservation dropped without either (the request was cancelled mid-call)
//! is settled at its estimate, since the provider may already have billed it.
//!
//! An included allowance product has no hold (its meter has no reservation),
//! so it keeps the pre-request check and records its settlement with the same
//! stable key and retries

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use secrecy::ExposeSecret;
use serde::{Deserialize, Serialize};

use crate::client::{AetherClient, counts_as_outage, round_up_to_ledger_precision};
use crate::error::BillingError;
use crate::paying::WalletAccess;
use crate::spend::{SpendCharge, SpendTarget, usd_to_credits};
use crate::types::CreditDeductRequest;

/// Lifetime of a credit hold, after which Aether charges it in full
pub const HOLD_TTL: Duration = Duration::from_secs(15 * 60);

/// How long settlement and release are retried: the hold's lifetime less a
/// margin, after which Aether's expiry charges the hold instead
const RETRY_WINDOW: Duration = Duration::from_secs(14 * 60);

/// Backoff for retried settlements and releases
#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    /// First delay before a retry, doubled on each attempt
    pub initial: Duration,
    /// Longest delay between retries
    pub max: Duration,
    /// Give up after this long (the hold then expires and is charged)
    pub window: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            initial: Duration::from_secs(2),
            max: Duration::from_secs(60),
            window: RETRY_WINDOW,
        }
    }
}

/// Outcome of reserving a request's estimated spend
#[derive(Debug)]
pub enum Reserve {
    /// Covered: serve the request, then settle or release the reservation
    Reserved(Box<Reservation>),
    /// The credit wallet's spendable balance cannot cover the estimate
    InsufficientCredits {
        /// Spendable balance in USD (the balance less holds in flight)
        balance: f64,
    },
    /// The product's included allowance cannot cover the estimate
    AllowanceExhausted,
    /// Not a paying customer, so the wallet may not be spent at all
    PaymentRequired,
}

/// A request's reserved spend, to be settled once it is served or released
/// when it is not
#[derive(Debug)]
pub struct Reservation {
    pending: Option<Pending>,
}

#[derive(Debug, Clone)]
struct Pending {
    client: AetherClient,
    app_id: String,
    entity_type: String,
    entity_id: String,
    /// Generated once per request: the hold key, the settlement's idempotency
    /// key, and the charge id a product reverses by
    key: String,
    estimated_usd: f64,
    reference_type: String,
    /// The allowance meter, or `None` for a wallet hold
    meter_key: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PlaceHoldRequest<'a> {
    amount: f64,
    hold_key: &'a str,
    ttl_seconds: u64,
    reference_type: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SettleHoldRequest<'a> {
    hold_key: &'a str,
    amount: f64,
    description: &'a str,
    reference_type: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReleaseHoldRequest<'a> {
    hold_key: &'a str,
}

#[derive(Deserialize)]
struct HoldRefused {
    #[serde(default)]
    available: f64,
}

#[derive(Deserialize)]
struct Ack {}

impl AetherClient {
    /// Reserve a managed request's estimated spend before serving it
    ///
    /// A wallet product passes the paying-customer gate (when set) and then
    /// places a credit hold for the estimate; an included allowance product
    /// checks its allowance meter. `on_free_model` lets a card-verified free
    /// account spend its wallet on the product's free model
    ///
    /// # Errors
    ///
    /// Returns an error if Aether is unreachable or answers with an error.
    /// The request must then be refused: managed spend is never served
    /// without a reservation
    pub async fn reserve_spend(
        &self,
        app_id: &str,
        entity_type: &str,
        entity_id: &str,
        estimated_usd: f64,
        on_free_model: bool,
        reference_type: &str,
    ) -> Result<Reserve, BillingError> {
        if !estimated_usd.is_finite() {
            return Err(BillingError::Api {
                status: 0,
                message: format!("invalid spend estimate {estimated_usd}"),
            });
        }
        let estimated_usd = round_up_to_ledger_precision(estimated_usd.max(0.0));
        let pending = |meter_key: Option<String>| Pending {
            client: self.clone(),
            app_id: app_id.to_owned(),
            entity_type: entity_type.to_owned(),
            entity_id: entity_id.to_owned(),
            key: uuid::Uuid::new_v4().to_string(),
            estimated_usd,
            reference_type: reference_type.to_owned(),
            meter_key,
        };

        match self.spend_policy.target(app_id) {
            SpendTarget::Wallet => {
                if let Some(gate) = &self.paying_customer_gate {
                    let allowed = match self.wallet_access_with(gate, app_id, entity_type, entity_id).await? {
                        WalletAccess::Paying => true,
                        WalletAccess::FreeAllowance => on_free_model,
                        WalletAccess::Denied => false,
                    };
                    if !allowed {
                        return Ok(Reserve::PaymentRequired);
                    }
                }

                let pending = pending(None);
                match self.place_hold(&pending).await {
                    Ok(()) => Ok(Reserve::Reserved(Box::new(Reservation::new(pending)))),
                    Err(BillingError::Api { status: 402, message }) => {
                        let balance = serde_json::from_str::<HoldRefused>(&message).map_or(0.0, |r| r.available);
                        Ok(Reserve::InsufficientCredits { balance })
                    }
                    Err(e) => Err(e),
                }
            }
            SpendTarget::Allowance { meter_key } => {
                let response = self
                    .check_usage(app_id, entity_type, entity_id, meter_key, usd_to_credits(estimated_usd))
                    .await?;
                if response.allowed {
                    Ok(Reserve::Reserved(Box::new(Reservation::new(pending(Some(
                        meter_key.to_owned(),
                    ))))))
                } else {
                    Ok(Reserve::AllowanceExhausted)
                }
            }
        }
    }

    async fn post_credits<B: Serialize + Sync>(
        &self,
        pending: &Pending,
        path: &str,
        body: &B,
    ) -> Result<(), BillingError> {
        let url = self
            .base_url
            .join(&format!(
                "credits/{}/{}/{}/{path}",
                pending.app_id, pending.entity_type, pending.entity_id
            ))
            .map_err(|e| BillingError::Api {
                status: 0,
                message: format!("invalid URL: {e}"),
            })?;

        self.circuit.check()?;

        let result = self
            .http
            .post(url)
            .header("x-service-api-key", self.service_api_key.expose_secret())
            .json(body)
            .send()
            .await;

        self.read_response::<Ack>(result).await.map(|_| ())
    }

    async fn place_hold(&self, pending: &Pending) -> Result<(), BillingError> {
        let body = PlaceHoldRequest {
            amount: pending.estimated_usd,
            hold_key: &pending.key,
            ttl_seconds: HOLD_TTL.as_secs(),
            reference_type: &pending.reference_type,
        };
        self.post_credits(pending, "holds", &body).await
    }
}

/// Whether a failed settlement or release may succeed on a later attempt
fn is_transient(error: &BillingError) -> bool {
    match error {
        BillingError::Api { status, .. } => reqwest::StatusCode::from_u16(*status).is_ok_and(counts_as_outage),
        BillingError::Request(_) | BillingError::CircuitOpen => true,
        _ => false,
    }
}

impl Pending {
    /// One attempt at charging `amount_usd`
    async fn settle_once(&self, amount_usd: f64, description: &str) -> Result<(), BillingError> {
        let amount = round_up_to_ledger_precision(amount_usd.max(0.0));
        if self.meter_key.is_none() {
            let body = SettleHoldRequest {
                hold_key: &self.key,
                amount,
                description,
                reference_type: &self.reference_type,
            };
            match self.client.post_credits(self, "holds/settle", &body).await {
                // The hold is gone (never expected): record the spend as a
                // settlement debit under the same key so it is still billed
                Err(BillingError::Api { status: 404, .. }) => {
                    let request = CreditDeductRequest {
                        amount,
                        description: Some(description.to_owned()),
                        idempotency_key: Some(self.key.clone()),
                        reference_type: Some(self.reference_type.clone()),
                        reference_id: None,
                        settle: true,
                    };
                    self.client
                        .deduct_credits(&self.app_id, &self.entity_type, &self.entity_id, &request)
                        .await
                        .map(|_| ())
                }
                other => other,
            }
        } else {
            if amount <= 0.0 {
                return Ok(());
            }
            let charge = SpendCharge {
                amount_usd: amount,
                description: description.to_owned(),
                idempotency_key: self.key.clone(),
                reference_type: self.reference_type.clone(),
            };
            self.client
                .settle_once(&self.app_id, &self.entity_type, &self.entity_id, &charge)
                .await
                .map(|_| ())
        }
    }

    async fn release_once(&self) -> Result<(), BillingError> {
        if self.meter_key.is_some() {
            return Ok(());
        }
        let body = ReleaseHoldRequest { hold_key: &self.key };
        self.client.post_credits(self, "holds/release", &body).await
    }

    /// Settle in the background, retrying transient failures through the
    /// retry window
    fn spawn_settle(self, amount_usd: f64, description: String, policy: RetryPolicy) {
        spawn(async move {
            retry(
                policy,
                || self.settle_once(amount_usd, &description),
                |e| {
                    tracing::error!(
                        error = %e,
                        app_id = %self.app_id,
                        entity_id = %self.entity_id,
                        hold_key = %self.key,
                        amount_usd,
                        reconcile = true,
                        "managed spend settlement did not land; a wallet hold is charged in full on expiry"
                    );
                },
            )
            .await;
        });
    }

    fn spawn_release(self, policy: RetryPolicy) {
        spawn(async move {
            retry(
                policy,
                || self.release_once(),
                |e| {
                    tracing::error!(
                        error = %e,
                        app_id = %self.app_id,
                        entity_id = %self.entity_id,
                        hold_key = %self.key,
                        "credit hold release did not land; the hold is charged on expiry"
                    );
                },
            )
            .await;
        });
    }
}

/// Most settlements and releases retrying in the background at once, so a
/// long outage cannot grow tasks without bound. Past it a wallet hold is
/// left to Aether's expiry, which charges it in full
const MAX_RETRYING: usize = 10_000;

static RETRYING: AtomicUsize = AtomicUsize::new(0);

fn spawn<F: std::future::Future<Output = ()> + Send + 'static>(task: F) {
    if RETRYING.fetch_add(1, Ordering::Relaxed) >= MAX_RETRYING {
        RETRYING.fetch_sub(1, Ordering::Relaxed);
        tracing::error!(
            reconcile = true,
            "too many settlements retrying; the hold is charged on expiry"
        );
        return;
    }
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            task.await;
            RETRYING.fetch_sub(1, Ordering::Relaxed);
        });
    } else {
        RETRYING.fetch_sub(1, Ordering::Relaxed);
        tracing::error!("no async runtime to settle managed spend; the hold is charged on expiry");
    }
}

/// Run `attempt` until it succeeds, fails permanently, or the window closes
async fn retry<F, Fut>(policy: RetryPolicy, mut attempt: F, on_give_up: impl FnOnce(&BillingError))
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<(), BillingError>>,
{
    let started = tokio::time::Instant::now();
    let mut delay = policy.initial;
    loop {
        match attempt().await {
            Ok(()) => return,
            Err(e) if is_transient(&e) && started.elapsed() + delay < policy.window => {
                tracing::warn!(error = %e, retry_in_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX), "retrying managed spend settlement");
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(policy.max);
            }
            Err(e) => {
                on_give_up(&e);
                return;
            }
        }
    }
}

impl Reservation {
    const fn new(pending: Pending) -> Self {
        Self { pending: Some(pending) }
    }

    /// The request's stable key (the hold key and charge id)
    #[must_use]
    pub fn key(&self) -> &str {
        self.pending.as_ref().map_or("", |p| p.key.as_str())
    }

    /// The reserved estimate in USD
    #[must_use]
    pub fn estimated_usd(&self) -> f64 {
        self.pending.as_ref().map_or(0.0, |p| p.estimated_usd)
    }

    /// Whether the reservation is a credit wallet hold (its settlement is a
    /// wallet debit a product can reverse by [`Self::key`])
    #[must_use]
    pub fn is_wallet(&self) -> bool {
        self.pending.as_ref().is_some_and(|p| p.meter_key.is_none())
    }

    /// Charge the served request's actual cost
    ///
    /// Tries once inline and answers whether the charge landed; a transient
    /// failure is retried in the background with the same key, so the charge
    /// is applied exactly once either way
    pub async fn settle(mut self, actual_usd: f64, description: &str) -> bool {
        let Some(pending) = self.pending.take() else {
            return false;
        };
        let policy = pending.client.settle_retry;
        match pending.settle_once(actual_usd, description).await {
            Ok(()) => true,
            Err(e) if is_transient(&e) => {
                tracing::warn!(error = %e, hold_key = %pending.key, "settlement failed, retrying in the background");
                pending.spawn_settle(actual_usd, description.to_owned(), policy);
                false
            }
            Err(e) => {
                tracing::error!(
                    error = %e,
                    app_id = %pending.app_id,
                    entity_id = %pending.entity_id,
                    hold_key = %pending.key,
                    amount_usd = actual_usd,
                    reconcile = true,
                    "Aether refused the managed spend settlement; a wallet hold is charged in full on expiry"
                );
                false
            }
        }
    }

    /// The charge id a product reverses this request's wallet debit by (the
    /// hold key, which its settlement debit is written under), or `None`
    /// for an allowance product, which debits no wallet
    #[must_use]
    pub fn charge_id(&self) -> Option<&str> {
        self.is_wallet().then(|| self.key())
    }

    /// Charge the served request's actual cost like [`Self::settle`],
    /// answering the charge id of the wallet debit it writes
    ///
    /// `None` when no debit is written: an allowance product, or a charge
    /// that rounds to nothing. The id is answered even when the settlement
    /// did not land inline, since a retried settlement and a hold captured
    /// on expiry are both written under the same key
    pub async fn settle_charge(self, actual_usd: f64, description: &str) -> Option<String> {
        let debits = round_up_to_ledger_precision(actual_usd.max(0.0)) > 0.0;
        let charge_id = self.charge_id().filter(|_| debits).map(str::to_owned);
        self.settle(actual_usd, description).await;
        charge_id
    }

    /// Settle in the background without waiting (a stream's final usage)
    pub fn settle_in_background(mut self, actual_usd: f64, description: String) {
        if let Some(pending) = self.pending.take() {
            let policy = pending.client.settle_retry;
            pending.spawn_settle(actual_usd, description, policy);
        }
    }

    /// Free the reservation without charging, for a request that was never
    /// served
    pub fn release(mut self) {
        if let Some(pending) = self.pending.take() {
            let policy = pending.client.settle_retry;
            pending.spawn_release(policy);
        }
    }
}

impl Drop for Reservation {
    // Neither settled nor released: the request was cancelled mid-call, and
    // the provider may already have billed it, so it is charged its estimate
    fn drop(&mut self) {
        if let Some(pending) = self.pending.take() {
            let policy = pending.client.settle_retry;
            let estimate = pending.estimated_usd;
            pending.spawn_settle(estimate, "cancelled request".to_owned(), policy);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Duration;

    use secrecy::SecretString;
    use url::Url;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    use super::{Reserve, RetryPolicy};
    use crate::client::AetherClient;
    use crate::spend::SpendPolicy;

    fn client(server: &MockServer) -> AetherClient {
        AetherClient::new(
            Url::parse(&format!("{}/", server.uri())).unwrap(),
            SecretString::from("test-key".to_owned()),
        )
        .unwrap()
        .with_settle_retry(RetryPolicy {
            initial: Duration::from_millis(10),
            max: Duration::from_millis(20),
            window: Duration::from_secs(5),
        })
    }

    async fn mount_hold(server: &MockServer, status: u16, body: serde_json::Value) {
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(server)
            .await;
    }

    async fn reserve(client: &AetherClient, estimate: f64) -> Reserve {
        client
            .reserve_spend("beacon", "organization", "org_1", estimate, false, "completion")
            .await
            .unwrap()
    }

    fn hold_key(request: &Request) -> String {
        let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
        body["holdKey"].as_str().unwrap().to_owned()
    }

    async fn requests_to(server: &MockServer, suffix: &str) -> Vec<Request> {
        server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .filter(|r| r.url.path().ends_with(suffix))
            .collect()
    }

    /// Wait for background settlement to reach `suffix` `count` times
    async fn wait_for(server: &MockServer, suffix: &str, count: usize) -> Vec<Request> {
        for _ in 0..200 {
            let seen = requests_to(server, suffix).await;
            if seen.len() >= count {
                return seen;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        requests_to(server, suffix).await
    }

    #[tokio::test]
    async fn a_wallet_request_places_a_hold_for_its_rounded_estimate() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds"))
            .and(body_partial_json(serde_json::json!({
                "amount": 0.0124, "ttlSeconds": 900, "referenceType": "completion"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held" })))
            .expect(1)
            .mount(&server)
            .await;

        let Reserve::Reserved(reservation) = reserve(&client(&server), 0.012_31).await else {
            panic!("expected a reservation");
        };
        let reservation = *reservation;
        assert!(reservation.is_wallet());
        assert!((reservation.estimated_usd() - 0.0124).abs() < 1e-9);
        reservation.release();
    }

    #[tokio::test]
    async fn a_refused_hold_is_insufficient_credits_with_the_spendable_balance() {
        let server = MockServer::start().await;
        mount_hold(
            &server,
            402,
            serde_json::json!({ "error": "Insufficient credits", "balance": 1.0, "available": 0.02 }),
        )
        .await;

        match reserve(&client(&server), 0.5).await {
            Reserve::InsufficientCredits { balance } => assert!((balance - 0.02).abs() < 1e-9),
            other => panic!("expected insufficient credits, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn an_unreachable_aether_is_an_error_never_a_reservation() {
        let server = MockServer::start().await;
        mount_hold(&server, 503, serde_json::json!({})).await;

        let result = client(&server)
            .reserve_spend("beacon", "organization", "org_1", 0.5, false, "completion")
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn settling_charges_the_actual_cost_under_the_hold_key() {
        let server = MockServer::start().await;
        mount_hold(&server, 200, serde_json::json!({ "status": "held" })).await;
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds/settle"))
            .and(body_partial_json(serde_json::json!({ "amount": 0.003 })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "settled" })))
            .expect(1)
            .mount(&server)
            .await;

        let Reserve::Reserved(reservation) = reserve(&client(&server), 0.5).await else {
            panic!("expected a reservation");
        };
        let reservation = *reservation;
        let key = reservation.key().to_owned();
        assert!(reservation.settle(0.003, "openai/gpt").await);

        let held = requests_to(&server, "/holds").await;
        let settled = requests_to(&server, "/holds/settle").await;
        assert_eq!(hold_key(&held[0]), key);
        assert_eq!(hold_key(&settled[0]), key);
    }

    #[tokio::test]
    async fn a_settled_charge_is_named_by_its_hold_key() {
        let server = MockServer::start().await;
        mount_hold(&server, 200, serde_json::json!({ "status": "held" })).await;
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds/settle"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "settled" })))
            .mount(&server)
            .await;

        let Reserve::Reserved(reservation) = reserve(&client(&server), 0.5).await else {
            panic!("expected a reservation");
        };
        let key = reservation.key().to_owned();
        assert_eq!(reservation.charge_id(), Some(key.as_str()));
        assert_eq!(reservation.settle_charge(0.003, "openai/gpt").await, Some(key.clone()));

        // A charge of nothing writes no debit, so it names none
        let Reserve::Reserved(free) = reserve(&client(&server), 0.5).await else {
            panic!("expected a reservation");
        };
        assert_eq!(free.settle_charge(0.0, "openai/gpt").await, None);
        assert_eq!(hold_key(&requests_to(&server, "/holds/settle").await[0]), key);
    }

    #[tokio::test]
    async fn a_failed_settlement_is_retried_with_the_same_key_until_it_lands() {
        let server = MockServer::start().await;
        mount_hold(&server, 200, serde_json::json!({ "status": "held" })).await;
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds/settle"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds/settle"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "settled" })))
            .mount(&server)
            .await;

        let Reserve::Reserved(reservation) = reserve(&client(&server), 0.5).await else {
            panic!("expected a reservation");
        };
        let reservation = *reservation;
        let key = reservation.key().to_owned();
        assert!(!reservation.settle(0.01, "openai/gpt").await);

        let attempts = wait_for(&server, "/holds/settle", 3).await;
        assert_eq!(attempts.len(), 3, "two failures, then the retry that lands");
        assert!(attempts.iter().all(|attempt| hold_key(attempt) == key));
    }

    #[tokio::test]
    async fn a_release_frees_the_hold_without_a_charge() {
        let server = MockServer::start().await;
        mount_hold(&server, 200, serde_json::json!({ "status": "held" })).await;
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds/release"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "released" })))
            .mount(&server)
            .await;

        let Reserve::Reserved(reservation) = reserve(&client(&server), 0.5).await else {
            panic!("expected a reservation");
        };
        let reservation = *reservation;
        reservation.release();

        assert_eq!(wait_for(&server, "/holds/release", 1).await.len(), 1);
        assert!(requests_to(&server, "/holds/settle").await.is_empty());
    }

    #[tokio::test]
    async fn a_dropped_reservation_is_charged_its_estimate() {
        let server = MockServer::start().await;
        mount_hold(&server, 200, serde_json::json!({ "status": "held" })).await;
        Mock::given(method("POST"))
            .and(path("/credits/beacon/organization/org_1/holds/settle"))
            .and(body_partial_json(serde_json::json!({ "amount": 0.5 })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "settled" })))
            .mount(&server)
            .await;

        let Reserve::Reserved(reservation) = reserve(&client(&server), 0.5).await else {
            panic!("expected a reservation");
        };
        let reservation = *reservation;
        drop(reservation);

        assert_eq!(wait_for(&server, "/holds/settle", 1).await.len(), 1);
    }

    #[tokio::test]
    async fn an_allowance_product_checks_its_meter_and_records_once_per_key() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/usage/myfi/organization/org_1/ai_credits/check"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "allowed": true })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/usage/myfi/organization/org_1/ai_credits/record"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "eventId": "e" })))
            .expect(1)
            .mount(&server)
            .await;
        let client = client(&server).with_spend_policy(SpendPolicy::new(HashMap::from([(
            "myfi".to_owned(),
            "ai_credits".to_owned(),
        )])));

        let Reserve::Reserved(reservation) = client
            .reserve_spend("myfi", "organization", "org_1", 0.5, false, "completion")
            .await
            .unwrap()
        else {
            panic!("expected a reservation");
        };
        let reservation = *reservation;
        assert!(!reservation.is_wallet());
        // No wallet debit, so there is no charge to name
        assert_eq!(reservation.charge_id(), None);
        assert_eq!(reservation.settle_charge(0.02, "openai/gpt").await, None);
    }
}
