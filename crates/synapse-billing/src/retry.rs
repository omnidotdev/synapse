//! Retry queue for settlements Aether could not take
//!
//! A served request's charge that fails because Aether is unavailable (the
//! circuit is open, the connection failed, or it answered 5xx / 408 / 429)
//! is queued and retried with the same idempotency key, so a retry after a
//! debit that did land is still applied once. A charge Aether refused (any
//! other 4xx) is never retried, so a bad request cannot loop.
//!
//! The queue is in memory and bounded. A charge still queued when the process
//! exits, one that exhausts its attempts, or one that does not fit is logged
//! at error level with `reconcile = true` and every field needed to replay it

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use tokio::time::Instant;

use crate::client::AetherClient;
use crate::error::BillingError;
use crate::spend::SpendCharge;

/// Most charges held for retry at once
const DEFAULT_CAPACITY: usize = 10_000;

/// Attempts after the first before a charge is given up for reconciliation.
/// With the delay doubling from 5s to a 2 minute ceiling this spans about 35
/// minutes, many times the circuit's 30 second recovery window
const MAX_RETRIES: u32 = 20;

/// Delay before the first retry
const BASE_DELAY: Duration = Duration::from_secs(5);

/// Longest delay between retries
const MAX_DELAY: Duration = Duration::from_secs(120);

/// A charge waiting to be retried
#[derive(Debug, Clone)]
pub struct PendingSettlement {
    pub(crate) app_id: String,
    pub(crate) entity_type: String,
    pub(crate) entity_id: String,
    pub(crate) charge: SpendCharge,
    retries: u32,
    due: Instant,
}

#[derive(Debug)]
struct Queue {
    pending: VecDeque<PendingSettlement>,
    capacity: usize,
    base_delay: Duration,
}

/// Shared, lazily started retry queue (one per client and its clones)
#[derive(Debug, Clone)]
pub struct SettlementRetries {
    queue: Arc<Mutex<Queue>>,
    worker: Arc<OnceLock<()>>,
}

impl Default for SettlementRetries {
    fn default() -> Self {
        Self::new(DEFAULT_CAPACITY, BASE_DELAY)
    }
}

/// Whether a failed settlement means Aether was unavailable, so the same
/// charge may land on a later attempt
pub const fn is_retryable(error: &BillingError) -> bool {
    match error {
        BillingError::CircuitOpen | BillingError::Request(_) => true,
        BillingError::Api { status, .. } => matches!(*status, 408 | 429 | 500..=599),
        _ => false,
    }
}

impl SettlementRetries {
    pub(crate) fn new(capacity: usize, base_delay: Duration) -> Self {
        Self {
            queue: Arc::new(Mutex::new(Queue {
                pending: VecDeque::new(),
                capacity,
                base_delay,
            })),
            worker: Arc::new(OnceLock::new()),
        }
    }

    /// Charges currently waiting for a retry
    pub(crate) fn len(&self) -> usize {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner).pending.len()
    }

    /// Queue a charge for retry, starting the worker on first use
    pub(crate) fn enqueue(
        &self,
        client: &AetherClient,
        app_id: &str,
        entity_type: &str,
        entity_id: &str,
        charge: &SpendCharge,
    ) {
        let pending = {
            let queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
            PendingSettlement {
                app_id: app_id.to_owned(),
                entity_type: entity_type.to_owned(),
                entity_id: entity_id.to_owned(),
                charge: charge.clone(),
                retries: 0,
                due: Instant::now() + queue.base_delay,
            }
        };
        self.push(pending);
        self.start_worker(client);
    }

    fn push(&self, pending: PendingSettlement) {
        let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        if queue.pending.len() >= queue.capacity {
            drop(queue);
            give_up(&pending, "settlement retry queue is full");
            return;
        }
        queue.pending.push_back(pending);
    }

    fn start_worker(&self, client: &AetherClient) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            tracing::warn!("no async runtime for the settlement retry worker, queued charges wait for the next one");
            return;
        };
        self.worker.get_or_init(|| {
            tracing::warn!(
                "settlement retries are held in memory only: a charge still queued when this process exits is \
                 logged for reconciliation, not persisted"
            );
            runtime.spawn(run(self.clone(), client.clone()));
        });
    }

    /// Take every charge due for a retry
    fn take_due(&self, now: Instant) -> Vec<PendingSettlement> {
        let due: VecDeque<_> = {
            let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
            let (due, waiting): (VecDeque<_>, VecDeque<_>) = queue.pending.drain(..).partition(|p| p.due <= now);
            queue.pending = waiting;
            due
        };
        due.into()
    }

    fn base_delay(&self) -> Duration {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner).base_delay
    }
}

/// Retry due charges until the process exits
async fn run(retries: SettlementRetries, client: AetherClient) {
    let base = retries.base_delay();
    let tick = base.min(Duration::from_secs(1)).max(Duration::from_millis(10));
    loop {
        tokio::time::sleep(tick).await;
        for mut pending in retries.take_due(Instant::now()) {
            match client
                .settle_once(
                    &pending.app_id,
                    &pending.entity_type,
                    &pending.entity_id,
                    &pending.charge,
                )
                .await
            {
                Ok(_) => {
                    tracing::info!(
                        app_id = %pending.app_id,
                        entity_id = %pending.entity_id,
                        idempotency_key = %pending.charge.idempotency_key,
                        retries = pending.retries + 1,
                        "queued settlement landed"
                    );
                }
                Err(e) if is_retryable(&e) && pending.retries < MAX_RETRIES => {
                    pending.retries += 1;
                    let backoff = base
                        .saturating_mul(2u32.saturating_pow(pending.retries.min(16)))
                        .min(MAX_DELAY.max(base));
                    pending.due = Instant::now() + backoff;
                    retries.push(pending);
                }
                Err(e) => {
                    let reason = if is_retryable(&e) {
                        "settlement retries exhausted"
                    } else {
                        "Aether refused a queued settlement"
                    };
                    tracing::error!(error = %e, "{reason}");
                    give_up(&pending, reason);
                }
            }
        }
    }
}

/// Log a charge that will not be retried, with everything needed to replay it
fn give_up(pending: &PendingSettlement, reason: &str) {
    tracing::error!(
        app_id = %pending.app_id,
        entity_type = %pending.entity_type,
        entity_id = %pending.entity_id,
        amount_usd = pending.charge.amount_usd,
        idempotency_key = %pending.charge.idempotency_key,
        description = %pending.charge.description,
        reference_type = %pending.charge.reference_type,
        retries = pending.retries,
        reconcile = true,
        "unsettled charge: {reason}"
    );
}
