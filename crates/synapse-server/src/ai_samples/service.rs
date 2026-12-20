//! Background capture: consent check, sample build, and write
//!
//! The request path only enqueues (never waits); a bounded queue and a
//! bounded number of in-flight captures keep memory modest, and a full
//! queue drops the sample. Every failure is logged without the token,
//! prompt, or output and swallowed

use std::sync::Arc;

use synapse_llm::capture::{Exchange, SampleSink, UserToken};
use tokio::sync::{Semaphore, mpsc};

use super::consent::{Consent, ConsentResolver};
use super::sample::build_sample;
use super::store::SampleStore;

/// Exchanges waiting for capture
const QUEUE_CAPACITY: usize = 16;

/// Captures verified and written at once
const MAX_IN_FLIGHT: usize = 2;

/// Hands exchanges to the background capture worker
pub struct CaptureService {
    consent: Arc<ConsentResolver>,
    queue: mpsc::Sender<Exchange>,
    app_ids: Vec<String>,
    max_sample_bytes: usize,
}

impl CaptureService {
    /// Start the capture worker on the current runtime, capturing calls made
    /// with keys of the products in `app_ids` only
    pub fn spawn(
        consent: Arc<ConsentResolver>,
        store: Arc<dyn SampleStore>,
        app_ids: Vec<String>,
        max_sample_bytes: usize,
    ) -> Arc<Self> {
        let (queue, mut receiver) = mpsc::channel::<Exchange>(QUEUE_CAPACITY);
        let worker_consent = Arc::clone(&consent);
        tokio::spawn(async move {
            let permits = Arc::new(Semaphore::new(MAX_IN_FLIGHT));
            while let Some(exchange) = receiver.recv().await {
                let Ok(permit) = Arc::clone(&permits).acquire_owned().await else {
                    break;
                };
                let consent = Arc::clone(&worker_consent);
                let store = Arc::clone(&store);
                tokio::spawn(async move {
                    capture(&consent, store.as_ref(), exchange, max_sample_bytes).await;
                    drop(permit);
                });
            }
        });
        Arc::new(Self {
            consent,
            queue,
            app_ids,
            max_sample_bytes,
        })
    }
}

impl SampleSink for CaptureService {
    fn wants(&self, token: &UserToken, product: &str) -> bool {
        self.app_ids.iter().any(|id| id == product) && self.consent.precheck(token.secret())
    }

    fn max_sample_bytes(&self) -> usize {
        self.max_sample_bytes
    }

    fn offer(&self, exchange: Exchange) {
        match self.queue.try_send(exchange) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                tracing::warn!("AI sample capture queue is full, sample dropped");
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                tracing::warn!("AI sample capture worker stopped, sample dropped");
            }
        }
    }
}

/// Capture one exchange if its user consented
async fn capture(consent: &ConsentResolver, store: &dyn SampleStore, exchange: Exchange, max_sample_bytes: usize) {
    let subject = match consent.resolve(exchange.token.secret()).await {
        Ok(Consent::Granted(subject)) => subject,
        Ok(Consent::Withheld) => return,
        Err(e) => {
            tracing::warn!(error = %e, "AI sample consent check failed, sample not captured");
            return;
        }
    };

    let built = match build_sample(
        &subject,
        &exchange,
        jiff::Timestamp::now(),
        uuid::Uuid::new_v4(),
        max_sample_bytes,
    ) {
        Ok(built) => built,
        Err(e) => {
            tracing::warn!(error = %e, product = %exchange.product, "AI sample not captured");
            return;
        }
    };
    drop(exchange);

    if let Err(e) = store.put(&built.key, built.body).await {
        tracing::warn!(error = %e, "AI sample write failed, sample not captured");
    }
}
