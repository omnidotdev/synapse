#![allow(clippy::missing_errors_doc, clippy::must_use_candidate)]

mod circuit;
pub mod client;
pub mod error;
pub mod paying;
pub mod recorder;
pub mod reserve;
mod retry;
pub mod spend;
pub mod types;

pub use client::{AetherClient, round_up_to_ledger_precision};
pub use error::BillingError;
pub use paying::{PayingCustomerGate, WalletAccess};
pub use recorder::{MeterKeys, UsageEvent, UsageRecorder};
pub use reserve::{HOLD_TTL, Reservation, Reserve, RetryPolicy};
pub use spend::{CREDITS_PER_USD, SpendCharge, SpendCheck, SpendPolicy, SpendSettlement, SpendTarget, usd_to_credits};
pub use types::{CreditCheckResponse, CreditDeductRequest, CreditDeductResponse, CreditFundingResponse};
