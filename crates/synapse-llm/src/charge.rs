//! Charge ids reported back to the caller of a billed request
//!
//! Shared by every billed modality, so it lives in `synapse-core`; see
//! [`synapse_core::ChargeLedger`] for the contract

pub use synapse_core::{CHARGE_ID_HEADER, CHARGE_IDS_FIELD, ChargeLedger, parse_charge_ids, record_charge};
