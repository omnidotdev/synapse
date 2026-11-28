//! Admission and charging of calls to tools that run on Omni's credentials
//!
//! A server with a `price_per_call_usd` spends Omni's own upstream account
//! (e.g. a search API key) on every call, so its tools are served only to a
//! managed billing identity whose price is reserved first, and each served
//! call is charged against that reservation. The gateway wires the
//! Aether-backed implementation; with none wired, priced tools are refused
//! (fail closed)

use std::future::Future;
use std::pin::Pin;

use synapse_core::BillingIdentity;

use crate::error::McpError;

/// Boxed future returned by [`ToolBilling`]
pub type BillingFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A reserved priced call, charged once it is served or freed when it is not
pub trait ToolCharge: Send {
    /// Charge the served call
    fn served(self: Box<Self>) -> BillingFuture<'static, ()>;

    /// Free the reservation of a call that was never served
    fn unserved(self: Box<Self>);
}

/// Admits calls to priced tools
pub trait ToolBilling: Send + Sync {
    /// Reserve `price_usd` for one call to `qualified_tool` (`server__tool`)
    /// by `identity`
    ///
    /// # Errors
    ///
    /// Returns [`McpError::PaymentRequired`] when the price is not covered or
    /// the caller is not a paying customer, and
    /// [`McpError::BillingUnavailable`] when billing cannot be reached
    fn admit<'a>(
        &'a self,
        identity: &'a BillingIdentity,
        qualified_tool: &'a str,
        price_usd: f64,
    ) -> BillingFuture<'a, Result<Box<dyn ToolCharge>, McpError>>;
}
