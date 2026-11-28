#![allow(clippy::must_use_candidate, clippy::missing_errors_doc)]

pub mod access;
pub mod billing;
pub mod cache;
pub mod downstream;
pub mod error;
pub mod index;
pub mod router;
pub mod url_guard;

pub use error::McpError;
pub use router::mcp_router;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use access::AccessController;
use billing::ToolBilling;
use downstream::manager::DownstreamManager;
use index::ToolIndex;
use synapse_config::McpConfig;

/// Shared MCP subsystem state
pub struct McpState {
    /// Manages connections to downstream MCP servers
    pub downstream: DownstreamManager,
    /// Tool-level access controller
    pub access: AccessController,
    /// Full-text search index for tools (None if no tools available)
    pub tool_index: Option<ToolIndex>,
    /// Retail USD per call of each server that runs on Omni's credentials
    pub prices: HashMap<String, f64>,
    /// Servers whose call arguments may only name public URLs
    pub url_guarded: HashSet<String>,
    /// Admits and charges priced calls (none: priced tools are refused)
    pub billing: Option<Arc<dyn ToolBilling>>,
}

impl McpState {
    /// Initialize the MCP subsystem from configuration
    ///
    /// Connects to all configured servers, aggregates tools,
    /// and builds the search index.
    pub async fn new(config: &McpConfig) -> Result<Self, McpError> {
        let access = AccessController::new(&config.servers);
        let downstream = DownstreamManager::connect(config).await;

        // Build search index from aggregated tools
        let tool_index = if downstream.tools().is_empty() {
            None
        } else {
            Some(ToolIndex::build(downstream.tools())?)
        };

        tracing::info!(
            servers = downstream.server_count(),
            tools = downstream.tools().len(),
            "MCP subsystem initialized"
        );

        let prices = config
            .servers
            .iter()
            .filter_map(|(name, server)| server.price_per_call_usd.map(|price| (name.clone(), price)))
            .collect();
        let url_guarded = config
            .servers
            .iter()
            .filter(|(_, server)| server.block_private_urls)
            .map(|(name, _)| name.clone())
            .collect();

        Ok(Self {
            downstream,
            access,
            tool_index,
            prices,
            url_guarded,
            billing: None,
        })
    }

    /// Admit and charge priced tool calls through `billing`
    #[must_use]
    pub fn with_billing(mut self, billing: Arc<dyn ToolBilling>) -> Self {
        self.billing = Some(billing);
        self
    }

    /// Admit a call to `server_name`: refuse a non-public URL argument on a
    /// guarded server, and a priced tool to a caller who cannot pay for it.
    /// Answers the reservation to charge once the call is served
    ///
    /// # Errors
    ///
    /// Returns the refusal
    pub async fn admit_call(
        &self,
        server_name: &str,
        qualified_tool: &str,
        arguments: Option<&serde_json::Map<String, serde_json::Value>>,
        identity: Option<&synapse_core::BillingIdentity>,
    ) -> Result<Option<Box<dyn billing::ToolCharge>>, McpError> {
        if self.url_guarded.contains(server_name) {
            url_guard::check_arguments(qualified_tool, arguments).await?;
        }

        let Some(&price) = self.prices.get(server_name) else {
            return Ok(None);
        };
        let refused = || McpError::PaymentRequired {
            tool: qualified_tool.to_owned(),
        };
        // BYOK and anonymous callers bring no Omni billing, so Omni's
        // credentials are never spent on them
        let identity = identity
            .filter(|identity| identity.mode == synapse_core::BillingMode::Managed)
            .ok_or_else(refused)?;
        let billing = self.billing.as_ref().ok_or_else(refused)?;
        billing.admit(identity, qualified_tool, price).await.map(Some)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use synapse_core::{BillingIdentity, BillingMode};

    use super::*;
    use crate::billing::BillingFuture;

    /// Admits when `allow`, recording every charge
    struct FakeBilling {
        allow: bool,
        charged: Mutex<Vec<(String, f64)>>,
    }

    struct FakeCharge;

    impl crate::billing::ToolCharge for FakeCharge {
        fn served(self: Box<Self>) -> BillingFuture<'static, ()> {
            Box::pin(async {})
        }

        fn unserved(self: Box<Self>) {}
    }

    impl ToolBilling for FakeBilling {
        fn admit<'a>(
            &'a self,
            _: &'a BillingIdentity,
            tool: &'a str,
            price: f64,
        ) -> BillingFuture<'a, Result<Box<dyn crate::billing::ToolCharge>, McpError>> {
            Box::pin(async move {
                if self.allow {
                    self.charged.lock().unwrap().push((tool.to_owned(), price));
                    Ok(Box::new(FakeCharge) as Box<dyn crate::billing::ToolCharge>)
                } else {
                    Err(McpError::PaymentRequired { tool: "t".to_owned() })
                }
            })
        }
    }

    async fn state(billing: Option<Arc<dyn ToolBilling>>) -> McpState {
        McpState {
            downstream: DownstreamManager::connect(&McpConfig::default()).await,
            access: AccessController::new(&indexmap::IndexMap::new()),
            tool_index: None,
            prices: HashMap::from([("search".to_owned(), 0.01)]),
            url_guarded: HashSet::from(["fetch".to_owned()]),
            billing,
        }
    }

    fn identity(mode: BillingMode) -> BillingIdentity {
        BillingIdentity {
            app_id: "synapse".to_owned(),
            entity_type: "user".to_owned(),
            entity_id: "usr_1".to_owned(),
            mode,
            plan: Some("pro".to_owned()),
        }
    }

    fn fake(allow: bool) -> Arc<FakeBilling> {
        Arc::new(FakeBilling {
            allow,
            charged: Mutex::new(Vec::new()),
        })
    }

    #[tokio::test]
    async fn a_priced_tool_is_refused_without_managed_billing() {
        let state = state(Some(fake(true))).await;

        for caller in [None, Some(identity(BillingMode::Byok))] {
            let result = state.admit_call("search", "search__web", None, caller.as_ref()).await;
            assert!(matches!(result, Err(McpError::PaymentRequired { .. })));
        }
    }

    #[tokio::test]
    async fn a_priced_tool_is_refused_when_no_billing_is_wired() {
        let state = state(None).await;

        let result = state
            .admit_call("search", "search__web", None, Some(&identity(BillingMode::Managed)))
            .await;

        assert!(matches!(result, Err(McpError::PaymentRequired { .. })));
    }

    #[tokio::test]
    async fn a_priced_tool_follows_the_spend_check() {
        let managed = identity(BillingMode::Managed);

        let billing = fake(true);
        let paying = state(Some(billing.clone())).await;
        assert!(
            paying
                .admit_call("search", "search__web", None, Some(&managed))
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(*billing.charged.lock().unwrap(), vec![("search__web".to_owned(), 0.01)]);

        let refused = state(Some(fake(false))).await;
        assert!(
            refused
                .admit_call("search", "search__web", None, Some(&managed))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn an_unpriced_tool_is_free_for_anyone() {
        let state = state(None).await;

        assert!(
            state
                .admit_call("other", "other__tool", None, None)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn a_guarded_server_refuses_internal_urls() {
        let state = state(None).await;
        let arguments = serde_json::json!({ "url": "http://169.254.169.254/latest/meta-data/" })
            .as_object()
            .cloned()
            .unwrap();

        let result = state.admit_call("fetch", "fetch__fetch", Some(&arguments), None).await;

        assert!(matches!(result, Err(McpError::BlockedUrl { .. })));
    }
}
