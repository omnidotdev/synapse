//! Aether-backed admission and charging of tools that run on Omni's
//! credentials
//!
//! A priced MCP call is reserved exactly like a managed completion (the
//! paying-customer gate, then a credit hold or an included allowance check)
//! and settled as a `tool_call` once it is served. Billing unreachable
//! refuses the call (fail closed)

use synapse_billing::{AetherClient, Reservation, Reserve};
use synapse_core::BillingIdentity;
use synapse_mcp::McpError;
use synapse_mcp::billing::{BillingFuture, ToolBilling, ToolCharge};

/// Charges priced tool calls to the caller's managed spend
#[derive(Debug)]
pub struct AetherToolBilling {
    client: AetherClient,
}

impl AetherToolBilling {
    pub const fn new(client: AetherClient) -> Self {
        Self { client }
    }
}

/// A reserved tool call
struct HeldCall {
    reservation: Reservation,
    price_usd: f64,
    description: String,
}

impl ToolCharge for HeldCall {
    fn served(self: Box<Self>) -> BillingFuture<'static, ()> {
        Box::pin(async move {
            self.reservation.settle(self.price_usd, &self.description).await;
        })
    }

    fn unserved(self: Box<Self>) {
        self.reservation.release();
    }
}

impl ToolBilling for AetherToolBilling {
    fn admit<'a>(
        &'a self,
        identity: &'a BillingIdentity,
        qualified_tool: &'a str,
        price_usd: f64,
    ) -> BillingFuture<'a, Result<Box<dyn ToolCharge>, McpError>> {
        Box::pin(async move {
            let refused = || McpError::PaymentRequired {
                tool: qualified_tool.to_owned(),
            };
            match self
                .client
                .reserve_spend(
                    &identity.app_id,
                    &identity.entity_type,
                    &identity.entity_id,
                    price_usd,
                    false,
                    "tool_call",
                )
                .await
            {
                Ok(Reserve::Reserved(reservation)) => Ok(Box::new(HeldCall {
                    reservation: *reservation,
                    price_usd,
                    description: format!("mcp/{qualified_tool}"),
                }) as Box<dyn ToolCharge>),
                Ok(_) => Err(refused()),
                Err(e) => {
                    tracing::error!(error = %e, entity_id = %identity.entity_id, "spend reservation failed, refusing a paid tool call");
                    Err(McpError::BillingUnavailable)
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use secrecy::SecretString;
    use synapse_core::BillingMode;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn identity() -> BillingIdentity {
        BillingIdentity {
            app_id: "synapse".to_owned(),
            entity_type: "user".to_owned(),
            entity_id: "usr_1".to_owned(),
            mode: BillingMode::Managed,
            plan: Some("pro".to_owned()),
        }
    }

    fn billing(server: &MockServer) -> AetherToolBilling {
        let client = AetherClient::new(
            format!("{}/", server.uri()).parse().unwrap(),
            SecretString::from("aether-key".to_owned()),
        )
        .unwrap();
        AetherToolBilling::new(client)
    }

    #[tokio::test]
    async fn a_covered_call_is_held_then_settled_as_a_tool_call() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/credits/synapse/user/usr_1/holds"))
            .and(body_partial_json(
                serde_json::json!({ "amount": 0.01, "referenceType": "tool_call" }),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held" })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/credits/synapse/user/usr_1/holds/settle"))
            .and(body_partial_json(serde_json::json!({
                "amount": 0.01, "referenceType": "tool_call", "description": "mcp/search__web"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "settled" })))
            .expect(1)
            .mount(&server)
            .await;

        let charge = billing(&server).admit(&identity(), "search__web", 0.01).await.unwrap();
        charge.served().await;
    }

    #[tokio::test]
    async fn an_uncovered_call_is_refused() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/credits/synapse/user/usr_1/holds"))
            .respond_with(ResponseTemplate::new(402).set_body_json(serde_json::json!({
                "error": "Insufficient credits", "balance": 0.0, "available": 0.0
            })))
            .mount(&server)
            .await;

        let result = billing(&server).admit(&identity(), "search__web", 0.01).await;

        assert!(matches!(result, Err(McpError::PaymentRequired { .. })));
    }

    #[tokio::test]
    async fn an_unreachable_aether_refuses_the_call() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;

        let result = billing(&server).admit(&identity(), "search__web", 0.01).await;

        assert!(matches!(result, Err(McpError::BillingUnavailable)));
    }
}
