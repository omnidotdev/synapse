//! End-to-end spend routing through `LlmState`: a product that includes AI in
//! its tier (Posture C, e.g. myfi) is checked against and charged to its
//! allowance meter in credits and never touches the credit wallet, while a
//! credit product (Posture A, e.g. facet) is unchanged

use std::collections::HashMap;
use std::time::Duration;

use futures_util::StreamExt;
use secrecy::SecretString;
use synapse_billing::{AetherClient, MeterKeys, SpendPolicy, UsageRecorder};
use synapse_config::{LlmConfig, LlmProviderConfig, LlmProviderType, ModelConfig, ModelProfileConfig};
use synapse_core::{BillingIdentity, BillingMode, MarginPolicy, RequestContext};
use url::Url;
use wiremock::matchers::{method, path, path_regex};
use wiremock::{Match, Mock, MockServer, Request, ResponseTemplate};

use crate::error::LlmError;
use crate::state::LlmState;
use crate::types::{CompletionRequest, StreamEvent};

pub const MODEL: &str = "gpt-test";

// Request estimate: a 4000-char prompt is 1000 input tokens, plus max_tokens
// 1000 output, at $1000/Mtok in and $2000/Mtok out: $3 upstream, $6 retail at
// the 2.0 product margin, 600 credits
pub const ESTIMATED_CREDITS: f64 = 600.0;
// Actual usage: 1000 input + 500 output tokens: $2 upstream, $4 retail, 400 credits
pub const ACTUAL_CREDITS: f64 = 400.0;
pub const ACTUAL_USD: f64 = 4.0;

/// Matches a numeric query parameter within float tolerance
pub struct QueryApprox(pub &'static str, pub f64);

impl Match for QueryApprox {
    fn matches(&self, request: &Request) -> bool {
        request
            .url
            .query_pairs()
            .find(|(k, _)| k == self.0)
            .and_then(|(_, v)| v.parse::<f64>().ok())
            .is_some_and(|v| (v - self.1).abs() < 1e-6)
    }
}

/// Matches a numeric top-level JSON body field within float tolerance
pub struct BodyApprox(pub &'static str, pub f64);

impl Match for BodyApprox {
    fn matches(&self, request: &Request) -> bool {
        serde_json::from_slice::<serde_json::Value>(&request.body)
            .ok()
            .and_then(|body| body.get(self.0).and_then(serde_json::Value::as_f64))
            .is_some_and(|v| (v - self.1).abs() < 1e-6)
    }
}

/// State that reserves managed spend in the mocked Aether
pub async fn llm_state(provider: &MockServer, aether: &MockServer) -> LlmState {
    let mut config = LlmConfig::default();
    config.providers.insert(
        "mock".to_owned(),
        LlmProviderConfig {
            provider_type: LlmProviderType::Openai,
            api_key: Some(SecretString::from("provider-key")),
            base_url: Some(format!("{}/v1", provider.uri()).parse().unwrap()),
            models: ModelConfig::default(),
            headers: Vec::new(),
            forward_authorization: false,
            rate_limit: None,
        },
    );
    config.routing.models = vec![ModelProfileConfig {
        provider: "mock".to_owned(),
        model: MODEL.to_owned(),
        display_name: None,
        context_window: 200_000,
        input_per_mtok: 1000.0,
        output_per_mtok: 2000.0,
        quality: 0.9,
        capabilities: synapse_config::ModelCapabilities::default(),
        long_context_pricing: None,
    }];

    let mut state = LlmState::from_config(config).await.unwrap();
    state.set_margin_policy(MarginPolicy {
        default_app_id: "synapse".to_owned(),
        provider_margins: HashMap::new(),
        tier_margins: HashMap::new(),
        product_margins: HashMap::from([("myfi".to_owned(), 2.0), ("facet".to_owned(), 2.0)]),
        default_product_margin: 2.0,
    });

    let client = AetherClient::new(
        Url::parse(&format!("{}/", aether.uri())).unwrap(),
        SecretString::from("aether-key".to_owned()),
    )
    .unwrap()
    .with_spend_policy(SpendPolicy::new(HashMap::from([(
        "myfi".to_owned(),
        "ai_credits".to_owned(),
    )])));
    state.set_usage_recorder(UsageRecorder::new(client.clone(), MeterKeys::default()));
    state.set_billing_client(client);
    state
}

pub fn context(app_id: &str, entity_type: &str, entity_id: &str) -> RequestContext {
    let mut ctx = RequestContext::empty();
    ctx.billing_identity = Some(BillingIdentity {
        app_id: app_id.to_owned(),
        entity_type: entity_type.to_owned(),
        entity_id: entity_id.to_owned(),
        mode: BillingMode::Managed,
        plan: Some("pro".to_owned()),
    });
    ctx
}

pub fn request(stream: bool) -> CompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": format!("mock/{MODEL}"),
        "messages": [{ "role": "user", "content": "x".repeat(4000) }],
        "params": { "max_tokens": 1000 },
        "stream": stream,
    }))
    .unwrap()
}

pub async fn mount_completion(provider: &MockServer, times: u64) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "groceries" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500 }
        })))
        .expect(times)
        .mount(provider)
        .await;
}

pub async fn mount_streamed_completion(provider: &MockServer) {
    let chunk = serde_json::json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "groceries" }, "finish_reason": "stop" }]
    });
    let usage = serde_json::json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [],
        "usage": { "prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500 }
    });
    let body = format!("data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n");

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .expect(1)
        .mount(provider)
        .await;
}

/// The token and request meters every managed request records, as today
pub async fn mount_usage_meters(aether: &MockServer) {
    Mock::given(method("POST"))
        .and(path_regex(
            r"^/usage/[a-z]+/[a-z]+/[a-z0-9_]+/(input_tokens|output_tokens|requests|messages)/record$",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "eventId": "e" })))
        .mount(aether)
        .await;
}

pub async fn forbid_wallet(aether: &MockServer) {
    Mock::given(path_regex(r"^/credits/"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .named("an included-allowance product must never touch the credit wallet")
        .mount(aether)
        .await;
}

async fn mount_allowance_check(aether: &MockServer, allowed: bool) {
    Mock::given(method("GET"))
        .and(path("/usage/myfi/organization/org_1/ai_credits/check"))
        .and(QueryApprox("additionalUsage", ESTIMATED_CREDITS))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "allowed": allowed, "current": 0, "limit": 1000
        })))
        .expect(1)
        .named("allowance check with the estimate in credits")
        .mount(aether)
        .await;
}

async fn mount_allowance_record(aether: &MockServer, times: u64) {
    Mock::given(method("POST"))
        .and(path("/usage/myfi/organization/org_1/ai_credits/record"))
        .and(BodyApprox("delta", ACTUAL_CREDITS))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "eventId": "e" })))
        .expect(times)
        .named("allowance record with the actual cost in credits")
        .mount(aether)
        .await;
}

/// Wait for a fire-and-forget request to reach the mock
pub async fn wait_for_request(server: &MockServer, url_path: &str) {
    for _ in 0..100 {
        let seen = server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .any(|r| r.url.path() == url_path);
        if seen {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("no request to {url_path}");
}

#[tokio::test]
async fn allowance_product_is_checked_and_charged_in_credits_never_the_wallet() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 1).await;
    forbid_wallet(&aether).await;
    mount_allowance_check(&aether, true).await;
    mount_allowance_record(&aether, 1).await;
    mount_usage_meters(&aether).await;

    let state = llm_state(&provider, &aether).await;

    let response = state
        .complete(request(false), context("myfi", "organization", "org_1"))
        .await
        .unwrap();

    assert!(response.usage.is_some());
    // Token and request meters still record as for every managed request
    wait_for_request(&aether, "/usage/myfi/organization/org_1/requests/record").await;
}

#[tokio::test]
async fn exhausted_allowance_is_refused_with_402_before_the_provider_is_called() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    forbid_wallet(&aether).await;
    mount_allowance_check(&aether, false).await;
    mount_allowance_record(&aether, 0).await;

    let state = llm_state(&provider, &aether).await;

    let err = state
        .complete(request(false), context("myfi", "organization", "org_1"))
        .await
        .unwrap_err();

    assert!(matches!(err, LlmError::AllowanceExhausted));
    assert_eq!(
        synapse_core::HttpError::status_code(&err),
        http::StatusCode::PAYMENT_REQUIRED
    );
    assert!(!err.is_retryable(), "a 402 must never fail over to a backup model");
}

#[tokio::test]
async fn streamed_allowance_usage_is_charged_in_credits_never_the_wallet() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_streamed_completion(&provider).await;
    forbid_wallet(&aether).await;
    mount_allowance_check(&aether, true).await;
    mount_allowance_record(&aether, 1).await;
    mount_usage_meters(&aether).await;

    let state = llm_state(&provider, &aether).await;

    let (_, mut stream) = state
        .complete_stream(request(true), context("myfi", "organization", "org_1"))
        .await
        .unwrap();
    let mut saw_usage = false;
    while let Some(event) = stream.next().await {
        saw_usage |= matches!(event, Ok(StreamEvent::Usage(_)));
    }

    assert!(saw_usage);
    wait_for_request(&aether, "/usage/myfi/organization/org_1/ai_credits/record").await;
}

#[tokio::test]
async fn streamed_exhausted_allowance_is_refused_before_streaming() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    forbid_wallet(&aether).await;
    mount_allowance_check(&aether, false).await;

    let state = llm_state(&provider, &aether).await;

    let result = state
        .complete_stream(request(true), context("myfi", "organization", "org_1"))
        .await;

    assert!(matches!(result, Err(LlmError::AllowanceExhausted)));
}

#[tokio::test]
async fn an_unreachable_allowance_check_fails_closed() {
    // An included allowance is Omni-paid AI too, so without its check the
    // request is refused rather than served unmetered
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    forbid_wallet(&aether).await;
    Mock::given(method("GET"))
        .and(path("/usage/myfi/organization/org_1/ai_credits/check"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    let result = state
        .complete(request(false), context("myfi", "organization", "org_1"))
        .await;

    assert!(matches!(result, Err(LlmError::BillingUnavailable)));
}

#[tokio::test]
async fn wallet_product_is_unchanged() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 1).await;
    mount_usage_meters(&aether).await;
    Mock::given(path_regex(r"/ai_credits/"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .named("a credit product must not use an allowance meter")
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .and(BodyApprox("amount", ESTIMATED_CREDITS / 100.0))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 50.0 })),
        )
        .expect(1)
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/settle"))
        .and(BodyApprox("amount", ACTUAL_USD))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "success": true, "balance": 46.0
        })))
        .expect(1)
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    state
        .complete(request(false), context("facet", "user", "usr_1"))
        .await
        .unwrap();
}

#[tokio::test]
async fn wallet_product_short_on_credits_is_still_insufficient_credits() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(
            ResponseTemplate::new(402).set_body_json(
                serde_json::json!({ "error": "Insufficient credits", "balance": 0.5, "available": 0.5 }),
            ),
        )
        .expect(1)
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    let err = state
        .complete(request(false), context("facet", "user", "usr_1"))
        .await
        .unwrap_err();

    assert!(matches!(err, LlmError::InsufficientCredits { .. }));
}

async fn mount_unreachable_wallet_check(aether: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(ResponseTemplate::new(503))
        .mount(aether)
        .await;
}

#[tokio::test]
async fn an_unreachable_wallet_check_fails_closed_with_503_not_402() {
    // A zero-balance user with a warm entitlement cache must not be served
    // free while Aether is down: the request is refused before the provider
    // is called, as a retryable outage rather than "out of credits"
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    mount_unreachable_wallet_check(&aether).await;
    Mock::given(method("POST"))
        .and(path_regex(r"^/credits/.*/holds/settle$"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    let err = state
        .complete(request(false), context("facet", "user", "usr_1"))
        .await
        .unwrap_err();

    assert!(matches!(err, LlmError::BillingUnavailable));
    assert_eq!(
        synapse_core::HttpError::status_code(&err),
        http::StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(synapse_core::HttpError::error_type(&err), "billing_unavailable_error");
}

#[tokio::test]
async fn an_unreachable_wallet_check_fails_closed_for_streams() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    mount_unreachable_wallet_check(&aether).await;

    let state = llm_state(&provider, &aether).await;

    let result = state
        .complete_stream(request(true), context("facet", "user", "usr_1"))
        .await;

    assert!(matches!(result, Err(LlmError::BillingUnavailable)));
}

#[tokio::test]
async fn the_default_products_own_wallet_also_fails_closed() {
    // Direct Synapse managed keys bill the gateway's own app's wallet
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    Mock::given(method("POST"))
        .and(path("/credits/synapse/user/usr_1/holds"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    let err = state
        .complete(request(false), context("synapse", "user", "usr_1"))
        .await
        .unwrap_err();

    assert!(matches!(err, LlmError::BillingUnavailable));
}

#[tokio::test]
async fn byok_requests_never_reach_the_spend_check() {
    // BYOK has no spend check, so an Aether outage cannot refuse it
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 1).await;
    mount_usage_meters(&aether).await;
    Mock::given(path_regex(r"^/credits/"))
        .respond_with(ResponseTemplate::new(503))
        .expect(0)
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;
    let mut ctx = context("facet", "user", "usr_1");
    if let Some(identity) = ctx.billing_identity.as_mut() {
        identity.mode = BillingMode::Byok;
    }
    ctx.provider_keys
        .insert("mock".to_owned(), SecretString::from("user-key".to_owned()));

    state.complete(request(false), ctx).await.unwrap();
}

#[tokio::test]
async fn post_usage_wallet_debits_are_settlements() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 1).await;
    mount_usage_meters(&aether).await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 50.0 })),
        )
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/settle"))
        .and(BodyApprox("amount", ACTUAL_USD))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "success": true, "balance": -1.0
        })))
        .expect(1)
        .named("the post-usage debit is sent as a settlement")
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    state
        .complete(request(false), context("facet", "user", "usr_1"))
        .await
        .unwrap();
}

#[tokio::test]
async fn a_rejected_settlement_debit_never_fails_the_served_request_or_retries() {
    // The response was already served; a debit Aether refuses is logged for
    // reconciliation and attempted exactly once
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 1).await;
    mount_usage_meters(&aether).await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 50.0 })),
        )
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/settle"))
        .respond_with(ResponseTemplate::new(422).set_body_string("unknown property settle"))
        .expect(1)
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    let response = state
        .complete(request(false), context("facet", "user", "usr_1"))
        .await
        .unwrap();

    assert!(response.usage.is_some());
}

#[tokio::test]
async fn a_vision_request_is_estimated_with_its_image_tokens() {
    // A 1024x1024 PNG is about 1399 input tokens on top of the 1000 text
    // tokens: (2399 x $1000 + 1000 x $2000) / 1M = $4.399 upstream, $8.798
    // retail at the 2.0 product margin
    use base64::Engine;

    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
    png.extend_from_slice(&1024u32.to_be_bytes());
    png.extend_from_slice(&1024u32.to_be_bytes());
    png.extend_from_slice(&[8, 6, 0, 0, 0]);
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&png)
    );
    let vision_request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": format!("mock/{MODEL}"),
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "x".repeat(4000) },
            { "type": "image", "url": image },
        ]}],
        "params": { "max_tokens": 1000 },
        "stream": false,
    }))
    .unwrap();

    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .and(BodyApprox("amount", 8.798))
        .respond_with(
            ResponseTemplate::new(402).set_body_json(
                serde_json::json!({ "error": "Insufficient credits", "balance": 5.0, "available": 5.0 }),
            ),
        )
        .expect(1)
        .named("credit check priced with the image tokens")
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;

    let err = state
        .complete(vision_request, context("facet", "user", "usr_1"))
        .await
        .unwrap_err();

    assert!(matches!(err, LlmError::InsufficientCredits { .. }));
}

#[tokio::test]
async fn concurrent_requests_cannot_spend_past_the_balance() {
    // Aether places a hold only while the spendable balance covers it, so a
    // balance worth two requests admits two of five concurrent requests and
    // refuses the rest before the provider is ever called
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 2).await;
    mount_usage_meters(&aether).await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held" })))
        .up_to_n_times(2)
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(ResponseTemplate::new(402).set_body_json(serde_json::json!({
            "error": "Insufficient credits", "balance": 12.0, "available": 0.0
        })))
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/settle"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "settled" })))
        .expect(2)
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;
    let results = futures_util::future::join_all(
        (0..5).map(|_| state.complete(request(false), context("facet", "user", "usr_1"))),
    )
    .await;

    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 2);
    assert_eq!(
        results
            .iter()
            .filter(|r| matches!(r, Err(LlmError::InsufficientCredits { .. })))
            .count(),
        3
    );
}

#[tokio::test]
async fn a_settlement_reuses_the_hold_key() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 1).await;
    mount_usage_meters(&aether).await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held" })))
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/settle"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "settled" })))
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;
    state
        .complete(request(false), context("facet", "user", "usr_1"))
        .await
        .unwrap();

    let key_of = |suffix: &str, requests: &[Request]| {
        requests
            .iter()
            .find(|r| r.url.path().ends_with(suffix))
            .and_then(|r| serde_json::from_slice::<serde_json::Value>(&r.body).ok())
            .and_then(|body| body["holdKey"].as_str().map(str::to_owned))
    };
    let received = aether.received_requests().await.unwrap();
    let held = key_of("/holds", &received).expect("a hold was placed");
    assert_eq!(key_of("/holds/settle", &received), Some(held));
}

#[tokio::test]
async fn a_request_the_provider_fails_releases_its_hold_uncharged() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "error": { "message": "bad request", "type": "invalid_request_error" }
        })))
        .mount(&provider)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held" })))
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/release"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "released" })))
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/settle"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .named("an unserved request is never charged")
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;
    let result = state.complete(request(false), context("facet", "user", "usr_1")).await;

    assert!(result.is_err());
    wait_for_request(&aether, "/credits/facet/user/usr_1/holds/release").await;
}

#[tokio::test]
async fn an_unpriced_model_is_refused_before_any_hold_or_provider_call() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_completion(&provider, 0).await;
    Mock::given(path_regex(r"^/credits/"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .named("an unpriced model never reaches billing")
        .mount(&aether)
        .await;

    let state = llm_state(&provider, &aether).await;
    let mut unpriced = request(false);
    unpriced.model = "mock/unpriced-model".to_owned();

    let err = state
        .complete(unpriced, context("facet", "user", "usr_1"))
        .await
        .unwrap_err();

    assert!(matches!(
        err,
        LlmError::ModelNotPriced { .. } | LlmError::ModelNotFound { .. }
    ));
}
