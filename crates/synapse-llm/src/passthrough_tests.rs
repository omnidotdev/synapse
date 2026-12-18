//! `POST /v1/messages` to an Anthropic upstream is forwarded verbatim and its
//! response relayed unchanged, while the gateway still resolves the model,
//! picks the key, bills the usage (cache tokens included), and refuses nothing
//! it did not refuse before. A route to any other provider is translated

use std::collections::HashMap;

use axum::body::Body;
use http::{HeaderValue, StatusCode};
use secrecy::SecretString;
use synapse_billing::{AetherClient, MeterKeys, SpendPolicy, UsageRecorder};
use synapse_config::{LlmConfig, LlmProviderConfig, LlmProviderType, ModelConfig, ModelProfileConfig};
use synapse_core::{MarginPolicy, RequestContext};
use tower::ServiceExt;
use url::Url;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::handler::llm_router;
use crate::spend_tests::{context, mount_usage_meters};
use crate::state::LlmState;
use crate::stream_billing_tests::{expect_one_debit, mount_balance, received, wait_for};

const MODEL: &str = "claude-test";
const OPENAI_MODEL: &str = "gpt-test";
const DEDUCT: &str = "/credits/facet/user/usr_1/holds/settle";

fn provider(provider_type: LlmProviderType, server: &MockServer, model: &str) -> LlmProviderConfig {
    LlmProviderConfig {
        provider_type,
        api_key: Some(SecretString::from("provider-key")),
        base_url: Some(format!("{}/v1", server.uri()).parse().unwrap()),
        models: ModelConfig {
            include: vec![format!("^{model}$")],
            ..ModelConfig::default()
        },
        headers: Vec::new(),
        forward_authorization: false,
        rate_limit: None,
    }
}

fn profile(provider: &str, model: &str) -> ModelProfileConfig {
    ModelProfileConfig {
        provider: provider.to_owned(),
        model: model.to_owned(),
        display_name: None,
        context_window: 200_000,
        input_per_mtok: 1000.0,
        output_per_mtok: 2000.0,
        quality: 0.9,
        capabilities: synapse_config::ModelCapabilities::default(),
        long_context_pricing: None,
    }
}

/// A gateway over a mock Anthropic upstream (and a mock `OpenAI` one), pricing
/// both models at $1000/Mtok in and $2000/Mtok out with a 2.0 product margin
async fn router(
    anthropic: &MockServer,
    openai: &MockServer,
    aether: Option<&MockServer>,
    ctx: RequestContext,
) -> axum::Router {
    let mut config = LlmConfig::default();
    config.providers.insert(
        "anthropic".to_owned(),
        provider(LlmProviderType::Anthropic, anthropic, MODEL),
    );
    config.providers.insert(
        "mock".to_owned(),
        provider(LlmProviderType::Openai, openai, OPENAI_MODEL),
    );
    config.routing.models = vec![profile("anthropic", MODEL), profile("mock", OPENAI_MODEL)];

    let mut state = LlmState::from_config(config).await.unwrap();
    if let Some(aether) = aether {
        state.set_margin_policy(MarginPolicy {
            default_app_id: "synapse".to_owned(),
            provider_margins: HashMap::new(),
            tier_margins: HashMap::new(),
            product_margins: HashMap::from([("facet".to_owned(), 2.0)]),
            default_product_margin: 2.0,
        });
        let client = AetherClient::new(
            Url::parse(&format!("{}/", aether.uri())).unwrap(),
            SecretString::from("aether-key".to_owned()),
        )
        .unwrap()
        .with_spend_policy(SpendPolicy::new(HashMap::new()));
        state.set_usage_recorder(UsageRecorder::new(client.clone(), MeterKeys::default()));
        state.set_billing_client(client);
    }
    llm_router(state).layer(axum::Extension(ctx))
}

/// Managed context for facet user `usr_1` carrying the caller's own headers
fn managed_context() -> RequestContext {
    let mut ctx = context("facet", "user", "usr_1");
    caller_headers(&mut ctx);
    ctx
}

fn caller_headers(ctx: &mut RequestContext) {
    let headers = &mut ctx.parts.headers;
    headers.insert(
        "anthropic-beta",
        HeaderValue::from_static("prompt-caching-2024-07-31,context-1m-2025-08-07"),
    );
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer synapse_client_secret"),
    );
    headers.insert("x-api-key", HeaderValue::from_static("synapse_client_key"));
    headers.insert("cookie", HeaderValue::from_static("session=abc"));
    headers.insert("x-client-extra", HeaderValue::from_static("nope"));
}

fn messages_request(body: String) -> http::Request<Body> {
    http::Request::post("/v1/messages")
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap()
}

async fn body_of(response: http::Response<Body>) -> (StatusCode, http::HeaderMap, Vec<u8>) {
    let (parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    (parts.status, parts.headers, bytes.to_vec())
}

/// Messages requests the Anthropic mock received
async fn upstream_requests(server: &MockServer) -> Vec<wiremock::Request> {
    received(server, "/v1/messages").await
}

/// A body only the native passthrough can carry intact: array `system` with
/// `cache_control`, `thinking`, `fallbacks`, and tool fields the internal
/// request has no place for. Formatted unevenly on purpose, so any
/// re-serialization shows
fn rich_body(model: &str, stream: bool) -> String {
    format!(
        r#"{{ "model" : "{model}",
  "max_tokens":1024,"stream":{stream},
  "system":[{{"type":"text","text":"You are terse.","cache_control":{{"type":"ephemeral","ttl":"1h"}}}}],
  "thinking":{{"type":"enabled","budget_tokens":2048}},
  "output_config":{{"effort":"high"}},
  "fallbacks":[{{"model":"claude-other"}}],
  "tools":[{{"name":"read","description":"Read","strict":true,"eager_input_streaming":true,
    "input_schema":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}},
    "cache_control":{{"type":"ephemeral"}}}}],
  "messages":[{{"role":"user","content":[{{"type":"text","text":"hi","cache_control":{{"type":"ephemeral"}}}}]}}]
}}"#
    )
}

const MESSAGE: &str = r#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":100,"output_tokens":50,"cache_creation_input_tokens":1000,"cache_read_input_tokens":10000,"service_tier":"standard"}}"#;

async fn mount_message(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(MESSAGE, "application/json"))
        .mount(server)
        .await;
}

#[tokio::test]
async fn the_body_reaches_anthropic_byte_for_byte_except_the_model() {
    let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
    mount_message(&anthropic).await;
    let app = router(&anthropic, &openai, None, RequestContext::empty()).await;

    let sent = rich_body("anthropic/claude-test", false);
    let (status, _, body) = body_of(app.oneshot(messages_request(sent.clone())).await.unwrap()).await;

    assert_eq!(status, StatusCode::OK);
    // The response is relayed as received, nothing added to it
    assert_eq!(body, MESSAGE.as_bytes());

    let upstream = upstream_requests(&anthropic).await;
    assert_eq!(upstream.len(), 1);
    assert_eq!(
        String::from_utf8(upstream[0].body.clone()).unwrap(),
        sent.replace("\"anthropic/claude-test\"", "\"claude-test\"")
    );
}

#[tokio::test]
async fn a_body_already_naming_the_resolved_model_is_forwarded_untouched() {
    let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
    mount_message(&anthropic).await;
    let app = router(&anthropic, &openai, None, RequestContext::empty()).await;

    let sent = rich_body("claude-test", false);
    let (status, ..) = body_of(app.oneshot(messages_request(sent.clone())).await.unwrap()).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(upstream_requests(&anthropic).await[0].body, sent.as_bytes());
}

#[tokio::test]
async fn only_whitelisted_client_headers_reach_anthropic() {
    let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
    mount_message(&anthropic).await;
    let mut ctx = RequestContext::empty();
    caller_headers(&mut ctx);
    let app = router(&anthropic, &openai, None, ctx).await;

    let (status, ..) = body_of(
        app.oneshot(messages_request(rich_body("anthropic/claude-test", false)))
            .await
            .unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    let upstream = &upstream_requests(&anthropic).await[0];
    let header = |name: &str| upstream.headers.get(name).map(|v| v.to_str().unwrap().to_owned());
    assert_eq!(
        header("anthropic-beta").as_deref(),
        Some("prompt-caching-2024-07-31,context-1m-2025-08-07")
    );
    assert_eq!(header("anthropic-version").as_deref(), Some("2023-06-01"));
    // The gateway's key, never the caller's
    assert_eq!(header("x-api-key").as_deref(), Some("provider-key"));
    assert_eq!(header("authorization"), None);
    assert_eq!(header("cookie"), None);
    assert_eq!(header("x-client-extra"), None);
}

#[tokio::test]
async fn the_api_version_defaults_when_the_client_sends_none() {
    let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
    mount_message(&anthropic).await;
    let app = router(&anthropic, &openai, None, RequestContext::empty()).await;

    body_of(
        app.oneshot(messages_request(rich_body("anthropic/claude-test", false)))
            .await
            .unwrap(),
    )
    .await;

    let upstream = &upstream_requests(&anthropic).await[0];
    assert_eq!(upstream.headers.get("anthropic-version").unwrap(), "2023-06-01");
    assert!(upstream.headers.get("anthropic-beta").is_none());
}

const STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-test\",\"content\":[],\"usage\":{\"input_tokens\":100,\"cache_creation_input_tokens\":1000,\"cache_read_input_tokens\":10000,\"output_tokens\":1}}}\n\n",
    "event: ping\n",
    "data: {\"type\": \"ping\"}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":50}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

#[tokio::test]
async fn a_stream_is_relayed_unchanged() {
    let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(STREAM, "text/event-stream"))
        .mount(&anthropic)
        .await;
    let app = router(&anthropic, &openai, None, RequestContext::empty()).await;

    let (status, headers, body) = body_of(
        app.oneshot(messages_request(rich_body("anthropic/claude-test", true)))
            .await
            .unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get("content-type").unwrap(), "text/event-stream");
    assert_eq!(body, STREAM.as_bytes());
}

#[tokio::test]
async fn non_stream_usage_with_cache_tokens_is_billed_at_the_cache_rates() {
    let (anthropic, openai, aether) = (
        MockServer::start().await,
        MockServer::start().await,
        MockServer::start().await,
    );
    mount_message(&anthropic).await;
    mount_balance(&aether).await;
    mount_usage_meters(&aether).await;
    // 100 in ($0.10) + 50 out ($0.10) + 1000 written at 1.25x ($1.25) + 10000
    // read at 0.1x ($1.00) = $2.45 upstream, $4.90 retail at the 2.0 margin
    expect_one_debit(&aether, 4.9).await;
    let app = router(&anthropic, &openai, Some(&aether), managed_context()).await;

    let response = app
        .oneshot(messages_request(rich_body("anthropic/claude-test", false)))
        .await
        .unwrap();
    let (status, headers, body) = body_of(response).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, MESSAGE.as_bytes());
    assert_eq!(headers.get(synapse_core::COST_USD_HEADER).unwrap(), "4.9");
    assert_eq!(headers.get(synapse_core::PROVIDER_COST_USD_HEADER).unwrap(), "2.45");
    wait_for(&aether, DEDUCT, 1).await;
    // The managed key, not the caller's, paid for the call
    assert_eq!(
        upstream_requests(&anthropic).await[0].headers.get("x-api-key").unwrap(),
        "provider-key"
    );
}

#[tokio::test]
async fn streamed_usage_with_cache_tokens_is_billed_at_the_cache_rates() {
    let (anthropic, openai, aether) = (
        MockServer::start().await,
        MockServer::start().await,
        MockServer::start().await,
    );
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(STREAM, "text/event-stream"))
        .mount(&anthropic)
        .await;
    mount_balance(&aether).await;
    mount_usage_meters(&aether).await;
    expect_one_debit(&aether, 4.9).await;
    let app = router(&anthropic, &openai, Some(&aether), managed_context()).await;

    let response = app
        .oneshot(messages_request(rich_body("anthropic/claude-test", true)))
        .await
        .unwrap();
    let (status, _, body) = body_of(response).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, STREAM.as_bytes());
    wait_for(&aether, DEDUCT, 1).await;
}

#[tokio::test]
async fn upstream_errors_pass_through_with_their_status_and_body() {
    for (status, body) in [
        (
            400,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad thinking budget"}}"#,
        ),
        (
            429,
            r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#,
        ),
        (
            529,
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        ),
    ] {
        for stream in [false, true] {
            let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
            Mock::given(method("POST"))
                .and(path("/v1/messages"))
                .respond_with(
                    ResponseTemplate::new(status)
                        .insert_header("retry-after", "7")
                        .set_body_raw(body, "application/json"),
                )
                .mount(&anthropic)
                .await;
            let app = router(&anthropic, &openai, None, RequestContext::empty()).await;

            let response = app
                .oneshot(messages_request(rich_body("anthropic/claude-test", stream)))
                .await
                .unwrap();
            let (got, headers, got_body) = body_of(response).await;

            assert_eq!(got.as_u16(), status);
            assert_eq!(got_body, body.as_bytes());
            assert_eq!(headers.get("retry-after").unwrap(), "7");
            // One attempt: a passthrough never retries or fails over
            assert_eq!(upstream_requests(&anthropic).await.len(), 1);
        }
    }
}

#[tokio::test]
async fn an_upstream_error_frees_the_reservation_and_bills_nothing() {
    let (anthropic, openai, aether) = (
        MockServer::start().await,
        MockServer::start().await,
        MockServer::start().await,
    );
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(529).set_body_raw(r#"{"type":"error"}"#, "application/json"))
        .mount(&anthropic)
        .await;
    mount_balance(&aether).await;
    let app = router(&anthropic, &openai, Some(&aether), managed_context()).await;

    let response = app
        .oneshot(messages_request(rich_body("anthropic/claude-test", false)))
        .await
        .unwrap();

    assert_eq!(response.status().as_u16(), 529);
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(received(&aether, DEDUCT).await.is_empty());
}

#[tokio::test]
async fn a_route_to_another_provider_is_still_translated() {
    let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
    mount_message(&anthropic).await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": OPENAI_MODEL,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "translated" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5 }
        })))
        .mount(&openai)
        .await;
    let app = router(&anthropic, &openai, None, RequestContext::empty()).await;

    let body = serde_json::json!({
        "model": format!("mock/{OPENAI_MODEL}"),
        "max_tokens": 64,
        "messages": [{ "role": "user", "content": "hi" }]
    });
    let (status, _, got) = body_of(app.oneshot(messages_request(body.to_string())).await.unwrap()).await;

    assert_eq!(status, StatusCode::OK);
    let got: serde_json::Value = serde_json::from_slice(&got).unwrap();
    assert_eq!(got["type"], "message");
    assert_eq!(got["content"][0]["text"], "translated");
    assert!(upstream_requests(&anthropic).await.is_empty());
    assert_eq!(received(&openai, "/v1/chat/completions").await.len(), 1);
}

#[tokio::test]
async fn a_body_that_is_not_json_is_refused() {
    let (anthropic, openai) = (MockServer::start().await, MockServer::start().await);
    let app = router(&anthropic, &openai, None, RequestContext::empty()).await;

    let response = app.oneshot(messages_request("not json".to_owned())).await.unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(upstream_requests(&anthropic).await.is_empty());
}
