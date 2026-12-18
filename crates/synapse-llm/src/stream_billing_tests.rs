//! A streamed managed completion is charged exactly once whenever it ends
//! (its normal end, a client disconnect, or a provider that never reports
//! usage), and parallel managed requests from one entity are capped and
//! checked against their combined in-flight spend

use std::collections::HashMap;
use std::time::Duration;

use futures_util::StreamExt;
use secrecy::SecretString;
use synapse_billing::{AetherClient, MeterKeys, SpendPolicy, UsageRecorder};
use synapse_config::{LlmConfig, LlmProviderConfig, LlmProviderType, ModelConfig, ModelProfileConfig};
use synapse_core::MarginPolicy;
use url::Url;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

use crate::spend_tests::{BodyApprox, MODEL, context, mount_usage_meters, request};
use crate::state::LlmState;
use crate::types::{CompletionRequest, StreamEvent};

/// Managed state over one mock provider of `provider_type`, pricing `MODEL`
/// at $1000/Mtok in and $2000/Mtok out with a 2.0 product margin
async fn state(provider_type: LlmProviderType, provider: &MockServer, aether: &MockServer) -> LlmState {
    state_at(provider_type, &provider.uri(), aether).await
}

/// [`state`] over a provider at `provider_uri`
async fn state_at(provider_type: LlmProviderType, provider_uri: &str, aether: &MockServer) -> LlmState {
    let mut config = LlmConfig::default();
    config.providers.insert(
        "mock".to_owned(),
        LlmProviderConfig {
            provider_type,
            api_key: Some(SecretString::from("provider-key")),
            base_url: Some(format!("{provider_uri}/v1").parse().unwrap()),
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
    state
}

pub async fn mount_balance(aether: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 100.0 })),
        )
        .mount(aether)
        .await;
}

/// Expect exactly one wallet debit of `amount_usd`
pub async fn expect_one_debit(aether: &MockServer, amount_usd: f64) {
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds/settle"))
        .and(BodyApprox("amount", amount_usd))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "success": true, "balance": 90.0
        })))
        .expect(1)
        .named("exactly one debit for the stream")
        .mount(aether)
        .await;
}

fn sse(events: &[serde_json::Value]) -> String {
    events.iter().fold(String::new(), |mut body, e| {
        use std::fmt::Write;
        let _ = write!(body, "data: {e}\n\n");
        body
    })
}

fn openai_chunk(content: &str) -> serde_json::Value {
    serde_json::json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [{ "index": 0, "delta": { "content": content }, "finish_reason": null }]
    })
}

async fn mount_openai_stream(provider: &MockServer, body: String) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(provider)
        .await;
}

/// Requests Aether received on `url_path`
pub async fn received(aether: &MockServer, url_path: &str) -> Vec<Request> {
    aether
        .received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|r| r.url.path() == url_path)
        .collect()
}

/// Wait until Aether has received `count` requests on `url_path`
pub async fn wait_for(aether: &MockServer, url_path: &str, count: usize) {
    for _ in 0..100 {
        if received(aether, url_path).await.len() >= count {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("expected {count} requests to {url_path}");
}

const DEDUCT: &str = "/credits/facet/user/usr_1/holds/settle";
const REQUESTS_METER: &str = "/usage/facet/user/usr_1/requests/record";

#[tokio::test]
async fn a_complete_stream_is_charged_and_metered_once() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    let usage = serde_json::json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": MODEL, "choices": [],
        "usage": { "prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500 }
    });
    mount_openai_stream(&provider, sse(&[openai_chunk("groceries"), usage]) + "data: [DONE]\n\n").await;
    mount_balance(&aether).await;
    mount_usage_meters(&aether).await;
    // 1000 in + 500 out: $2 upstream, $4 retail
    expect_one_debit(&aether, 4.0).await;

    let state = state(LlmProviderType::Openai, &provider, &aether).await;
    let (_, mut stream) = state
        .complete_stream(request(true), context("facet", "user", "usr_1"))
        .await
        .unwrap();
    while stream.next().await.is_some() {}
    drop(stream);

    wait_for(&aether, DEDUCT, 1).await;
    wait_for(&aether, REQUESTS_METER, 1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(received(&aether, REQUESTS_METER).await.len(), 1);
}

#[tokio::test]
async fn a_client_disconnect_mid_stream_is_charged_for_what_was_streamed() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    mount_openai_stream(
        &provider,
        sse(&[
            openai_chunk("12345678"),
            openai_chunk("abcdefgh"),
            openai_chunk("never read"),
        ]),
    )
    .await;
    mount_balance(&aether).await;
    mount_usage_meters(&aether).await;
    // The estimated 1000-token prompt plus the 8 chars read (2 tokens):
    // $1.004 upstream, $2.008 retail
    expect_one_debit(&aether, 2.008).await;

    let state = state(LlmProviderType::Openai, &provider, &aether).await;
    let (_, mut stream) = state
        .complete_stream(request(true), context("facet", "user", "usr_1"))
        .await
        .unwrap();
    stream.next().await;
    drop(stream);

    wait_for(&aether, DEDUCT, 1).await;
    wait_for(&aether, REQUESTS_METER, 1).await;
}

#[tokio::test]
async fn a_stream_whose_provider_never_reports_usage_is_still_charged() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    // A compatible provider is not sent stream_options, so it reports no usage
    mount_openai_stream(&provider, sse(&[openai_chunk("abcdefgh")]) + "data: [DONE]\n\n").await;
    mount_balance(&aether).await;
    mount_usage_meters(&aether).await;
    // 1000 estimated prompt tokens plus 2 streamed: $2.008 retail
    expect_one_debit(&aether, 2.008).await;

    let state = state(LlmProviderType::Openai, &provider, &aether).await;
    let (_, mut stream) = state
        .complete_stream(request(true), context("facet", "user", "usr_1"))
        .await
        .unwrap();
    while stream.next().await.is_some() {}
    drop(stream);

    wait_for(&aether, DEDUCT, 1).await;
}

#[tokio::test]
async fn an_anthropic_stream_cut_off_is_charged_its_reported_prompt() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    let body = sse(&[
        serde_json::json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant",
            "model": MODEL, "usage": {"input_tokens": 200, "output_tokens": 1}}}),
        serde_json::json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        serde_json::json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "12345678"}}),
    ]);
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&provider)
        .await;
    mount_balance(&aether).await;
    mount_usage_meters(&aether).await;
    // The 200 prompt tokens Anthropic reported (not the 1000 estimate) plus
    // the 2 output tokens streamed: $0.204 upstream, $0.408 retail
    expect_one_debit(&aether, 0.408).await;

    let state = state(LlmProviderType::Anthropic, &provider, &aether).await;
    let (_, mut stream) = state
        .complete_stream(request(true), context("facet", "user", "usr_1"))
        .await
        .unwrap();
    let first = stream.next().await;
    assert!(
        matches!(first, Some(Ok(StreamEvent::Delta(_)))),
        "the prompt count is never forwarded"
    );
    drop(stream);

    wait_for(&aether, DEDUCT, 1).await;
}

#[tokio::test]
async fn a_managed_request_without_an_output_limit_is_bounded() {
    let (provider, aether) = (MockServer::start().await, MockServer::start().await);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(serde_json::json!({ "max_tokens": 4096 })))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(sse(&[openai_chunk("hi")]) + "data: [DONE]\n\n", "text/event-stream"),
        )
        .expect(1)
        .named("the provider is sent the default output limit")
        .mount(&provider)
        .await;
    mount_usage_meters(&aether).await;
    Mock::given(method("POST"))
        .and(path(DEDUCT))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "success": true, "balance": 90.0
        })))
        .mount(&aether)
        .await;
    // 1000 in + 4096 out: $9.192 upstream, $18.384 retail
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/usr_1/holds"))
        .and(BodyApprox("amount", 18.384))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 100.0 })),
        )
        .expect(1)
        .named("the spend check is estimated on the default output limit")
        .mount(&aether)
        .await;

    let state = state(LlmProviderType::Openai, &provider, &aether).await;
    let mut unbounded: CompletionRequest = request(true);
    unbounded.params.max_tokens = None;

    let (_, stream) = state
        .complete_stream(unbounded, context("facet", "user", "usr_1"))
        .await
        .unwrap();
    let _: Vec<_> = stream.collect().await;
}

/// A provider that starts a stream, sends `body`, then drops the connection
/// mid-response, which the gateway sees as an upstream error mid-stream
async fn provider_failing_mid_stream(body: String) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let body = body.clone();
            tokio::spawn(async move {
                // Read the whole request (headers, then its content length)
                let mut request = Vec::new();
                let mut buf = vec![0_u8; 16 * 1024];
                loop {
                    let Ok(n) = socket.read(&mut buf).await else { return };
                    if n == 0 {
                        return;
                    }
                    request.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&request);
                    if let Some(end) = text.find("\r\n\r\n") {
                        let length = text[..end]
                            .lines()
                            .find_map(|l| {
                                let (name, value) = l.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        if request.len() >= end + 4 + length {
                            break;
                        }
                    }
                }
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
                let chunk = format!("{:x}\r\n{body}\r\n", body.len());
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(chunk.as_bytes()).await;
                let _ = socket.flush().await;
                tokio::time::sleep(Duration::from_millis(50)).await;
                // Dropped without the final chunk: the response is cut off
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn a_provider_error_mid_stream_is_charged_only_the_output_delivered() {
    let aether = MockServer::start().await;
    let provider = provider_failing_mid_stream(sse(&[openai_chunk("12345678")])).await;
    mount_balance(&aether).await;
    mount_usage_meters(&aether).await;
    // Only the 8 chars streamed (2 tokens): $0.004 upstream, $0.008 retail,
    // never the 1000-token prompt estimate ($2.008 before)
    expect_one_debit(&aether, 0.008).await;

    let state = state_at(LlmProviderType::Openai, &provider, &aether).await;
    let (_, mut stream) = state
        .complete_stream(request(true), context("facet", "user", "usr_1"))
        .await
        .unwrap();
    let mut errors = 0;
    while let Some(item) = stream.next().await {
        errors += usize::from(item.is_err());
    }
    drop(stream);

    assert_eq!(errors, 1, "the upstream error reached the client");
    wait_for(&aether, DEDUCT, 1).await;
}
