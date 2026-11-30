//! Every response to a request holding a wallet reservation names its
//! charge, the idempotency key of the debit Aether settles it under, so a
//! product can reverse the charge of a call it could not use: streamed chat
//! in its headers and at its end, non-streamed chat and images in the header
//! and a `charge_ids` field, and speech in the header

mod harness;

use futures::StreamExt;
use harness::config::ConfigBuilder;
use harness::mock_llm::{MOCK_AUDIO, MockLlm};
use harness::server::TestServer;
use synapse_config::{ModelCapabilities, ModelProfileConfig};
use wiremock::matchers::{method, path, path_regex};
use wiremock::{Mock, MockServer, ResponseTemplate};

const API_KEY: &str = "synapse_test_key";
const CHARGE_ID_HEADER: &str = "x-synapse-charge-id";

/// A Facet product key, as synapse-api resolves it
async fn mock_api() -> MockServer {
    let api = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/internal/resolve-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "userId": "11111111-1111-4111-8111-111111111111",
            "workspaceId": null,
            "apiKeyId": "22222222-2222-4222-8222-222222222222",
            "mode": "managed",
            "plan": "free",
            "appId": "facet",
            "billingEntity": { "entityType": "user", "entityId": "u1" },
            "providerKeys": []
        })))
        .mount(&api)
        .await;
    Mock::given(method("POST"))
        .and(path("/internal/report-usage"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "recorded": 1, "skipped": 0 })))
        .mount(&api)
        .await;
    api
}

/// Aether with a funded wallet for a paying customer
async fn mock_aether() -> MockServer {
    let aether = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path_regex(r"^/credits/.+/funding$"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "billingAccountId": "ba_1", "paidCreditsUsd": 10.0, "isPayingCustomer": true
        })))
        .mount(&aether)
        .await;
    Mock::given(method("GET"))
        .and(path_regex(r"^/entitlements/.+/check$"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "hasEntitlement": true })))
        .mount(&aether)
        .await;
    Mock::given(method("GET"))
        .and(path_regex(r"^/entitlements/[^/]+/[^/]+/[^/]+$"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "entitlements": [] })))
        .mount(&aether)
        .await;
    Mock::given(method("GET"))
        .and(path_regex(r"^/usage/.+/check$"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "allowed": true })))
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path_regex(r"^/usage/.+/record$"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "eventId": "e" })))
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/u1/holds"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({ "status": "held", "balance": 10.0 })),
        )
        .mount(&aether)
        .await;
    Mock::given(method("POST"))
        .and(path("/credits/facet/user/u1/holds/settle"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "success": true })))
        .mount(&aether)
        .await;
    aether
}

async fn server(mock: &MockLlm, api: &MockServer, aether: &MockServer) -> TestServer {
    let mut config = ConfigBuilder::new()
        .with_openai_provider("mock", &mock.base_url())
        .with_imagegen_provider("mock", &mock.base_url())
        .with_tts_provider("mock", &mock.base_url())
        .with_auth(&api.uri())
        .with_billing(&aether.uri())
        .build();
    config.llm.routing.models = vec![ModelProfileConfig {
        provider: "mock".to_owned(),
        model: "gpt-test".to_owned(),
        display_name: None,
        context_window: 128_000,
        input_per_mtok: 30.0,
        output_per_mtok: 60.0,
        quality: 0.9,
        capabilities: ModelCapabilities::default(),
        long_context_pricing: None,
    }];
    TestServer::start(config).await.unwrap()
}

/// Hold keys (each a request's charge id) Aether was sent on `suffix`
async fn hold_keys(aether: &MockServer, suffix: &str) -> Vec<String> {
    aether
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .filter(|r| r.url.path().ends_with(suffix))
        .filter_map(|r| serde_json::from_slice::<serde_json::Value>(&r.body).ok())
        .filter_map(|body| body["holdKey"].as_str().map(str::to_owned))
        .collect()
}

/// The one settled debit's key, which every charge id must equal
async fn settled_key(aether: &MockServer) -> String {
    let settled = hold_keys(aether, "/holds/settle").await;
    assert_eq!(settled.len(), 1, "one settlement debit");
    settled[0].clone()
}

fn charge_header(response: &reqwest::Response) -> Option<String> {
    response
        .headers()
        .get(CHARGE_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
}

fn chat(stream: bool) -> serde_json::Value {
    serde_json::json!({
        "model": "mock/gpt-test",
        "messages": [{ "role": "user", "content": "hi" }],
        "max_tokens": 16,
        "stream": stream,
    })
}

async fn post(server: &TestServer, route: &str, body: &serde_json::Value) -> reqwest::Response {
    let response = server
        .client()
        .post(server.url(route))
        .bearer_auth(API_KEY)
        .json(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200, "{route}");
    response
}

#[tokio::test]
async fn a_streamed_chat_names_its_charge_in_its_headers_and_at_its_end() {
    let mock = MockLlm::start().await.unwrap();
    let (api, aether) = (mock_api().await, mock_aether().await);
    let server = server(&mock, &api, &aether).await;

    let response = post(&server, "/v1/chat/completions", &chat(true)).await;
    let header = charge_header(&response).expect("a charge id header on the stream");
    let body = response.text().await.unwrap();

    // Settled under the key the header named, before the stream ended
    assert_eq!(settled_key(&aether).await, header);
    let marker = format!(": {CHARGE_ID_HEADER}: {header}");
    let marker_at = body.find(&marker).expect("a charge comment at the end of the stream");
    assert!(marker_at < body.find("data: [DONE]").unwrap(), "{body}");
}

#[tokio::test]
async fn an_anthropic_stream_names_its_charge_in_its_headers_and_a_named_event() {
    let mock = MockLlm::start().await.unwrap();
    let (api, aether) = (mock_api().await, mock_aether().await);
    let server = server(&mock, &api, &aether).await;

    let response = post(&server, "/v1/messages", &chat(true)).await;
    let header = charge_header(&response).expect("a charge id header on the stream");
    let body = response.text().await.unwrap();

    assert_eq!(settled_key(&aether).await, header);
    let event = body
        .split("\n\n")
        .find(|event| event.starts_with("event: synapse_charge"))
        .expect("a synapse_charge event");
    let data: serde_json::Value =
        serde_json::from_str(event.lines().find_map(|l| l.strip_prefix("data: ")).unwrap()).unwrap();
    assert_eq!(data["charge_ids"], serde_json::json!([header]));
}

#[tokio::test]
async fn a_non_streamed_chat_names_its_charge_in_the_header_and_body() {
    let mock = MockLlm::start().await.unwrap();
    let (api, aether) = (mock_api().await, mock_aether().await);
    let server = server(&mock, &api, &aether).await;

    let response = post(&server, "/v1/chat/completions", &chat(false)).await;
    let header = charge_header(&response).expect("a charge id header");
    let body: serde_json::Value = response.json().await.unwrap();

    assert_eq!(settled_key(&aether).await, header);
    assert_eq!(body["charge_ids"], serde_json::json!([header]));
}

#[tokio::test]
async fn an_image_generation_names_its_charge_in_the_header_and_body() {
    let mock = MockLlm::start().await.unwrap();
    let (api, aether) = (mock_api().await, mock_aether().await);
    let server = server(&mock, &api, &aether).await;

    let response = post(
        &server,
        "/v1/images/generations",
        &serde_json::json!({ "model": "mock/gpt-image-1.5", "prompt": "a fox", "n": 1, "size": "1024x1024" }),
    )
    .await;
    let header = charge_header(&response).expect("a charge id header");
    let body: serde_json::Value = response.json().await.unwrap();

    assert_eq!(settled_key(&aether).await, header);
    assert_eq!(body["charge_ids"], serde_json::json!([header]));
}

#[tokio::test]
async fn a_speech_synthesis_names_its_charge_in_the_header() {
    let mock = MockLlm::start().await.unwrap();
    let (api, aether) = (mock_api().await, mock_aether().await);
    let server = server(&mock, &api, &aether).await;

    let response = post(
        &server,
        "/v1/audio/speech",
        &serde_json::json!({ "model": "mock/tts-1", "input": "hello there", "voice": "alloy" }),
    )
    .await;
    let header = charge_header(&response).expect("a charge id header");
    let audio = response.bytes().await.unwrap();

    assert_eq!(settled_key(&aether).await, header);
    assert_eq!(audio.as_ref(), MOCK_AUDIO);
}

#[tokio::test]
async fn the_client_reads_every_charge_id() {
    let mock = MockLlm::start().await.unwrap();
    let (api, aether) = (mock_api().await, mock_aether().await);
    let server = server(&mock, &api, &aether).await;
    let client = synapse_client::SynapseClient::new(&server.url("/"))
        .unwrap()
        .with_api_key(API_KEY.to_owned());
    let request = synapse_client::ChatRequest {
        model: "mock/gpt-test".to_owned(),
        messages: vec![synapse_client::Message::user("hi")],
        stream: false,
        temperature: None,
        top_p: None,
        max_tokens: Some(16),
        stop: None,
        tools: None,
        tool_choice: None,
    };

    let response = client.chat_completion(&request).await.unwrap();
    assert_eq!(response.charge_ids.len(), 1);

    let stream = client.chat_completion_stream_with_charges(&request).await.unwrap();
    assert_eq!(stream.charge_ids.len(), 1);
    let events: Vec<_> = stream.events.collect().await;
    assert!(
        events.iter().all(Result::is_ok),
        "the charge comment is skipped: {events:?}"
    );

    let speech = client
        .synthesize_with_charges(&synapse_client::SpeechRequest {
            model: "mock/tts-1".to_owned(),
            input: "hello".to_owned(),
            voice: "alloy".to_owned(),
            response_format: None,
            speed: None,
        })
        .await
        .unwrap();
    assert_eq!(speech.charge_ids.len(), 1);
    assert_eq!(speech.audio.as_ref(), MOCK_AUDIO);

    // Every id the client read is a settled debit's key
    let settled = hold_keys(&aether, "/holds/settle").await;
    for id in response
        .charge_ids
        .iter()
        .chain(&stream.charge_ids)
        .chain(&speech.charge_ids)
    {
        assert!(settled.contains(id), "{id} in {settled:?}");
    }
}
