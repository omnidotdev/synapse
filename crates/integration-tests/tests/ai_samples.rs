//! Opt-in AI training sample capture end to end: only a request made with a
//! whitelisted Omni product's key, carrying a user token that Gatekeeper
//! confirms consented, is kept, on both completion endpoints, streamed or
//! not, translated or passed through to Anthropic unchanged, and the token
//! never reaches the provider

mod harness;

use std::sync::Arc;
use std::time::Duration;

use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use harness::config::ConfigBuilder;
use harness::mock_llm::MockLlm;
use secrecy::SecretString;
use synapse_config::{
    Config, HeaderRuleConfig, LlmProviderConfig, LlmProviderType, ModelCapabilities, ModelConfig, ModelProfileConfig,
};
use synapse_server::Server;
use synapse_server::ai_samples::{MemorySampleStore, SampleStore};
use tokio_util::sync::CancellationToken;
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const CLAIM: &str = "https://manifold.omni.dev/@omni/claims/ai_training";
const ISSUER: &str = "https://identity.omni.dev";
const USER_TOKEN_HEADER: &str = "x-omni-user-token";

/// A mock Gatekeeper: JWKS plus a userinfo answer per token
struct Gatekeeper {
    server: MockServer,
    key: Ed25519KeyPair,
}

impl Gatekeeper {
    async fn start() -> Self {
        let server = MockServer::start().await;
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let jwks = serde_json::json!({ "keys": [{
            "kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "kid": "k1",
            "x": URL_SAFE_NO_PAD.encode(key.public_key().as_ref()),
        }] });
        Mock::given(method("GET"))
            .and(path("/jwks"))
            .respond_with(ResponseTemplate::new(200).set_body_json(jwks))
            .mount(&server)
            .await;
        Self { server, key }
    }

    /// A signed access token for `sub`, claiming `consent`
    fn jwt(&self, sub: &str, consent: bool) -> String {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"EdDSA","typ":"JWT","kid":"k1"}"#);
        let claims = serde_json::json!({ "iss": ISSUER, "sub": sub, "aud": "https://facet.omni.dev", "exp": now + 300, CLAIM: consent });
        let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
        let message = format!("{header}.{payload}");
        let signature = URL_SAFE_NO_PAD.encode(self.key.sign(message.as_bytes()).as_ref());
        format!("{message}.{signature}")
    }

    /// Userinfo answers `claims` for `token`
    async fn userinfo(&self, token: &str, claims: serde_json::Value) {
        Mock::given(method("GET"))
            .and(path("/oauth2/userinfo"))
            .and(header("authorization", format!("Bearer {token}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(claims))
            .mount(&self.server)
            .await;
    }
}

/// A mock synapse-api resolving every key to a key of `app_id` (`None` for
/// a direct customer's key) that brings its own provider keys, so any test
/// model may be served
async fn key_api(app_id: Option<&str>) -> MockServer {
    let api = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/internal/resolve-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "userId": "11111111-1111-4111-8111-111111111111",
            "workspaceId": null,
            "apiKeyId": "22222222-2222-4222-8222-222222222222",
            "mode": "byok",
            "plan": "free",
            "appId": app_id,
            "providerKeys": [
                { "provider": "mock", "decryptedKey": "sk-user-own" },
                { "provider": "anthropic", "decryptedKey": "sk-ant-user-own" }
            ]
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

/// Authenticate the gateway's callers against `api`
fn with_key_api(config: &mut Config, api: &MockServer) {
    config.auth = Some(
        serde_json::from_value(serde_json::json!({
            "enabled": true,
            "api_url": api.uri(),
            "gateway_secret": "gateway-secret"
        }))
        .unwrap(),
    );
}

/// A running gateway writing samples to `store`
struct Gateway {
    base: String,
    client: reqwest::Client,
    shutdown: CancellationToken,
    _key_api: Option<MockServer>,
}

impl Drop for Gateway {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

impl Gateway {
    /// Start a gateway capturing for Facet only; callers authenticate with
    /// a Facet key unless `config` already sets up authentication
    async fn start(mut config: Config, gatekeeper: &Gatekeeper, store: Arc<MemorySampleStore>) -> Self {
        let key_api = if config.auth.is_none() {
            let api = key_api(Some("facet")).await;
            with_key_api(&mut config, &api);
            Some(api)
        } else {
            None
        };
        config.ai_samples = Some(
            serde_json::from_value(serde_json::json!({
                "gatekeeper_url": gatekeeper.server.uri(),
                "issuer": ISSUER,
                "webhook_secret": "whsec_test",
                "app_ids": "facet",
            }))
            .unwrap(),
        );
        let store: Arc<dyn SampleStore> = store;
        let server = Server::with_sample_store(config, store).await.unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = CancellationToken::new();
        let token = shutdown.clone();
        tokio::spawn(async move {
            axum::serve(listener, server.into_router())
                .with_graceful_shutdown(async move { token.cancelled().await })
                .await
                .ok();
        });
        Self {
            base: format!("http://{addr}"),
            client: reqwest::Client::new(),
            shutdown,
            _key_api: key_api,
        }
    }

    async fn post(&self, path: &str, body: &serde_json::Value, user_token: Option<&str>) -> reqwest::Response {
        let mut request = self
            .client
            .post(format!("{}{path}", self.base))
            .bearer_auth("synapse_test_key")
            .json(body);
        if let Some(token) = user_token {
            request = request.header(USER_TOKEN_HEADER, token);
        }
        let response = request.send().await.unwrap();
        assert_eq!(response.status(), 200);
        response
    }
}

fn chat(stream: bool) -> serde_json::Value {
    serde_json::json!({
        "model": "mock-model-1",
        "stream": stream,
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "Describe this" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==" } }
        ] }]
    })
}

fn messages(stream: bool) -> serde_json::Value {
    serde_json::json!({
        "model": "mock-model-1",
        "max_tokens": 64,
        "stream": stream,
        "system": "Be brief",
        "messages": [{ "role": "user", "content": "Hello" }]
    })
}

/// The store's keys once `count` samples landed (capture runs in the
/// background), or whatever it holds after a short wait
async fn settled_keys(store: &MemorySampleStore, count: usize) -> Vec<String> {
    for _ in 0..100 {
        let keys = store.keys();
        if keys.len() >= count {
            return keys;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    store.keys()
}

fn sample(store: &MemorySampleStore, key: &str) -> serde_json::Value {
    serde_json::from_slice(&store.get(key).unwrap()).unwrap()
}

#[tokio::test]
async fn requests_without_consent_store_nothing() {
    let mock = MockLlm::start().await.unwrap();
    let gatekeeper = Gatekeeper::start().await;
    let declined = gatekeeper.jwt("usr_declined", false);
    gatekeeper
        .userinfo(
            "opaque_declined",
            serde_json::json!({ "sub": "usr_opaque", CLAIM: false }),
        )
        .await;
    // The live check says no even though the token still claims consent
    let withdrawn = gatekeeper.jwt("usr_withdrawn", true);
    gatekeeper
        .userinfo(&withdrawn, serde_json::json!({ "sub": "usr_withdrawn", CLAIM: false }))
        .await;

    let store = Arc::new(MemorySampleStore::default());
    let config = ConfigBuilder::new()
        .with_openai_provider("mock", &mock.base_url())
        .build();
    let gateway = Gateway::start(config, &gatekeeper, Arc::clone(&store)).await;

    for token in [
        None,
        Some(declined.as_str()),
        Some("opaque_declined"),
        Some(withdrawn.as_str()),
    ] {
        gateway.post("/v1/chat/completions", &chat(false), token).await;
        gateway.post("/v1/messages", &messages(false), token).await;
        let body = gateway.post("/v1/chat/completions", &chat(true), token).await;
        body.text().await.unwrap();
    }

    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(store.keys().is_empty(), "nothing is stored: {:?}", store.keys());
}

#[tokio::test]
async fn a_consenting_user_is_captured_on_both_endpoints_streamed_or_not() {
    let mock = MockLlm::start().await.unwrap();
    let gatekeeper = Gatekeeper::start().await;
    let token = gatekeeper.jwt("usr_yes", true);
    gatekeeper
        .userinfo(&token, serde_json::json!({ "sub": "usr_yes", CLAIM: true }))
        .await;
    gatekeeper
        .userinfo("opaque_yes", serde_json::json!({ "sub": "usr_opaque", CLAIM: true }))
        .await;

    let store = Arc::new(MemorySampleStore::default());
    let config = ConfigBuilder::new()
        .with_openai_provider("mock", &mock.base_url())
        .build();
    let gateway = Gateway::start(config, &gatekeeper, Arc::clone(&store)).await;

    gateway.post("/v1/chat/completions", &chat(false), Some(&token)).await;
    gateway.post("/v1/messages", &messages(false), Some(&token)).await;
    gateway
        .post("/v1/chat/completions", &chat(true), Some(&token))
        .await
        .text()
        .await
        .unwrap();
    gateway
        .post("/v1/messages", &messages(true), Some(&token))
        .await
        .text()
        .await
        .unwrap();
    gateway.post("/v1/messages", &messages(false), Some("opaque_yes")).await;

    let keys = settled_keys(&store, 5).await;
    assert_eq!(keys.len(), 5, "{keys:?}");
    assert_eq!(keys.iter().filter(|k| k.starts_with("v1/usr_yes/")).count(), 4);
    assert_eq!(keys.iter().filter(|k| k.starts_with("v1/usr_opaque/")).count(), 1);

    let samples: Vec<serde_json::Value> = keys.iter().map(|key| sample(&store, key)).collect();
    for sample in &samples {
        assert_eq!(sample["schema"], "omni-ai-sample/v1");
        assert_eq!(sample["product"], "facet");
        assert!(sample["model"].as_str().is_some_and(|m| !m.is_empty()));
        let text = sample.to_string();
        assert!(!text.contains(&token), "the token is never stored");
        assert!(!text.contains("iVBORw0KGgo"), "inline images are omitted");
    }

    let chat_samples: Vec<_> = samples.iter().filter(|s| s["endpoint"] == "chat.completions").collect();
    assert_eq!(chat_samples.len(), 2);
    for sample in chat_samples {
        assert_eq!(sample["prompt"]["messages"][0]["content"][0]["text"], "Describe this");
        assert_eq!(
            sample["prompt"]["messages"][0]["content"][1],
            serde_json::json!({ "type": "image", "omitted": true })
        );
        assert_eq!(sample["output"]["message"]["role"], "assistant");
        assert!(
            sample["output"]["message"]["content"]
                .as_str()
                .is_some_and(|c| !c.is_empty())
        );
    }

    let message_samples: Vec<_> = samples.iter().filter(|s| s["endpoint"] == "messages").collect();
    assert_eq!(message_samples.len(), 3);
    for sample in message_samples {
        assert_eq!(sample["prompt"]["system"], "Be brief");
        assert_eq!(sample["output"]["content"][0]["type"], "text");
        assert!(sample["output"]["stopReason"].is_string());
    }
}

#[tokio::test]
async fn only_whitelisted_omni_product_keys_are_captured() {
    let mock = MockLlm::start().await.unwrap();
    let gatekeeper = Gatekeeper::start().await;
    let token = gatekeeper.jwt("usr_yes", true);
    gatekeeper
        .userinfo(&token, serde_json::json!({ "sub": "usr_yes", CLAIM: true }))
        .await;

    // A direct customer's key (no product) and a product not whitelisted
    for app_id in [None, Some("third-party")] {
        let api = key_api(app_id).await;
        let mut config = ConfigBuilder::new()
            .with_openai_provider("mock", &mock.base_url())
            .build();
        with_key_api(&mut config, &api);
        let store = Arc::new(MemorySampleStore::default());
        let gateway = Gateway::start(config, &gatekeeper, Arc::clone(&store)).await;

        gateway.post("/v1/chat/completions", &chat(false), Some(&token)).await;
        gateway.post("/v1/messages", &messages(false), Some(&token)).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            store.keys().is_empty(),
            "{app_id:?} is never captured: {:?}",
            store.keys()
        );

        // Gatekeeper is never even asked about the user
        let userinfo_calls = gatekeeper
            .server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .filter(|r| r.url.path() == "/oauth2/userinfo")
            .count();
        assert_eq!(userinfo_calls, 0, "{app_id:?}");
    }
}

#[tokio::test]
async fn an_oversized_prompt_is_never_captured_even_when_chunked() {
    let mock = MockLlm::start().await.unwrap();
    let gatekeeper = Gatekeeper::start().await;
    let token = gatekeeper.jwt("usr_yes", true);
    gatekeeper
        .userinfo(&token, serde_json::json!({ "sub": "usr_yes", CLAIM: true }))
        .await;

    let store = Arc::new(MemorySampleStore::default());
    let config = ConfigBuilder::new()
        .with_openai_provider("mock", &mock.base_url())
        .build();
    let gateway = Gateway::start(config, &gatekeeper, Arc::clone(&store)).await;

    // A text prompt over the 1 MiB sample limit, sent without a
    // Content-Length, on both endpoints
    let long_text = "x".repeat(3 << 19);
    for (path, body) in [
        (
            "/v1/chat/completions",
            serde_json::json!({ "model": "mock-model-1", "messages": [{ "role": "user", "content": long_text }] }),
        ),
        (
            "/v1/messages",
            serde_json::json!({ "model": "mock-model-1", "max_tokens": 64, "messages": [{ "role": "user", "content": long_text }] }),
        ),
    ] {
        let bytes = serde_json::to_vec(&body).unwrap();
        let chunks: Vec<Result<Vec<u8>, std::io::Error>> = bytes.chunks(64 << 10).map(|c| Ok(c.to_vec())).collect();
        let response = gateway
            .client
            .post(format!("{}{path}", gateway.base))
            .bearer_auth("synapse_test_key")
            .header(USER_TOKEN_HEADER, &token)
            .header("content-type", "application/json")
            .body(reqwest::Body::wrap_stream(futures::stream::iter(chunks)))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "{path}");
    }

    // A small prompt from the same user is captured, so the large ones were
    // refused for their size alone
    gateway.post("/v1/chat/completions", &chat(false), Some(&token)).await;
    let keys = settled_keys(&store, 1).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(store.keys().len(), 1, "{keys:?}");
    assert_eq!(
        sample(&store, &store.keys()[0])["prompt"]["messages"][0]["content"][0]["text"],
        "Describe this"
    );
}

#[tokio::test]
async fn the_user_token_never_reaches_the_provider_and_samples_name_the_product() {
    let gatekeeper = Gatekeeper::start().await;
    let token = gatekeeper.jwt("usr_yes", true);
    gatekeeper
        .userinfo(&token, serde_json::json!({ "sub": "usr_yes", CLAIM: true }))
        .await;

    // A Facet product key, bringing its own provider key
    let api = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/internal/resolve-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "userId": "11111111-1111-4111-8111-111111111111",
            "workspaceId": null,
            "apiKeyId": "22222222-2222-4222-8222-222222222222",
            "mode": "byok",
            "plan": "free",
            "appId": "facet",
            "providerKeys": [{ "provider": "mock", "decryptedKey": "sk-user-own" }]
        })))
        .mount(&api)
        .await;
    Mock::given(method("POST"))
        .and(path("/internal/report-usage"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "recorded": 1, "skipped": 0 })))
        .mount(&api)
        .await;

    // The provider forwards headers by rule, including ones naming the token
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "mock-model-1",
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": "Hi" }, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4 }
        })))
        .mount(&upstream)
        .await;

    let mut config = ConfigBuilder::new()
        .with_openai_provider("mock", &format!("{}/v1", upstream.uri()))
        .with_auth(&api.uri())
        .build();
    let rules: Vec<HeaderRuleConfig> = serde_json::from_value(serde_json::json!([
        { "type": "forward", "name": USER_TOKEN_HEADER },
        { "type": "rename_duplicate", "name": USER_TOKEN_HEADER, "rename": "x-leaked" }
    ]))
    .unwrap();
    config.llm.providers.get_mut("mock").unwrap().headers = rules;

    let store = Arc::new(MemorySampleStore::default());
    let gateway = Gateway::start(config, &gatekeeper, Arc::clone(&store)).await;
    let response = gateway
        .client
        .post(format!("{}/v1/chat/completions", gateway.base))
        .bearer_auth("synapse_test_key")
        .header(USER_TOKEN_HEADER, &token)
        .json(&serde_json::json!({ "model": "mock-model-1", "messages": [{ "role": "user", "content": "Hi" }] }))
        .send()
        .await
        .unwrap();
    let status = response.status();
    assert_eq!(status, 200, "{}", response.text().await.unwrap_or_default());

    // Model discovery also calls the provider; every call is checked
    let upstream_requests = upstream.received_requests().await.unwrap();
    assert_eq!(
        upstream_requests
            .iter()
            .filter(|r| r.url.path() == "/v1/chat/completions")
            .count(),
        1
    );
    for request in &upstream_requests {
        assert!(!request.headers.contains_key(USER_TOKEN_HEADER));
        assert!(!request.headers.contains_key("x-leaked"));
        for value in request.headers.values() {
            assert_ne!(value.to_str().unwrap_or_default(), token);
        }
    }

    let keys = settled_keys(&store, 1).await;
    assert_eq!(keys.len(), 1);
    assert_eq!(sample(&store, &keys[0])["product"], "facet");
}

/// An Anthropic answer passed through unchanged, with extended thinking
const PASSTHROUGH_MESSAGE: &str = r#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-test-20261201","content":[{"type":"thinking","thinking":"secret plan","signature":"sig"},{"type":"text","text":"Hi there"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":12,"output_tokens":4}}"#;

/// The same answer streamed
const PASSTHROUGH_STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-test-20261201\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":12,\"output_tokens\":1}}}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"secret plan\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi \"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"there\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":4}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

/// A gateway config over a mock Anthropic upstream serving `claude-test`
fn anthropic_config(upstream: &MockServer) -> Config {
    let mut config = ConfigBuilder::new().build();
    config.llm.providers.insert(
        "anthropic".to_owned(),
        LlmProviderConfig {
            provider_type: LlmProviderType::Anthropic,
            api_key: Some(SecretString::from("provider-key")),
            base_url: Some(format!("{}/v1", upstream.uri()).parse().unwrap()),
            models: ModelConfig {
                include: vec!["^claude-test$".to_owned()],
                ..ModelConfig::default()
            },
            headers: Vec::new(),
            forward_authorization: false,
            rate_limit: None,
        },
    );
    config.llm.routing.models = vec![ModelProfileConfig {
        provider: "anthropic".to_owned(),
        model: "claude-test".to_owned(),
        display_name: None,
        context_window: 200_000,
        input_per_mtok: 1.0,
        output_per_mtok: 2.0,
        quality: 0.9,
        capabilities: ModelCapabilities::default(),
        long_context_pricing: None,
    }];
    config
}

/// A Messages body only the passthrough carries intact: array `system` with
/// `cache_control`, extended thinking replayed by the client, and an image
fn passthrough_body(stream: bool) -> String {
    format!(
        r#"{{"model":"claude-test","max_tokens":256,"stream":{stream},
  "system":[{{"type":"text","text":"Be brief","cache_control":{{"type":"ephemeral"}}}}],
  "thinking":{{"type":"enabled","budget_tokens":1024}},
  "messages":[
    {{"role":"user","content":"Hello"}},
    {{"role":"assistant","content":[{{"type":"thinking","thinking":"earlier plan","signature":"s1"}},{{"type":"text","text":"Hi"}}]}},
    {{"role":"user","content":[{{"type":"text","text":"Describe this"}},{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"iVBORw0KGgoAAAANSUhEUg=="}}}}]}}
  ]}}"#
    )
}

#[tokio::test]
async fn a_consenting_user_is_captured_on_the_anthropic_passthrough_without_changing_it() {
    let gatekeeper = Gatekeeper::start().await;
    let token = gatekeeper.jwt("usr_yes", true);
    gatekeeper
        .userinfo(&token, serde_json::json!({ "sub": "usr_yes", CLAIM: true }))
        .await;

    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_partial_json(serde_json::json!({ "stream": true })))
        .respond_with(ResponseTemplate::new(200).set_body_raw(PASSTHROUGH_STREAM, "text/event-stream"))
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_partial_json(serde_json::json!({ "stream": false })))
        .respond_with(ResponseTemplate::new(200).set_body_raw(PASSTHROUGH_MESSAGE, "application/json"))
        .mount(&upstream)
        .await;

    let store = Arc::new(MemorySampleStore::default());
    let gateway = Gateway::start(anthropic_config(&upstream), &gatekeeper, Arc::clone(&store)).await;

    for (stream, expected) in [(false, PASSTHROUGH_MESSAGE), (true, PASSTHROUGH_STREAM)] {
        let body = passthrough_body(stream);
        let response = gateway
            .client
            .post(format!("{}/v1/messages", gateway.base))
            .bearer_auth("synapse_test_key")
            .header(USER_TOKEN_HEADER, &token)
            .header("content-type", "application/json")
            .body(body.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.text().await.unwrap(), expected, "relayed unchanged");
    }

    // The body reached Anthropic as sent, and the token never did
    let forwarded = upstream.received_requests().await.unwrap();
    let forwarded: Vec<_> = forwarded.iter().filter(|r| r.url.path() == "/v1/messages").collect();
    assert_eq!(forwarded.len(), 2);
    for (request, stream) in forwarded.iter().zip([false, true]) {
        assert_eq!(request.body, passthrough_body(stream).as_bytes());
        assert!(!request.headers.contains_key(USER_TOKEN_HEADER));
        for value in request.headers.values() {
            assert_ne!(value.to_str().unwrap_or_default(), token);
        }
    }

    let keys = settled_keys(&store, 2).await;
    assert_eq!(keys.len(), 2, "{keys:?}");
    for key in &keys {
        let sample = sample(&store, key);
        assert_eq!(sample["endpoint"], "messages");
        assert_eq!(sample["model"], "claude-test-20261201");
        assert_eq!(sample["prompt"]["system"], "Be brief");
        assert_eq!(sample["prompt"]["messages"][0]["content"], "Hello");
        assert_eq!(
            sample["prompt"]["messages"][1]["content"],
            serde_json::json!([{ "type": "text", "text": "Hi" }])
        );
        assert_eq!(
            sample["prompt"]["messages"][2]["content"][1],
            serde_json::json!({ "type": "image", "omitted": true })
        );
        assert_eq!(
            sample["output"],
            serde_json::json!({ "content": [{ "type": "text", "text": "Hi there" }], "stopReason": "end_turn" })
        );
        let text = sample.to_string();
        assert!(!text.contains(&token), "the token is never stored");
        assert!(!text.contains("iVBORw0KGgo"), "inline images are omitted");
        assert!(!text.contains("plan"), "thinking is left out");
    }
}
