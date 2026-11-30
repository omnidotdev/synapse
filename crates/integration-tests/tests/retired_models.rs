//! A request for a model its provider has retired is refused with a 400
//! naming the replacement, before any provider call, instead of failing
//! upstream

mod harness;

use harness::config::ConfigBuilder;
use harness::mock_llm::MockLlm;
use harness::server::TestServer;

#[tokio::test]
async fn a_retired_chat_model_is_a_400_naming_its_replacement() {
    let mock = MockLlm::start().await.unwrap();
    let config = ConfigBuilder::new()
        .with_openai_provider("mock", &mock.base_url())
        .build();
    let server = TestServer::start(config).await.unwrap();

    for (route, model, replacement) in [
        ("/v1/chat/completions", "mock/o3-mini", "gpt-5.6-sol"),
        ("/v1/chat/completions", "o3-mini", "gpt-5.6-sol"),
        (
            "/v1/messages",
            "anthropic/claude-sonnet-4-5-20250929",
            "claude-sonnet-5-5",
        ),
        ("/v1/messages", "claude-3-5-haiku-20241022", "claude-haiku-4-5-20251001"),
    ] {
        let response = server
            .client()
            .post(server.url(route))
            .json(&serde_json::json!({
                "model": model,
                "max_tokens": 16,
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(response.status(), 400, "{route} {model}");
        let body: serde_json::Value = response.json().await.unwrap();
        let message = body["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains(replacement), "{route} {model}: {body}");
        assert!(message.contains("retired"), "{route} {model}: {body}");
    }
    assert_eq!(mock.completion_count(), 0, "never sent upstream");
}

#[tokio::test]
async fn a_current_model_is_served() {
    let mock = MockLlm::start().await.unwrap();
    let config = ConfigBuilder::new()
        .with_openai_provider("mock", &mock.base_url())
        .build();
    let server = TestServer::start(config).await.unwrap();

    let response = server
        .client()
        .post(server.url("/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "mock/gpt-5.6-terra",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), 200);
    assert_eq!(mock.completion_count(), 1);
}
