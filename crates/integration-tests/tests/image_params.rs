//! An image generation is sent upstream with exactly the parameters its
//! model accepts: the mock provider refuses any other with a 400, like
//! `OpenAI`, so a parameter the gateway forwarded wrongly fails the request

mod harness;

use harness::config::ConfigBuilder;
use harness::mock_llm::{MOCK_IMAGE_B64, MockLlm};
use harness::server::TestServer;

async fn server(mock: &MockLlm) -> TestServer {
    let config = ConfigBuilder::new()
        .with_openai_provider("mock", &mock.base_url())
        .with_imagegen_provider("mock", &mock.base_url())
        .build();
    TestServer::start(config).await.unwrap()
}

async fn generate(server: &TestServer, body: serde_json::Value) -> (u16, serde_json::Value) {
    let response = server
        .client()
        .post(server.url("/v1/images/generations"))
        .json(&body)
        .send()
        .await
        .unwrap();
    (response.status().as_u16(), response.json().await.unwrap())
}

/// The one generation body the provider received
fn upstream(mock: &MockLlm) -> serde_json::Value {
    let bodies = mock.image_generations();
    assert_eq!(bodies.len(), 1, "one upstream call");
    bodies[0].clone()
}

#[tokio::test]
async fn gpt_image_1_mini_is_sent_no_response_format_and_returns_base64() {
    let mock = MockLlm::start().await.unwrap();
    let server = server(&mock).await;

    let (status, body) = generate(
        &server,
        serde_json::json!({ "model": "mock/gpt-image-1-mini", "prompt": "a fox", "quality": "low", "size": "1024x1024" }),
    )
    .await;

    assert_eq!(status, 200, "{body}");
    assert_eq!(
        upstream(&mock),
        serde_json::json!({ "model": "gpt-image-1-mini", "prompt": "a fox", "n": 1, "quality": "low", "size": "1024x1024" })
    );
    assert_eq!(body["data"][0]["b64_json"], MOCK_IMAGE_B64);
}

#[tokio::test]
async fn gpt_image_maps_dall_e_values_and_returns_a_requested_url_as_a_data_url() {
    let mock = MockLlm::start().await.unwrap();
    let server = server(&mock).await;

    let (status, body) = generate(
        &server,
        serde_json::json!({
            "model": "mock/gpt-image-1", "prompt": "a fox", "quality": "hd", "size": "1024x1792",
            "response_format": "url"
        }),
    )
    .await;

    assert_eq!(status, 200, "{body}");
    assert_eq!(
        upstream(&mock),
        serde_json::json!({ "model": "gpt-image-1", "prompt": "a fox", "n": 1, "quality": "high", "size": "1024x1536" })
    );
    assert_eq!(
        body["data"][0]["url"],
        format!("data:image/png;base64,{MOCK_IMAGE_B64}")
    );
    assert!(body["data"][0].get("b64_json").is_none());
}

#[tokio::test]
async fn dall_e_3_keeps_its_own_parameters() {
    let mock = MockLlm::start().await.unwrap();
    let server = server(&mock).await;

    let (status, body) = generate(
        &server,
        serde_json::json!({
            "model": "mock/dall-e-3", "prompt": "a fox", "quality": "hd", "size": "1792x1024",
            "style": "natural", "response_format": "url"
        }),
    )
    .await;

    assert_eq!(status, 200, "{body}");
    assert_eq!(
        upstream(&mock),
        serde_json::json!({
            "model": "dall-e-3", "prompt": "a fox", "n": 1, "quality": "hd", "size": "1792x1024",
            "style": "natural", "response_format": "url"
        })
    );
    assert!(body["data"][0]["url"].is_string());
}

#[tokio::test]
async fn dall_e_2_is_sent_no_quality() {
    let mock = MockLlm::start().await.unwrap();
    let server = server(&mock).await;

    let (status, _) = generate(
        &server,
        serde_json::json!({ "model": "mock/dall-e-2", "prompt": "a fox", "size": "256x256", "quality": "standard" }),
    )
    .await;

    assert_eq!(status, 200);
    assert_eq!(
        upstream(&mock),
        serde_json::json!({ "model": "dall-e-2", "prompt": "a fox", "n": 1, "size": "256x256" })
    );
}

#[tokio::test]
async fn an_unsupported_value_is_a_clear_400_before_the_provider_is_called() {
    let mock = MockLlm::start().await.unwrap();
    let server = server(&mock).await;

    for body in [
        serde_json::json!({ "model": "mock/gpt-image-1-mini", "prompt": "a fox", "size": "256x256" }),
        serde_json::json!({ "model": "mock/gpt-image-1-mini", "prompt": "a fox", "style": "vivid" }),
        serde_json::json!({ "model": "mock/dall-e-3", "prompt": "a fox", "n": 2 }),
    ] {
        let (status, error) = generate(&server, body.clone()).await;
        assert_eq!(status, 400, "{body}");
        assert_eq!(error["error"]["type"], "invalid_request_error", "{error}");
    }
    assert!(mock.image_generations().is_empty(), "never sent upstream");
}

#[tokio::test]
async fn gpt_image_generation_forwards_its_own_optional_parameters() {
    let mock = MockLlm::start().await.unwrap();
    let server = server(&mock).await;

    let (status, body) = generate(
        &server,
        serde_json::json!({
            "model": "mock/gpt-image-1-mini", "prompt": "a fox", "n": 2, "user": "u1",
            "background": "transparent", "moderation": "low", "output_format": "webp",
            "output_compression": 70, "partial_images": 2, "stream": false
        }),
    )
    .await;

    assert_eq!(status, 200, "{body}");
    // `partial_images` and `stream` shape a streamed response, never served
    assert_eq!(
        upstream(&mock),
        serde_json::json!({
            "model": "gpt-image-1-mini", "prompt": "a fox", "n": 2, "user": "u1",
            "background": "transparent", "moderation": "low", "output_format": "webp",
            "output_compression": 70
        })
    );
}
