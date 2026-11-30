//! Background model list discovery and refresh
//!
//! Periodically fetches available models from each configured provider
//! and updates the shared routing table.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use reqwest::Client;
use secrecy::ExposeSecret;
use synapse_config::{LlmConfig, LlmProviderConfig, LlmProviderType};
use tokio::sync::RwLock;

/// Default refresh interval for model discovery
const DEFAULT_REFRESH_INTERVAL: Duration = Duration::from_secs(300);

/// Start the background model discovery task
///
/// This spawns a tokio task that periodically fetches model lists from
/// each configured provider and updates the shared model map.
#[allow(clippy::implicit_hasher)]
pub fn start_discovery(config: LlmConfig, known_models: Arc<RwLock<HashMap<String, Vec<String>>>>) {
    tokio::spawn(async move {
        let client = Client::new();

        // Do an initial fetch immediately
        refresh_all(&client, &config, &known_models).await;

        // Then refresh periodically
        let mut interval = tokio::time::interval(DEFAULT_REFRESH_INTERVAL);
        loop {
            interval.tick().await;
            refresh_all(&client, &config, &known_models).await;
        }
    });
}

/// Refresh models from all providers
async fn refresh_all(client: &Client, config: &LlmConfig, known_models: &Arc<RwLock<HashMap<String, Vec<String>>>>) {
    for (name, provider_config) in &config.providers {
        match fetch_models(client, name, provider_config).await {
            Ok(models) => {
                tracing::debug!(
                    provider = %name,
                    count = models.len(),
                    "discovered models"
                );
                let mut map = known_models.write().await;
                map.insert(name.clone(), models);
            }
            Err(e) => {
                tracing::warn!(
                    provider = %name,
                    error = %e,
                    "failed to discover models"
                );
            }
        }
    }
}

/// Fetch the model list from a single provider
async fn fetch_models(client: &Client, _name: &str, config: &LlmProviderConfig) -> Result<Vec<String>, String> {
    match &config.provider_type {
        LlmProviderType::Openai => fetch_openai_models(client, config).await,
        LlmProviderType::Anthropic => Ok(static_anthropic_models()),
        LlmProviderType::Google => fetch_google_models(client, config).await,
        LlmProviderType::Bedrock(bedrock_config) => fetch_bedrock_models(bedrock_config).await,
    }
}

/// Fetch models from an OpenAI-compatible endpoint
async fn fetch_openai_models(client: &Client, config: &LlmProviderConfig) -> Result<Vec<String>, String> {
    let base_url = config.base_url.as_ref().map_or_else(
        || "https://api.openai.com/v1".to_owned(),
        |u| u.as_str().trim_end_matches('/').to_owned(),
    );

    let url = format!("{base_url}/models");

    let mut builder = client.get(&url);
    if let Some(api_key) = &config.api_key {
        builder = builder.bearer_auth(api_key.expose_secret());
    }

    let response = builder.send().await.map_err(|e| format!("request failed: {e}"))?;

    if !response.status().is_success() {
        return Err(format!("status {}", response.status()));
    }

    let body: crate::protocol::openai::OpenAiModelList =
        response.json().await.map_err(|e| format!("parse error: {e}"))?;

    Ok(body.data.into_iter().map(|m| m.id).collect())
}

/// Static list of known Anthropic models
///
/// Anthropic provides a models list endpoint, but it requires auth
/// and may not return all available models, so we maintain a static
/// fallback list of commonly available models
fn static_anthropic_models() -> Vec<String> {
    // First-party models Anthropic serves as of 2026-11-14 (retired ids such as
    // claude-sonnet-4-20250514 and the claude-3 family 404 upstream and are
    // left out). Bare `claude-*` ids also resolve by vendor prefix, so this
    // list never has to be complete
    [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

/// Fetch models from the Google Generative Language API
async fn fetch_google_models(client: &Client, config: &LlmProviderConfig) -> Result<Vec<String>, String> {
    let base_url = config.base_url.as_ref().map_or_else(
        || "https://generativelanguage.googleapis.com/v1beta".to_owned(),
        |u| u.as_str().trim_end_matches('/').to_owned(),
    );

    let mut url = format!("{base_url}/models");
    if let Some(api_key) = &config.api_key {
        use std::fmt::Write;
        let _ = write!(url, "?key={}", api_key.expose_secret());
    }

    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|_| "request failed: could not reach Google models endpoint".to_owned())?;

    if !response.status().is_success() {
        return Err(format!("status {}", response.status()));
    }

    let body: crate::protocol::google::GoogleModelList =
        response.json().await.map_err(|e| format!("parse error: {e}"))?;

    Ok(body
        .models
        .into_iter()
        .filter(|m| {
            m.supported_generation_methods
                .iter()
                .any(|method| method == "generateContent")
        })
        .map(|m| {
            // Strip "models/" prefix
            m.name.strip_prefix("models/").unwrap_or(&m.name).to_owned()
        })
        .collect())
}

/// Fetch models from AWS Bedrock
async fn fetch_bedrock_models(bedrock_config: &synapse_config::BedrockConfig) -> Result<Vec<String>, String> {
    let mut aws_config_builder = aws_config::defaults(aws_config::BehaviorVersion::latest())
        .region(aws_config::Region::new(bedrock_config.region.clone()));

    if let (Some(access_key), Some(secret_key)) = (&bedrock_config.access_key_id, &bedrock_config.secret_access_key) {
        let credentials = aws_credential_types::Credentials::new(
            access_key.expose_secret(),
            secret_key.expose_secret(),
            None,
            None,
            "synapse-discovery",
        );
        aws_config_builder = aws_config_builder.credentials_provider(credentials);
    }

    let aws_config = aws_config_builder.load().await;
    let bedrock_client = aws_sdk_bedrock::Client::new(&aws_config);

    let output = bedrock_client
        .list_foundation_models()
        .send()
        .await
        .map_err(|e| format!("bedrock list models failed: {e}"))?;

    let models = output
        .model_summaries()
        .iter()
        .map(|m| m.model_id().to_owned())
        .collect();

    Ok(models)
}

#[cfg(test)]
mod retired_model_tests {
    use synapse_core::lifecycle::shut_down_before_today;

    #[test]
    fn the_static_anthropic_catalog_lists_no_retired_model() {
        for model in super::static_anthropic_models() {
            let past = shut_down_before_today(&model);
            assert!(
                past.is_none(),
                "{model} was retired on {:?}; remove it from the catalog",
                past.map(|s| s.date)
            );
        }
    }
}
