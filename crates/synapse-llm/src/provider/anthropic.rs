//! Anthropic Messages API provider implementation

use std::pin::Pin;

use async_trait::async_trait;
use eventsource_stream::Eventsource;
use futures_util::{Stream, StreamExt};
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use synapse_config::LlmProviderConfig;
use synapse_core::{HeaderRule, RequestContext, apply_header_rules};
use url::Url;

use super::{Provider, ProviderCapabilities};
use crate::convert::anthropic::AnthropicStreamState;
use crate::error::LlmError;
use crate::protocol::anthropic::{AnthropicRequest, AnthropicResponse};
use crate::types::{CompletionRequest, CompletionResponse, StreamEvent};

/// Default Anthropic API base URL
const DEFAULT_BASE_URL: &str = "https://api.anthropic.com/v1";

/// Anthropic API version header value
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Request headers a passthrough forwards from the caller to Anthropic
///
/// Nothing else the caller sends reaches the upstream: its own auth, cookies,
/// and gateway headers stay behind
pub const PASSTHROUGH_REQUEST_HEADERS: [&str; 2] = ["anthropic-version", "anthropic-beta"];

/// Beta flags that change the price of a request or enable a feature the
/// gateway does not bill (the long context premium, fast mode, files,
/// code execution, MCP, skills). A managed request carrying one is refused;
/// a BYOK request forwards any flag
const UNBILLABLE_BETA_PREFIXES: [&str; 6] = [
    "context-1m",
    "files-api",
    "code-execution",
    "mcp-client",
    "fast-mode",
    "skills",
];

/// The first beta flag the caller sent that a managed key cannot be billed for
pub fn unbillable_beta(headers: &http::HeaderMap) -> Option<String> {
    flags(headers)
        .into_iter()
        .find(|flag| UNBILLABLE_BETA_PREFIXES.iter().any(|prefix| flag.starts_with(prefix)))
        .map(str::to_owned)
}

/// Every flag in the caller's `anthropic-beta` headers
fn flags(headers: &http::HeaderMap) -> Vec<&str> {
    headers
        .get_all("anthropic-beta")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|flag| !flag.is_empty())
        .collect()
}

/// The `anthropic-beta` flags to send: the caller's, joined (a managed
/// request carrying an unbillable one was refused before this)
fn beta_flags(headers: &http::HeaderMap) -> Option<String> {
    let flags = flags(headers);
    (!flags.is_empty()).then(|| flags.join(","))
}

/// Anthropic Messages API provider
pub struct AnthropicProvider {
    name: String,
    client: Client,
    base_url: Url,
    api_key: Option<SecretString>,
    header_rules: Vec<HeaderRule>,
}

impl AnthropicProvider {
    /// Create from provider configuration
    ///
    /// # Errors
    ///
    /// Returns `LlmError::Internal` if the base URL is invalid.
    ///
    /// # Panics
    ///
    /// Panics if the hardcoded default base URL is invalid (should never happen).
    pub fn new(name: String, config: &LlmProviderConfig) -> Result<Self, LlmError> {
        let base_url = config
            .base_url
            .clone()
            .unwrap_or_else(|| Url::parse(DEFAULT_BASE_URL).expect("valid default URL"));

        let header_rules = super::parse_header_rules(&config.headers);

        Ok(Self {
            name,
            client: Client::new(),
            base_url,
            api_key: config.api_key.clone(),
            header_rules,
        })
    }

    /// The key to send upstream
    ///
    /// The key the gateway resolved for this request (the caller's BYOK key
    /// or the managed key) always wins; the configured key applies only when
    /// none was resolved (no billing identity, or no managed key for this
    /// provider)
    fn resolve_api_key(&self, context: &RequestContext) -> Option<String> {
        context
            .api_key
            .as_ref()
            .or(self.api_key.as_ref())
            .map(|k| k.expose_secret().to_owned())
    }

    /// Forward a raw Anthropic Messages request body to the upstream, unchanged
    ///
    /// Sends `body` as-is with the whitelisted caller headers
    /// ([`PASSTHROUGH_REQUEST_HEADERS`], the API version defaulting to the
    /// gateway's), the provider's configured header rules, and the key the
    /// gateway resolved for the request. Answers the upstream response of any
    /// status, so the caller decides what to do with it
    ///
    /// # Errors
    ///
    /// Returns `LlmError::Upstream` when the upstream cannot be reached
    pub async fn forward_messages(
        &self,
        body: bytes::Bytes,
        context: &RequestContext,
    ) -> Result<reqwest::Response, LlmError> {
        let caller_headers = context.headers();
        let extra_headers = apply_header_rules(caller_headers, &self.header_rules);

        let mut builder = self
            .client
            .post(self.messages_url())
            .header("content-type", "application/json")
            .header(
                "anthropic-version",
                caller_headers
                    .get("anthropic-version")
                    .cloned()
                    .unwrap_or_else(|| http::HeaderValue::from_static(ANTHROPIC_VERSION)),
            );
        if let Some(flags) = beta_flags(caller_headers) {
            builder = builder.header("anthropic-beta", flags);
        }
        builder = builder.headers(extra_headers).body(body);

        if let Some(key) = self.resolve_api_key(context) {
            builder = builder.header("x-api-key", key);
        }

        builder.send().await.map_err(|e| {
            tracing::error!(provider = %self.name, error = %e, "upstream passthrough request failed");
            LlmError::Upstream("upstream request failed".to_owned())
        })
    }

    /// Build the messages endpoint URL
    fn messages_url(&self) -> String {
        let base = self.base_url.as_str().trim_end_matches('/');
        format!("{base}/messages")
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn as_anthropic(&self) -> Option<&AnthropicProvider> {
        Some(self)
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_calling: true,
        }
    }

    async fn complete(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
    ) -> Result<CompletionResponse, LlmError> {
        let wire_request: AnthropicRequest = request.into();

        let api_key = self.resolve_api_key(context);
        let extra_headers = apply_header_rules(context.headers(), &self.header_rules);

        let mut builder = self
            .client
            .post(self.messages_url())
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&wire_request)
            .headers(extra_headers);

        if let Some(key) = &api_key {
            builder = builder.header("x-api-key", key);
        }

        let response = builder.send().await.map_err(|e| {
            tracing::error!(provider = %self.name, error = %e, "upstream request failed");
            LlmError::Upstream(e.to_string())
        })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                provider = %self.name,
                status = %status,
                "upstream returned error"
            );

            if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                return Err(LlmError::RateLimited { retry_after: 0 });
            }

            if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
                return Err(LlmError::Unauthorized);
            }

            return Err(LlmError::Upstream(format!("provider returned {status}: {body}")));
        }

        let wire_response: AnthropicResponse = response
            .json()
            .await
            .map_err(|e| LlmError::Upstream(format!("failed to parse response: {e}")))?;

        Ok(wire_response.into())
    }

    async fn complete_stream(
        &self,
        request: &CompletionRequest,
        context: &RequestContext,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>, LlmError> {
        let mut wire_request: AnthropicRequest = request.into();
        wire_request.stream = Some(true);

        let api_key = self.resolve_api_key(context);
        let extra_headers = apply_header_rules(context.headers(), &self.header_rules);

        let mut builder = self
            .client
            .post(self.messages_url())
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&wire_request)
            .headers(extra_headers);

        if let Some(key) = &api_key {
            builder = builder.header("x-api-key", key);
        }

        let response = builder.send().await.map_err(|e| {
            tracing::error!(provider = %self.name, error = %e, "upstream stream request failed");
            LlmError::Upstream(e.to_string())
        })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                provider = %self.name,
                status = %status,
                "upstream returned error"
            );

            if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                return Err(LlmError::RateLimited { retry_after: 0 });
            }

            if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
                return Err(LlmError::Unauthorized);
            }

            return Err(LlmError::Upstream(format!("provider returned {status}: {body}")));
        }

        let event_stream = response.bytes_stream().eventsource();
        let mut state = AnthropicStreamState::new();

        // A single SSE event can convert to several internal events (the final
        // `message_delta` carries both the stop reason and the billed usage),
        // so every converted event is forwarded
        let mapped = event_stream.flat_map(move |result| {
            let events: Vec<Result<StreamEvent, LlmError>> = match result {
                Ok(event) => state.convert_sse_data(&event.data).into_iter().map(Ok).collect(),
                Err(e) => vec![Err(LlmError::Streaming(e.to_string()))],
            };
            futures_util::stream::iter(events)
        });

        Ok(Box::pin(mapped))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(values: &[&str]) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        for value in values {
            headers.append("anthropic-beta", http::HeaderValue::from_str(value).unwrap());
        }
        headers
    }

    #[test]
    fn every_beta_flag_is_forwarded() {
        let headers = headers(&[
            "prompt-caching-2024-07-31, context-1m-2025-08-07",
            "files-api-2025-04-14",
        ]);
        assert_eq!(
            beta_flags(&headers).as_deref(),
            Some("prompt-caching-2024-07-31,context-1m-2025-08-07,files-api-2025-04-14")
        );
    }

    #[test]
    fn betas_that_change_the_price_are_unbillable() {
        for flag in [
            "context-1m-2025-08-07",
            "files-api-2025-04-14",
            "code-execution-2025-05-22",
            "mcp-client-2025-04-04",
            "fast-mode-2026-02-01",
            "skills-2025-10-02",
        ] {
            let headers = headers(&["prompt-caching-2024-07-31", flag]);
            assert_eq!(unbillable_beta(&headers).as_deref(), Some(flag));
        }
        let fine = headers(&[
            "context-management-2025-06-27, structured-outputs-2025-11-13",
            "advanced-tool-use-2025-11-20,computer-use-2025-01-24,output-128k-2025-02-19",
            "web-fetch-2025-09-10,interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14",
        ]);
        assert_eq!(unbillable_beta(&fine), None);
    }
}
