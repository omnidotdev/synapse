use async_trait::async_trait;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};

use crate::{
    error::SttError,
    http_client::http_client,
    request::RequestContext,
    types::{TranscriptionRequest, TranscriptionResponse, TranscriptionUsage},
};

use super::SttProvider;

const DEFAULT_OPENAI_API_URL: &str = "https://api.openai.com/v1";

/// `OpenAI` Whisper STT provider
pub struct WhisperProvider {
    client: Client,
    base_url: String,
    api_key: SecretString,
    name: String,
}

impl WhisperProvider {
    pub fn new(name: String, api_key: SecretString, base_url: Option<String>) -> Self {
        let client = http_client();
        let base_url = base_url.unwrap_or_else(|| DEFAULT_OPENAI_API_URL.to_string());

        Self {
            client,
            base_url,
            api_key,
            name,
        }
    }
}

#[derive(serde::Deserialize)]
struct WhisperResponse {
    text: String,
    /// Audio duration in seconds (`verbose_json`)
    #[serde(default)]
    duration: Option<f64>,
    /// Billed usage (`json` and `verbose_json`): `{"type": "duration",
    /// "seconds"}` for `whisper-1`, `{"type": "tokens", ...}` for the GPT-4o
    /// transcription models
    #[serde(default)]
    usage: Option<WhisperUsage>,
}

#[derive(serde::Deserialize)]
struct WhisperUsage {
    #[serde(default)]
    seconds: Option<f64>,
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    input_token_details: Option<WhisperInputTokenDetails>,
    #[serde(default)]
    output_tokens: Option<u64>,
}

#[derive(serde::Deserialize)]
struct WhisperInputTokenDetails {
    #[serde(default)]
    audio_tokens: u64,
    #[serde(default)]
    text_tokens: u64,
}

impl WhisperResponse {
    /// Billable usage the provider reported, preferring token usage, then the
    /// billed seconds, then the audio duration
    fn billed_usage(&self) -> Option<TranscriptionUsage> {
        let usage = self.usage.as_ref();
        if let Some(input_tokens) = usage.and_then(|u| u.input_tokens) {
            let output = usage.and_then(|u| u.output_tokens).unwrap_or(0);
            // Without a breakdown every input token is billed as (dearer) audio
            let (audio_input, text_input) = usage
                .and_then(|u| u.input_token_details.as_ref())
                .map_or((input_tokens, 0), |details| (details.audio_tokens, details.text_tokens));
            return Some(TranscriptionUsage::Tokens {
                audio_input,
                text_input,
                output,
            });
        }
        usage
            .and_then(|u| u.seconds)
            .or(self.duration)
            .map(TranscriptionUsage::Seconds)
    }
}

/// Response format to request upstream
///
/// The gateway always answers `{ "text" }` JSON, so a JSON format is always
/// requested: `verbose_json` for `whisper-1`, which then reports the audio
/// duration it bills, and `json` for other models (the GPT-4o transcription
/// models do not accept `verbose_json`, and report token usage in `json`)
fn upstream_response_format(model: &str) -> &'static str {
    let bare = model.split_once('/').map_or(model, |(_, name)| name);
    if bare == "whisper-1" { "verbose_json" } else { "json" }
}

#[async_trait]
impl SttProvider for WhisperProvider {
    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        _context: &RequestContext,
        api_key: Option<&SecretString>,
    ) -> crate::error::Result<TranscriptionResponse> {
        let api_key = api_key.unwrap_or(&self.api_key);
        let url = format!("{}/audio/transcriptions", self.base_url);

        tracing::debug!(
            "Whisper transcription request: {} bytes, model={}",
            request.audio.len(),
            request.model,
        );

        let response_format = upstream_response_format(&request.model);
        let mut form = reqwest::multipart::Form::new()
            .part(
                "file",
                reqwest::multipart::Part::bytes(request.audio)
                    .file_name(request.filename)
                    .mime_str(&request.content_type)
                    .map_err(|e| SttError::InvalidRequest(format!("Invalid content type: {e}")))?,
            )
            .text("model", request.model);

        if let Some(language) = request.language {
            form = form.text("language", language);
        }

        if let Some(prompt) = request.prompt {
            form = form.text("prompt", prompt);
        }

        form = form.text("response_format", response_format);

        if let Some(temperature) = request.temperature {
            form = form.text("temperature", temperature.to_string());
        }

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", api_key.expose_secret()))
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                tracing::error!("Whisper request failed: {e}");
                SttError::ConnectionError(format!("Failed to send request to Whisper: {e}"))
            })?;

        let status = response.status();

        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());

            tracing::error!("Whisper API error ({status}): {error_text}");

            return Err(match status.as_u16() {
                401 => SttError::AuthenticationFailed(error_text),
                400 => SttError::InvalidRequest(error_text),
                _ => SttError::ProviderApiError {
                    status: status.as_u16(),
                    message: error_text,
                },
            });
        }

        let result: WhisperResponse = response.json().await.map_err(|e| {
            tracing::error!("Failed to parse Whisper response: {e}");
            SttError::InternalError(None)
        })?;

        tracing::debug!("Whisper transcription complete");

        let usage = result.billed_usage();
        if usage.is_none() {
            tracing::warn!("Whisper response reported no duration or usage, billing the upload size estimate");
        }

        Ok(TranscriptionResponse {
            text: result.text,
            usage,
        })
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn key_provider(&self) -> &'static str {
        "openai"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: serde_json::Value) -> Option<TranscriptionUsage> {
        serde_json::from_value::<WhisperResponse>(body).unwrap().billed_usage()
    }

    #[test]
    fn whisper_1_is_asked_for_verbose_json_and_other_models_for_json() {
        assert_eq!(upstream_response_format("whisper-1"), "verbose_json");
        assert_eq!(upstream_response_format("whisper/whisper-1"), "verbose_json");
        assert_eq!(upstream_response_format("gpt-4o-transcribe"), "json");
        assert_eq!(upstream_response_format("openai/gpt-4o-mini-transcribe"), "json");
    }

    #[test]
    fn verbose_json_duration_is_read() {
        let usage = parse(serde_json::json!({ "text": "hi", "language": "english", "duration": 8.47 }));
        assert_eq!(usage, Some(TranscriptionUsage::Seconds(8.47)));
    }

    #[test]
    fn billed_seconds_are_preferred_over_the_duration() {
        let usage = parse(serde_json::json!({
            "text": "hi", "duration": 8.47, "usage": { "type": "duration", "seconds": 9 }
        }));
        assert_eq!(usage, Some(TranscriptionUsage::Seconds(9.0)));
    }

    #[test]
    fn token_usage_is_read_with_its_breakdown() {
        let usage = parse(serde_json::json!({
            "text": "hi",
            "usage": {
                "type": "tokens",
                "input_tokens": 14,
                "input_token_details": { "text_tokens": 4, "audio_tokens": 10 },
                "output_tokens": 101,
                "total_tokens": 115
            }
        }));
        assert_eq!(
            usage,
            Some(TranscriptionUsage::Tokens {
                audio_input: 10,
                text_input: 4,
                output: 101
            })
        );
    }

    #[test]
    fn token_usage_without_a_breakdown_counts_all_input_as_audio() {
        let usage = parse(serde_json::json!({
            "text": "hi", "usage": { "type": "tokens", "input_tokens": 14, "output_tokens": 3 }
        }));
        assert_eq!(
            usage,
            Some(TranscriptionUsage::Tokens {
                audio_input: 14,
                text_input: 0,
                output: 3
            })
        );
    }

    #[test]
    fn a_response_without_usage_reports_none() {
        assert_eq!(parse(serde_json::json!({ "text": "hi" })), None);
    }
}
