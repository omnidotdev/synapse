pub mod elevenlabs;
pub mod openai_tts;

/// Model id without its `provider/` prefix, as the upstream API expects it
///
/// Requests name a model as `openai/tts-1` to route it; the provider itself
/// knows the model only as `tts-1`
pub fn bare_model(model: &str) -> &str {
    model.split_once('/').map_or(model, |(_, name)| name)
}

use async_trait::async_trait;
use secrecy::SecretString;

use crate::{
    request::RequestContext,
    types::{SpeechRequest, SpeechResponse},
};

/// Trait for TTS provider implementations
#[async_trait]
pub trait TtsProvider: Send + Sync {
    /// Synthesize text to speech
    ///
    /// `api_key` overrides the provider's configured key (the caller's own
    /// key on a BYOK request); `None` uses the configured key
    async fn synthesize(
        &self,
        request: SpeechRequest,
        context: &RequestContext,
        api_key: Option<&SecretString>,
    ) -> crate::error::Result<SpeechResponse>;

    /// Get the provider name
    fn name(&self) -> &str;

    /// The upstream vendor whose API this provider calls (e.g. `openai` for
    /// Whisper), which is the name a caller's BYOK key is registered under
    fn key_provider(&self) -> &'static str;
}
