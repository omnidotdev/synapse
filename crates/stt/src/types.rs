use serde::{Deserialize, Serialize};

/// Transcription request following `OpenAI` Whisper API format
#[derive(Debug)]
pub struct TranscriptionRequest {
    /// Raw audio data
    pub audio: Vec<u8>,
    /// Original filename
    pub filename: String,
    /// Content type of the audio file
    pub content_type: String,
    /// Model identifier (e.g. "whisper-1" or "nova-2")
    pub model: String,
    /// Optional language hint (ISO 639-1)
    pub language: Option<String>,
    /// Optional prompt to guide transcription
    pub prompt: Option<String>,
    /// Response format (json, text, srt, `verbose_json`, vtt)
    pub response_format: Option<String>,
    /// Sampling temperature (0-1)
    pub temperature: Option<f32>,
}

/// Transcription response following `OpenAI` Whisper API format
#[derive(Debug, Serialize, Deserialize)]
pub struct TranscriptionResponse {
    /// Transcribed text
    pub text: String,
    /// What the provider reported it billed, used to charge the request (never
    /// sent to the client)
    #[serde(skip)]
    pub usage: Option<TranscriptionUsage>,
}

/// Billable usage a provider reports for a transcription
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TranscriptionUsage {
    /// Audio duration in seconds (Whisper `verbose_json` `duration` or
    /// `usage.seconds`, Deepgram `metadata.duration`)
    Seconds(f64),
    /// Token usage (`OpenAI` GPT-4o transcription models)
    Tokens {
        /// Audio input tokens
        audio_input: u64,
        /// Text input tokens (the prompt)
        text_input: u64,
        /// Text output tokens (the transcript)
        output: u64,
    },
}
