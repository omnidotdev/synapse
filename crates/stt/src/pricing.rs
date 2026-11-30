//! Upstream prices for transcription models, used to bill managed requests
//!
//! Source: the `OpenAI` API pricing page (Transcription and speech
//! generation, Audio tokens), read 2026-11-28:
//! <https://developers.openai.com/api/docs/pricing>
//!
//! Only models listed here are billable on Omni's key; a managed
//! transcription for any other model (including every Deepgram model, whose
//! price depends on the account's plan) is refused before the provider is
//! called

use crate::types::TranscriptionUsage;

/// Tokens in one million
const PER_MTOK: f64 = 1_000_000.0;

/// Bytes per second of audio assumed before the provider reports a duration:
/// 16 kHz 16-bit mono PCM, or 128 kbit/s compressed audio. Used for the
/// pre-request estimate only
const ESTIMATED_BYTES_PER_SECOND: f64 = 16_000.0;

/// Token prices in USD per million tokens
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_field_names)]
pub struct TokenRates {
    /// Audio input
    pub audio_input_per_mtok: f64,
    /// Text input (the prompt)
    pub text_input_per_mtok: f64,
    /// Text output (the transcript)
    pub output_per_mtok: f64,
}

/// Price of one transcription model in USD
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SttPrice {
    /// Per minute of audio (`OpenAI`'s published or estimated rate)
    pub per_minute: f64,
    /// Token prices, for a model that reports token usage
    pub tokens: Option<TokenRates>,
}

const WHISPER_1: SttPrice = SttPrice {
    per_minute: 0.006,
    tokens: None,
};

const GPT_4O_TRANSCRIBE: SttPrice = SttPrice {
    per_minute: 0.006,
    tokens: Some(TokenRates {
        audio_input_per_mtok: 6.00,
        text_input_per_mtok: 2.50,
        output_per_mtok: 10.00,
    }),
};

const GPT_4O_MINI_TRANSCRIBE: SttPrice = SttPrice {
    per_minute: 0.003,
    tokens: Some(TokenRates {
        audio_input_per_mtok: 3.00,
        text_input_per_mtok: 1.25,
        output_per_mtok: 5.00,
    }),
};

/// Every billable `OpenAI` model here, for checks against provider shutdowns
#[cfg(test)]
pub const PRICED_MODELS: &[&str] = &["whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"];

/// Price of a bare model id (no `provider/` prefix) served by `vendor`, if it
/// is billable
pub fn stt_price(vendor: &str, model: &str) -> Option<&'static SttPrice> {
    if vendor != "openai" {
        return None;
    }
    match model {
        "whisper-1" => Some(&WHISPER_1),
        "gpt-4o-transcribe" => Some(&GPT_4O_TRANSCRIBE),
        "gpt-4o-mini-transcribe" => Some(&GPT_4O_MINI_TRANSCRIBE),
        _ => None,
    }
}

impl SttPrice {
    /// Upstream cost of `seconds` of audio at the per-minute rate
    fn duration_usd(&self, seconds: f64) -> f64 {
        seconds.max(0.0) * self.per_minute / 60.0
    }

    /// Upstream cost estimate for an upload of `audio_bytes`, before the
    /// provider reports its duration
    #[allow(clippy::cast_precision_loss)]
    pub fn estimate_usd(&self, audio_bytes: usize) -> f64 {
        self.duration_usd(audio_bytes as f64 / ESTIMATED_BYTES_PER_SECOND)
    }

    /// Upstream cost of a served transcription from the usage the provider
    /// reports, or `None` when it reported nothing this model is priced by
    ///
    /// A reported duration is rounded up to the whole second
    #[allow(clippy::cast_precision_loss)]
    pub fn usage_usd(&self, usage: &TranscriptionUsage) -> Option<f64> {
        match *usage {
            TranscriptionUsage::Seconds(seconds) => Some(self.duration_usd(seconds.ceil())),
            TranscriptionUsage::Tokens {
                audio_input,
                text_input,
                output,
            } => self.tokens.map(|rates| {
                (audio_input as f64).mul_add(
                    rates.audio_input_per_mtok,
                    (text_input as f64).mul_add(rates.text_input_per_mtok, output as f64 * rates.output_per_mtok),
                ) / PER_MTOK
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn openai_transcription_models_are_priced_and_others_are_not() {
        assert!(stt_price("openai", "whisper-1").is_some());
        assert!(stt_price("openai", "gpt-4o-transcribe").is_some());
        assert!(stt_price("openai", "gpt-4o-mini-transcribe").is_some());
        assert!(stt_price("openai", "openai/whisper-1").is_none());
        assert!(stt_price("openai", "whisper-large-v3").is_none());
        assert!(stt_price("deepgram", "nova-2").is_none());
    }

    #[test]
    fn a_reported_duration_is_billed_per_minute_rounded_up_to_the_second() {
        let whisper = stt_price("openai", "whisper-1").unwrap();
        assert!(
            whisper
                .usage_usd(&TranscriptionUsage::Seconds(60.0))
                .is_some_and(|usd| close(usd, 0.006))
        );
        assert!(
            whisper
                .usage_usd(&TranscriptionUsage::Seconds(9.2))
                .is_some_and(|usd| close(usd, 0.001))
        );

        let mini = stt_price("openai", "gpt-4o-mini-transcribe").unwrap();
        assert!(
            mini.usage_usd(&TranscriptionUsage::Seconds(120.0))
                .is_some_and(|usd| close(usd, 0.006))
        );
    }

    // 10,000 audio tokens at $6/M, 20 prompt tokens at $2.50/M, 500 output
    // tokens at $10/M
    #[test]
    fn reported_tokens_are_billed_at_the_models_token_rates() {
        let price = stt_price("openai", "gpt-4o-transcribe").unwrap();
        let usage = TranscriptionUsage::Tokens {
            audio_input: 10_000,
            text_input: 20,
            output: 500,
        };
        let expected = 500.0f64.mul_add(10.0, 10_000.0f64.mul_add(6.0, 20.0 * 2.5)) / 1_000_000.0;
        assert!(price.usage_usd(&usage).is_some_and(|usd| close(usd, expected)));

        let whisper = stt_price("openai", "whisper-1").unwrap();
        assert!(
            whisper.usage_usd(&usage).is_none(),
            "whisper-1 is billed by duration only"
        );
    }

    // 160,000 bytes are taken as 10 seconds before the provider answers
    #[test]
    fn the_estimate_assumes_16_kilobytes_per_second() {
        let whisper = stt_price("openai", "whisper-1").unwrap();
        assert!(close(whisper.estimate_usd(160_000), 0.001));
    }

    #[test]
    fn no_priced_model_is_retired() {
        for model in PRICED_MODELS {
            assert!(stt_price("openai", model).is_some(), "{model} is listed but unpriced");
            let past = synapse_core::lifecycle::shut_down_before_today(model);
            assert!(
                past.is_none(),
                "{model} was retired on {:?}; remove its price",
                past.map(|s| s.date)
            );
        }
    }
}
