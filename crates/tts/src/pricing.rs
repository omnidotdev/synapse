//! Upstream prices for speech models, used to bill managed TTS requests
//!
//! Source: the `OpenAI` API pricing page (Audio and TTS models), read
//! 2026-11-28: <https://developers.openai.com/api/docs/pricing>
//!
//! Only models listed here are billable on Omni's key; a managed synthesis for
//! any other model (including every `ElevenLabs` model, whose price depends on
//! the account's plan) is refused before the provider is called

/// Characters in one million
const PER_MCHAR: f64 = 1_000_000.0;

/// `gpt-4o-mini-tts` text input, per million tokens
const GPT_4O_MINI_TTS_TEXT_PER_MTOK: f64 = 0.60;

/// `gpt-4o-mini-tts` audio output, per million tokens
const GPT_4O_MINI_TTS_AUDIO_PER_MTOK: f64 = 12.00;

/// Audio output tokens per minute of speech, from `OpenAI`'s published
/// estimate of about $0.015 per minute at $12/M audio tokens
const AUDIO_TOKENS_PER_MINUTE: f64 = 1250.0;

/// Characters spoken per minute, assumed at a slow 150 words of 5 characters
/// so the per-character price does not under-charge unhurried speech
const CHARS_PER_MINUTE: f64 = 750.0;

/// Rough text tokenization (about 4 characters per token)
const CHARS_PER_TOKEN: f64 = 4.0;

/// `gpt-4o-mini-tts` per million input characters
///
/// The model bills text tokens in and audio tokens out, but the gateway sees
/// only the input text, so the audio is approximated from the text length:
/// `CHARS_PER_MINUTE` characters make a minute of speech, which is
/// `AUDIO_TOKENS_PER_MINUTE` audio tokens (about $20.15 per million
/// characters in all)
const GPT_4O_MINI_TTS_PER_MCHAR: f64 = GPT_4O_MINI_TTS_TEXT_PER_MTOK / CHARS_PER_TOKEN
    + AUDIO_TOKENS_PER_MINUTE / CHARS_PER_MINUTE * GPT_4O_MINI_TTS_AUDIO_PER_MTOK;

/// Every billable `OpenAI` model here, for checks against provider shutdowns
#[cfg(test)]
pub const PRICED_MODELS: &[&str] = &["tts-1", "tts-1-hd", "gpt-4o-mini-tts"];

/// Upstream price per million input characters for a bare model id (no
/// `provider/` prefix) served by `vendor`, if it is billable
pub fn speech_price_per_mchar(vendor: &str, model: &str) -> Option<f64> {
    if vendor != "openai" {
        return None;
    }
    match model {
        "tts-1" => Some(15.00),
        "tts-1-hd" => Some(30.00),
        "gpt-4o-mini-tts" => Some(GPT_4O_MINI_TTS_PER_MCHAR),
        _ => None,
    }
}

/// Upstream cost of synthesizing `chars` characters at `per_mchar`
#[allow(clippy::cast_precision_loss)]
pub fn speech_usd(per_mchar: f64, chars: usize) -> f64 {
    chars as f64 * per_mchar / PER_MCHAR
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn openai_speech_models_have_their_published_per_character_price() {
        assert!(speech_price_per_mchar("openai", "tts-1").is_some_and(|p| close(p, 15.0)));
        assert!(speech_price_per_mchar("openai", "tts-1-hd").is_some_and(|p| close(p, 30.0)));
    }

    // 750 characters are a minute of speech: 1,250 audio tokens at $12/M
    // ($0.015) plus 187.5 text tokens at $0.60/M
    #[test]
    fn gpt_4o_mini_tts_is_approximated_from_its_token_prices() {
        let price = speech_price_per_mchar("openai", "gpt-4o-mini-tts").unwrap();
        let minute = speech_usd(price, 750);

        assert!(close(minute, 0.015 + 187.5 * 0.60 / 1_000_000.0), "{minute}");
        assert!(close(price, 20.15), "{price}");
    }

    #[test]
    fn unpublished_models_and_other_vendors_are_unpriced() {
        assert!(speech_price_per_mchar("openai", "gpt-4o-tts").is_none());
        assert!(speech_price_per_mchar("openai", "openai/tts-1").is_none());
        assert!(speech_price_per_mchar("elevenlabs", "eleven_multilingual_v2").is_none());
        assert!(speech_price_per_mchar("elevenlabs", "tts-1").is_none());
    }

    #[test]
    fn cost_scales_with_characters() {
        assert!(close(speech_usd(15.0, 1_000_000), 15.0));
        assert!(close(speech_usd(30.0, 1000), 0.03));
    }

    #[test]
    fn no_priced_model_is_retired() {
        for model in PRICED_MODELS {
            assert!(
                speech_price_per_mchar("openai", model).is_some(),
                "{model} is listed but unpriced"
            );
            let past = synapse_core::lifecycle::shut_down_before_today(model);
            assert!(
                past.is_none(),
                "{model} was retired on {:?}; remove its price",
                past.map(|s| s.date)
            );
        }
    }
}
