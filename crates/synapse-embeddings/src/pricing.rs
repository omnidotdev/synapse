//! Upstream prices for embedding models, used to bill managed requests
//!
//! Source: the `OpenAI` API pricing page (Embeddings), read 2026-11-28:
//! <https://developers.openai.com/api/docs/pricing>
//!
//! Only models listed here are billable on Omni's key; a managed request for
//! any other model is refused before the provider is called

/// Tokens in one million
const PER_MTOK: f64 = 1_000_000.0;

/// Upstream price per million input tokens for a bare model id (no
/// `provider/` prefix) served by `vendor`, if it is billable
pub fn embedding_price_per_mtok(vendor: &str, model: &str) -> Option<f64> {
    if vendor != "openai" {
        return None;
    }
    match model {
        "text-embedding-3-small" => Some(0.02),
        "text-embedding-3-large" => Some(0.13),
        "text-embedding-ada-002" => Some(0.10),
        _ => None,
    }
}

/// Upstream cost of embedding `tokens` input tokens at `per_mtok`
#[allow(clippy::cast_precision_loss)]
pub fn embedding_usd(per_mtok: f64, tokens: u64) -> f64 {
    tokens as f64 * per_mtok / PER_MTOK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn each_openai_embedding_model_has_its_published_price() {
        assert!(embedding_price_per_mtok("openai", "text-embedding-3-small").is_some_and(|p| close(p, 0.02)));
        assert!(embedding_price_per_mtok("openai", "text-embedding-3-large").is_some_and(|p| close(p, 0.13)));
        assert!(embedding_price_per_mtok("openai", "text-embedding-ada-002").is_some_and(|p| close(p, 0.10)));
    }

    #[test]
    fn unpublished_models_and_other_vendors_are_unpriced() {
        assert!(embedding_price_per_mtok("openai", "text-embedding-4").is_none());
        assert!(embedding_price_per_mtok("openai", "openai/text-embedding-3-small").is_none());
        assert!(embedding_price_per_mtok("ollama", "text-embedding-3-small").is_none());
    }

    #[test]
    fn cost_scales_with_tokens() {
        assert!(close(embedding_usd(0.13, 1_000_000), 0.13));
        assert!(close(embedding_usd(0.02, 500), 0.000_01));
    }
}
