//! Model registry with cost, quality, and capability profiles
//!
//! Config-driven profiles analogous to `LLMRouter`'s `llm_data` JSON
//! but sourced from TOML configuration.

use synapse_config::{LongContextPricing, ModelProfileConfig};

use crate::analysis::RequiredCapabilities;

/// Cache write price as a multiple of the input price (5 minute cache)
pub const CACHE_WRITE_RATIO: f64 = 1.25;

/// One hour cache write price as a multiple of the input price
pub const CACHE_WRITE_1H_RATIO: f64 = 2.0;

/// Cache read price as a multiple of the input price
pub const CACHE_READ_RATIO: f64 = 0.1;

/// Runtime model profile with observed metrics
#[derive(Debug, Clone)]
pub struct ModelProfile {
    /// Provider name
    pub provider: String,
    /// Model identifier
    pub model: String,
    /// Human-readable name for model pickers, when configured
    pub display_name: Option<String>,
    /// Context window in tokens
    pub context_window: u32,
    /// Cost per million input tokens (USD)
    pub input_per_mtok: f64,
    /// Cost per million output tokens (USD)
    pub output_per_mtok: f64,
    /// Quality score (0.0 to 1.0)
    pub quality: f64,
    /// Whether the model supports tool calling
    pub tool_calling: bool,
    /// Whether the model supports vision
    pub vision: bool,
    /// Whether the model handles long contexts well
    pub long_context: bool,
    /// Observed p50 latency in milliseconds (updated at runtime)
    pub observed_latency_p50_ms: Option<f64>,
    /// Higher rate applied to the whole request once the prompt is long
    pub long_context_pricing: Option<LongContextPricing>,
}

impl ModelProfile {
    /// Canonical identifier in "provider/model" format
    pub fn id(&self) -> String {
        format!("{}/{}", self.provider, self.model)
    }

    /// Estimate the cost of a request with the given token counts
    ///
    /// A prompt above the long-context threshold prices every token of the
    /// request at the long-context rate, as the provider bills it
    pub fn estimate_cost(&self, input_tokens: usize, output_tokens: usize) -> f64 {
        self.estimate_cost_with_cache(input_tokens, output_tokens, CacheTokens::default())
    }

    /// Estimate the cost of a request that also wrote and read the provider's
    /// prompt cache
    ///
    /// `input_tokens` are the uncached input tokens. Cache writes are billed
    /// at [`CACHE_WRITE_RATIO`] (or [`CACHE_WRITE_1H_RATIO`] for the one hour
    /// cache) and cache reads at [`CACHE_READ_RATIO`] of the input rate
    /// (Anthropic's standard prompt caching ratios). The long-context
    /// threshold applies to the whole prompt, cached tokens included
    pub fn estimate_cost_with_cache(&self, input_tokens: usize, output_tokens: usize, cache: CacheTokens) -> f64 {
        let prompt_tokens = input_tokens.saturating_add(cache.write).saturating_add(cache.read);
        let (input_rate, output_rate) = match &self.long_context_pricing {
            Some(tier) if prompt_tokens > tier.above_input_tokens as usize => {
                (tier.input_per_mtok, tier.output_per_mtok)
            }
            _ => (self.input_per_mtok, self.output_per_mtok),
        };
        let write_1h = cache.write_1h.min(cache.write);
        let short_lived = cache.write - write_1h;
        let per_mtok = |tokens: usize, rate: f64| (tokens as f64 / 1_000_000.0) * rate;
        per_mtok(input_tokens, input_rate)
            + per_mtok(short_lived, input_rate * CACHE_WRITE_RATIO)
            + per_mtok(write_1h, input_rate * CACHE_WRITE_1H_RATIO)
            + per_mtok(cache.read, input_rate * CACHE_READ_RATIO)
            + per_mtok(output_tokens, output_rate)
    }
}

/// Prompt cache tokens of a request
#[derive(Debug, Clone, Copy, Default)]
pub struct CacheTokens {
    /// Tokens written to the cache, of either lifetime
    pub write: usize,
    /// The part of `write` written to the one hour cache
    pub write_1h: usize,
    /// Tokens read from the cache
    pub read: usize,
}

/// Registry of all available model profiles
#[derive(Debug)]
pub struct ModelRegistry {
    profiles: Vec<ModelProfile>,
}

impl ModelRegistry {
    /// Build a registry from configuration
    pub fn from_config(configs: &[ModelProfileConfig]) -> Self {
        let profiles = configs
            .iter()
            .map(|c| ModelProfile {
                provider: c.provider.clone(),
                model: c.model.clone(),
                display_name: c.display_name.clone(),
                context_window: c.context_window,
                input_per_mtok: c.input_per_mtok,
                output_per_mtok: c.output_per_mtok,
                quality: c.quality,
                tool_calling: c.capabilities.tool_calling,
                vision: c.capabilities.vision,
                long_context: c.capabilities.long_context,
                observed_latency_p50_ms: None,
                long_context_pricing: c.long_context_pricing.clone(),
            })
            .collect();

        Self { profiles }
    }

    /// Get all profiles
    pub fn profiles(&self) -> &[ModelProfile] {
        &self.profiles
    }

    /// Find a profile by provider/model pair
    pub fn find(&self, provider: &str, model: &str) -> Option<&ModelProfile> {
        self.profiles
            .iter()
            .find(|p| p.provider == provider && p.model == model)
    }

    /// Get profiles sorted by quality (highest first)
    pub fn by_quality(&self) -> Vec<&ModelProfile> {
        let mut sorted: Vec<&ModelProfile> = self.profiles.iter().collect();
        sorted.sort_by(|a, b| b.quality.partial_cmp(&a.quality).unwrap_or(std::cmp::Ordering::Equal));
        sorted
    }

    /// Get profiles sorted by cost (cheapest first, by input cost)
    pub fn by_cost(&self) -> Vec<&ModelProfile> {
        let mut sorted: Vec<&ModelProfile> = self.profiles.iter().collect();
        sorted.sort_by(|a, b| {
            a.input_per_mtok
                .partial_cmp(&b.input_per_mtok)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted
    }

    /// Get the cheapest model above a quality floor
    pub fn cheapest_above_quality(&self, quality_floor: f64) -> Option<&ModelProfile> {
        self.by_cost().into_iter().find(|p| p.quality >= quality_floor)
    }

    /// Get the highest quality model
    pub fn best_quality(&self) -> Option<&ModelProfile> {
        self.by_quality().into_iter().next()
    }

    /// Return a new registry containing only models that satisfy the required capabilities
    #[must_use]
    pub fn filtered(&self, required: &RequiredCapabilities) -> Self {
        let profiles = self
            .profiles
            .iter()
            .filter(|p| {
                (!required.tool_calling || p.tool_calling)
                    && (!required.vision || p.vision)
                    && (!required.long_context || p.long_context)
            })
            .cloned()
            .collect();

        Self { profiles }
    }

    /// Return a new registry containing only the profiles `keep` accepts
    #[must_use]
    pub fn restricted(&self, keep: impl Fn(&ModelProfile) -> bool) -> Self {
        let profiles = self.profiles.iter().filter(|p| keep(p)).cloned().collect();
        Self { profiles }
    }

    /// Update observed latency for a model
    pub fn update_latency(&mut self, provider: &str, model: &str, latency_p50_ms: f64) {
        if let Some(profile) = self
            .profiles
            .iter_mut()
            .find(|p| p.provider == provider && p.model == model)
        {
            profile.observed_latency_p50_ms = Some(latency_p50_ms);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_config::{ModelCapabilities, ModelProfileConfig};

    fn test_profiles() -> Vec<ModelProfileConfig> {
        vec![
            ModelProfileConfig {
                provider: "anthropic".to_owned(),
                model: "claude-sonnet-4-20250514".to_owned(),
                display_name: None,
                context_window: 200_000,
                input_per_mtok: 3.0,
                output_per_mtok: 15.0,
                quality: 0.92,
                capabilities: ModelCapabilities {
                    tool_calling: true,
                    vision: true,
                    long_context: true,
                },
                long_context_pricing: None,
            },
            ModelProfileConfig {
                provider: "openai".to_owned(),
                model: "gpt-4o-mini".to_owned(),
                display_name: None,
                context_window: 128_000,
                input_per_mtok: 0.15,
                output_per_mtok: 0.60,
                quality: 0.78,
                capabilities: ModelCapabilities {
                    tool_calling: true,
                    vision: true,
                    long_context: false,
                },
                long_context_pricing: None,
            },
        ]
    }

    #[test]
    fn cheapest_above_quality() {
        let registry = ModelRegistry::from_config(&test_profiles());
        let cheapest = registry.cheapest_above_quality(0.7).unwrap();
        assert_eq!(cheapest.model, "gpt-4o-mini");
    }

    #[test]
    fn best_quality() {
        let registry = ModelRegistry::from_config(&test_profiles());
        let best = registry.best_quality().unwrap();
        assert_eq!(best.model, "claude-sonnet-4-20250514");
    }

    #[test]
    fn estimate_cost() {
        let registry = ModelRegistry::from_config(&test_profiles());
        let profile = registry.find("openai", "gpt-4o-mini").unwrap();
        let cost = profile.estimate_cost(1_000_000, 500_000);
        // 1M * 0.15/1M + 0.5M * 0.60/1M = 0.15 + 0.30 = 0.45
        assert!((cost - 0.45).abs() < 0.001);
    }

    #[test]
    fn long_prompts_price_the_whole_request_at_the_long_context_rate() {
        let mut config = test_profiles().remove(1);
        config.input_per_mtok = 0.10;
        config.output_per_mtok = 0.50;
        config.long_context_pricing = Some(synapse_config::LongContextPricing {
            above_input_tokens: 100_000,
            input_per_mtok: 0.50,
            output_per_mtok: 2.50,
        });
        let registry = ModelRegistry::from_config(&[config]);
        let profile = registry.find("openai", "gpt-4o-mini").unwrap();

        // At the threshold: base rate (0.1M * 0.10 + 1M * 0.50)
        assert!((profile.estimate_cost(100_000, 1_000_000) - 0.51).abs() < 1e-9);
        // Above it: every token at the long rate (0.2M * 0.50 + 1M * 2.50)
        assert!((profile.estimate_cost(200_000, 1_000_000) - 2.6).abs() < 1e-9);
    }

    #[test]
    fn cache_tokens_are_priced_at_their_ratios_of_the_input_rate() {
        let registry = ModelRegistry::from_config(&test_profiles());
        let profile = registry.find("openai", "gpt-4o-mini").unwrap();
        let input = profile.input_per_mtok;
        let output = profile.output_per_mtok;

        // 1M uncached, 1M written, 1M read, 1M output
        let cache = CacheTokens {
            write: 1_000_000,
            write_1h: 0,
            read: 1_000_000,
        };
        let cost = profile.estimate_cost_with_cache(1_000_000, 1_000_000, cache);
        let expected = input.mul_add(1.0 + 1.25 + 0.1, output);
        assert!((cost - expected).abs() < 1e-9);

        // The one hour part of the writes is billed at twice the input rate
        let hourly = CacheTokens {
            write: 1_000_000,
            write_1h: 400_000,
            read: 0,
        };
        let cost = profile.estimate_cost_with_cache(0, 0, hourly);
        let hourly_rate = 0.6_f64.mul_add(1.25, 0.4 * 2.0);
        let expected = hourly_rate * input;
        assert!((cost - expected).abs() < 1e-9);

        // No cache tokens prices exactly like the plain estimate
        assert!(
            (profile.estimate_cost_with_cache(10, 20, CacheTokens::default()) - profile.estimate_cost(10, 20)).abs()
                < 1e-12
        );
    }

    #[test]
    fn filtered_by_long_context() {
        let registry = ModelRegistry::from_config(&test_profiles());
        let caps = RequiredCapabilities {
            long_context: true,
            ..RequiredCapabilities::default()
        };
        let filtered = registry.filtered(&caps);
        assert_eq!(filtered.profiles().len(), 1);
        assert_eq!(filtered.profiles()[0].model, "claude-sonnet-4-20250514");
    }

    #[test]
    fn filtered_by_vision() {
        let registry = ModelRegistry::from_config(&test_profiles());
        // Both models support vision, so both should pass
        let caps = RequiredCapabilities {
            vision: true,
            ..RequiredCapabilities::default()
        };
        let filtered = registry.filtered(&caps);
        assert_eq!(filtered.profiles().len(), 2);
    }

    #[test]
    fn filtered_no_requirements_keeps_all() {
        let registry = ModelRegistry::from_config(&test_profiles());
        let caps = RequiredCapabilities::default();
        let filtered = registry.filtered(&caps);
        assert_eq!(filtered.profiles().len(), 2);
    }

    #[test]
    fn filtered_no_match() {
        // Add a model that lacks tool calling
        let profiles = vec![ModelProfileConfig {
            provider: "local".to_owned(),
            model: "tiny".to_owned(),
            display_name: None,
            context_window: 4096,
            input_per_mtok: 0.0,
            output_per_mtok: 0.0,
            quality: 0.5,
            capabilities: ModelCapabilities {
                tool_calling: false,
                vision: false,
                long_context: false,
            },
            long_context_pricing: None,
        }];
        let registry = ModelRegistry::from_config(&profiles);
        let caps = RequiredCapabilities {
            tool_calling: true,
            ..RequiredCapabilities::default()
        };
        let filtered = registry.filtered(&caps);
        assert!(filtered.profiles().is_empty());
    }

    #[test]
    fn restricted_keeps_only_accepted_profiles() {
        let registry = ModelRegistry::from_config(&test_profiles());
        let restricted = registry.restricted(|p| p.provider == "openai");
        assert!(restricted.profiles().iter().all(|p| p.provider == "openai"));
        assert!(!restricted.profiles().is_empty());
        assert!(restricted.profiles().len() < registry.profiles().len());
    }
}
