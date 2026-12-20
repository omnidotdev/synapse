//! Guard the production config: it must parse and pass boot validation
//! (priced managed models, billing rules), so a bad edit fails CI rather than
//! the production rollout

#[test]
fn prod_config_parses_and_validates() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");

    // Every `{{ env.* }}` placeholder sits inside a string; a URL-shaped value
    // satisfies both URL and secret fields
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");

    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");
    config.validate().expect("prod config passes boot validation");
}

/// Posture C products (AI included in the `SaaS` tier) must be declared with
/// their allowance meter and the fleet retail margin, or their AI would draw
/// on the pooled wallet instead of the included allowance
#[test]
fn prod_config_declares_posture_c_products() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");
    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");
    let billing = config.billing.expect("billing configured");

    for product in ["myfi", "backfeed"] {
        assert_eq!(
            billing.included_allowance_products.get(product).map(String::as_str),
            Some("ai_credits"),
            "{product} must bill its included allowance meter"
        );
        assert!(
            (billing.product_margins.get(product).copied().unwrap_or_default() - 2.0).abs() < f64::EPSILON,
            "{product} must carry the fleet retail margin"
        );
    }
}

/// Managed spend always fails closed, so prod no longer carries the
/// deprecated wallet fail mode that once let it be relaxed
#[test]
fn prod_config_has_no_relaxable_spend_fail_mode() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");
    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");
    let billing = config.billing.expect("billing configured");

    assert_eq!(billing.wallet_fail_mode, None);
}

/// Managed AI on the pooled credit wallet is never spendable by a free
/// account that never paid, so free grants cannot be farmed
#[test]
fn prod_config_requires_a_paying_customer_for_wallet_spend() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");
    assert!(
        raw.contains("\nwallet_requires_paying_customer = true\n"),
        "prod must set wallet_requires_paying_customer explicitly"
    );
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");
    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");
    let billing = config.billing.expect("billing configured");

    assert!(billing.wallet_requires_paying_customer);
}

/// Every product with a product-scoped chat key has a model policy, so its
/// picker and default come from the gateway, and the policy matches what the
/// product sends today (each listed model is priced: `validate` checks that)
#[test]
fn prod_config_declares_product_model_policies() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");
    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");
    let billing = config.billing.expect("billing configured");

    let keystone = &billing.products["keystone"];
    assert_eq!(
        keystone.models,
        [
            "anthropic/claude-sonnet-5-5",
            "anthropic/claude-opus-5-5",
            "anthropic/claude-haiku-5-5"
        ]
    );
    assert_eq!(keystone.default_model, "anthropic/claude-sonnet-5-5");
    // Beacon's free default is Haiku-class; its picker offers the current
    // Claude line only, cheapest first
    let beacon = &billing.products["beacon"];
    assert_eq!(beacon.default_model, "anthropic/claude-haiku-5-5");
    assert_eq!(
        beacon.models,
        [
            "anthropic/claude-haiku-5-5",
            "anthropic/claude-sonnet-5-5",
            "anthropic/claude-opus-5-5"
        ]
    );

    // Facet runs Sonnet 5.5 (its configured model and fallback); Opus 5.5 is
    // the documented max-quality override, and Haiku 5.5 serves only the
    // card-verified free allowance
    let facet = &billing.products["facet"];
    assert_eq!(facet.default_model, "anthropic/claude-sonnet-5-5");
    assert_eq!(
        facet.models,
        [
            "anthropic/claude-sonnet-5-5",
            "anthropic/claude-opus-5-5",
            "anthropic/claude-haiku-5-5"
        ]
    );

    // The card-verified free allowance is held to Haiku 5.5, the cheapest
    // adequate model, on every wallet product; myfi bills an included
    // allowance, never the wallet, so it has none
    for product in ["keystone", "facet", "beacon", "creator"] {
        assert_eq!(
            billing.products[product].free_model.as_deref(),
            Some("anthropic/claude-haiku-5-5"),
            "{product}"
        );
    }
    assert_eq!(billing.products["myfi"].free_model, None);

    // myfi sends `auto` for categorization, on Haiku 5.5 (an included allowance)
    let myfi = &billing.products["myfi"];
    assert_eq!(myfi.default_model, "anthropic/claude-haiku-5-5");
    assert_eq!(myfi.models, ["anthropic/claude-haiku-5-5"]);

    // Fractal's in-app assistant is pinned to Sonnet 5.5: one model, so it
    // never fails over to another provider, and no free model
    let fractal = &billing.products["fractal"];
    assert_eq!(fractal.default_model, "anthropic/claude-sonnet-5-5");
    assert_eq!(fractal.models, ["anthropic/claude-sonnet-5-5"]);
    assert_eq!(fractal.free_model, None);
    assert!(
        (billing.product_margins.get("fractal").copied().unwrap_or_default() - 2.0).abs() < f64::EPSILON,
        "fractal must carry the fleet retail margin"
    );
    assert!(
        !billing.included_allowance_products.contains_key("fractal"),
        "fractal spends the pooled credit wallet, not an included allowance meter"
    );

    // Creator reads its picker from the gateway; Haiku 5.5 default, with
    // GPT-4o mini kept as its OpenAI option
    let creator = &billing.products["creator"];
    assert_eq!(creator.default_model, "anthropic/claude-haiku-5-5");
    assert_eq!(
        creator.models,
        [
            "anthropic/claude-haiku-5-5",
            "anthropic/claude-sonnet-5-5",
            "openai/gpt-4o-mini"
        ]
    );

    // No product is offered a retired-generation or superseded model
    let retired = [
        "anthropic/claude-sonnet-4-5-20250929",
        "anthropic/claude-sonnet-4-6",
        "anthropic/claude-haiku-4-5-20251001",
        "anthropic/claude-opus-4-6",
        "openai/gpt-4o",
    ];
    for (product, policy) in &billing.products {
        for model in &policy.models {
            assert!(!retired.contains(&model.as_str()), "{product} still offers {model}");
        }
    }

    // Smart routing's threshold models are current, priced models
    let threshold = &config.llm.routing.threshold;
    for id in [&threshold.low_complexity_model, &threshold.high_complexity_model] {
        let (provider, model) = id
            .as_deref()
            .and_then(|id| id.split_once('/'))
            .expect("threshold model");
        assert!(
            config
                .llm
                .routing
                .models
                .iter()
                .any(|p| p.provider == provider && p.model == model),
            "{provider}/{model} is priced"
        );
    }
}

/// Retired model ids outside the provider shutdown table
/// (`synapse_core::lifecycle`, which covers `OpenAI`, Anthropic, and Google)
const OTHER_RETIRED_MODELS: &[&str] = &[
    // NVIDIA's catalog dropped it for moonshotai/kimi-k2.6 (404 upstream)
    "nvidia/moonshotai/kimi-k2.5",
];

/// A model whose provider shutdown date is already in the past
fn retired(id: &str) -> bool {
    OTHER_RETIRED_MODELS.contains(&id) || synapse_core::lifecycle::shut_down_before_today(id).is_some()
}

/// Failover and routing only ever land on current, priced models, and every
/// failover group's first fallback crosses vendors
#[test]
fn prod_config_failover_and_routing_use_current_priced_models() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");
    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");

    let priced: Vec<String> = config
        .llm
        .routing
        .models
        .iter()
        .map(|m| format!("{}/{}", m.provider, m.model))
        .collect();

    // No retired id is priced (a priced retired model 404s upstream after
    // passing the spend check)
    for id in &priced {
        assert!(!retired(id), "{id} is retired but priced");
    }

    let current = |id: &str, role: &str| {
        assert!(priced.iter().any(|p| p == id), "{role} {id} is not priced");
        assert!(!retired(id), "{role} {id} is retired");
        // A failover, routing, or product target has no announced shutdown
        // at all, so it never lands on a model about to retire
        let shutdown = synapse_core::lifecycle::shutdown_of(id);
        assert!(
            shutdown.is_none(),
            "{role} {id} shuts down on {:?}",
            shutdown.map(|s| s.date)
        );
    };

    let threshold = &config.llm.routing.threshold;
    for id in [&threshold.low_complexity_model, &threshold.high_complexity_model]
        .into_iter()
        .flatten()
    {
        current(id, "threshold model");
    }

    let groups = &config.llm.failover.equivalence_groups;
    assert!(!groups.is_empty(), "failover groups configured");
    for group in groups {
        for id in &group.models {
            current(id, &format!("failover group {}", group.name));
        }
        let providers: std::collections::HashSet<_> = group
            .models
            .iter()
            .filter_map(|m| m.split_once('/').map(|(p, _)| p))
            .collect();
        assert!(providers.len() >= 2, "failover group {} spans vendors", group.name);
    }

    // The gateway tries the first other member of the first group listing a
    // model; that fallback must be another vendor, or a provider outage fails
    // over into the same outage
    for id in groups.iter().flat_map(|g| g.models.iter()) {
        let group = groups.iter().find(|g| g.models.contains(id)).expect("group");
        let fallback = group.models.iter().find(|m| *m != id).expect("fallback");
        let vendor = |m: &str| m.split_once('/').map(|(p, _)| p.to_owned());
        assert_ne!(
            vendor(id),
            vendor(fallback),
            "{id} falls back to {fallback}, the same vendor"
        );
    }

    if let Some(billing) = &config.billing {
        for (product, policy) in &billing.products {
            for id in &policy.models {
                current(id, &format!("{product} policy model"));
            }
        }
    }
}

/// Upstreams whose terms allow trial or evaluation use only (no production
/// traffic, no reselling through a competing service), keyed by the provider
/// name and API host they would appear under
const TRIAL_ONLY_PROVIDERS: &[(&str, &str)] = &[("nvidia", "api.nvidia.com")];

/// Production must never route, price, bill, or offer a trial-only upstream:
/// no provider entry for it, no managed key, and no priced, failover, routing,
/// or product-policy model under its name
#[test]
fn prod_config_excludes_trial_only_providers() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");
    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");

    let mut model_ids: Vec<String> = config
        .llm
        .routing
        .models
        .iter()
        .map(|m| format!("{}/{}", m.provider, m.model))
        .collect();
    model_ids.extend(
        config
            .llm
            .failover
            .equivalence_groups
            .iter()
            .flat_map(|g| g.models.iter().cloned()),
    );
    let threshold = &config.llm.routing.threshold;
    model_ids.extend(
        [&threshold.low_complexity_model, &threshold.high_complexity_model]
            .into_iter()
            .flatten()
            .cloned(),
    );
    if let Some(billing) = &config.billing {
        for policy in billing.products.values() {
            model_ids.extend(policy.models.iter().cloned());
            model_ids.push(policy.default_model.clone());
        }
    }

    for (name, host) in TRIAL_ONLY_PROVIDERS {
        assert!(
            !raw.to_lowercase().contains(host),
            "prod config points at trial-only host {host}"
        );
        assert!(
            !config.llm.providers.contains_key(*name),
            "prod config declares trial-only LLM provider {name}"
        );
        for (provider, provider_config) in &config.llm.providers {
            let base = provider_config.base_url.as_ref().map(url::Url::as_str);
            assert!(
                !base.is_some_and(|url| url.contains(host)),
                "LLM provider {provider} points at trial-only host {host}"
            );
        }
        if let Some(billing) = &config.billing {
            assert!(
                !billing.managed_providers.contains_key(*name),
                "prod config holds a managed key for trial-only provider {name}"
            );
        }
        let prefix = format!("{name}/");
        for id in &model_ids {
            assert!(!id.starts_with(&prefix), "{id} routes to trial-only provider {name}");
        }
    }
}

/// The gateway sits behind exactly one proxy (the Fractal edge), so the
/// per-IP limit keys on the right-most X-Forwarded-For entry
#[test]
fn prod_config_trusts_one_proxy_hop() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/synapse.prod.toml");
    let raw = std::fs::read_to_string(path).expect("read prod config");
    let placeholders = regex::Regex::new(r"\{\{.*?\}\}").expect("placeholder pattern");
    let expanded = placeholders.replace_all(&raw, "http://placeholder.invalid");
    let config: synapse_config::Config = toml::from_str(&expanded).expect("parse prod config");

    let client_ip = config.server.client_ip.expect("client_ip configured");
    assert_eq!(client_ip.trusted_hops, Some(1));
}
