//! Guardrails middleware for content filtering on LLM requests

use std::sync::Arc;

use axum::body::Body;
use axum::extract::Request;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use http::StatusCode;
use synapse_core::TokenLimits;
use synapse_guardrails::GuardrailEngine;

/// Check request body content against guardrails
///
/// When a `TokenLimits` extension is present (set by the entitlement
/// middleware), the per-request input token limit from the user's tier
/// overrides the static `MaxInputTokens` guardrail rule. This ensures
/// free-tier users are capped at 8,192 tokens while Pro/Team retain
/// 200,000.
pub async fn guardrails_middleware(engine: Arc<GuardrailEngine>, request: Request, next: Next) -> Response {
    // Only check LLM completion endpoints
    let path = request.uri().path();
    let is_llm_endpoint = path == "/v1/chat/completions" || path == "/v1/messages";

    if !is_llm_endpoint {
        return next.run(request).await;
    }

    // Extract tier-specific token limits if set by entitlement middleware
    let token_limits = request.extensions().get::<TokenLimits>().cloned();

    // Buffer the request body for inspection
    let (parts, body) = request.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, synapse_llm::handler::REQUEST_BODY_LIMIT_BYTES).await else {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            axum::Json(serde_json::json!({
                "error": {
                    "message": "request body too large for guardrail inspection",
                    "type": "invalid_request_error"
                }
            })),
        )
            .into_response();
    };

    // Extract text content from the request for inspection
    if let Ok(body_str) = std::str::from_utf8(&bytes) {
        let content = extract_message_content(body_str);
        if !content.is_empty() {
            // Enforce tier-specific input token limit before the generic guardrails.
            // The entitlement middleware resolves the per-request cap from Aether
            // (free=8192, pro/team=200000); this check runs it against the
            // estimated token count
            if let Some(ref limits) = token_limits {
                // Use char-based estimation (~4 chars per token) which handles
                // code and whitespace-sparse content much better than word-based
                let estimated_tokens = content.len().div_ceil(4);

                if estimated_tokens > limits.max_input_tokens {
                    tracing::warn!(
                        estimated_tokens,
                        limit = limits.max_input_tokens,
                        "per-request input token limit exceeded"
                    );
                    return (
                        StatusCode::FORBIDDEN,
                        axum::Json(serde_json::json!({
                            "error": {
                                "message": format!(
                                    "request blocked by content policy: estimated {estimated_tokens} input tokens exceeds your plan limit of {}",
                                    limits.max_input_tokens
                                ),
                                "type": "content_policy_violation",
                                "code": "input_token_limit_exceeded"
                            }
                        })),
                    )
                        .into_response();
                }
            }

            // Run the static guardrail rules (PII, keywords, absolute token ceiling)
            let result = engine.check(&content);
            if result.blocked {
                let (rule, reason) = result
                    .block_reason
                    .unwrap_or_else(|| ("unknown".to_owned(), "content blocked".to_owned()));
                tracing::warn!(rule, reason, "guardrails blocked request");

                return (
                    StatusCode::FORBIDDEN,
                    axum::Json(serde_json::json!({
                        "error": {
                            "message": format!("request blocked by content policy: {reason}"),
                            "type": "content_policy_violation",
                            "code": "content_blocked"
                        }
                    })),
                )
                    .into_response();
            }
        }
    }

    // Also enforce per-request max_output_tokens by clamping the request body.
    // If the user requested more output tokens than their plan allows, cap it
    let body_bytes: Vec<u8> = token_limits.as_ref().map_or_else(
        || bytes.to_vec(),
        |limits| clamp_max_tokens(&bytes, limits.max_output_tokens),
    );

    // Reconstruct request with buffered body
    let request = Request::from_parts(parts, Body::from(body_bytes));
    next.run(request).await
}

/// Clamp the output limit in the request body to the tier limit
///
/// Splices the new value into the original bytes and leaves every other byte
/// as sent: re-serializing would reorder keys and reformat the body, and a
/// prompt cache upstream is keyed on the body's content. A body the splice
/// cannot read (a repeated limit field) is clamped by re-serializing it
fn clamp_max_tokens(bytes: &[u8], limit: usize) -> Vec<u8> {
    #[derive(Default)]
    struct Slot<'a>(Option<&'a serde_json::value::RawValue>);

    impl<'de: 'a, 'a> serde::Deserialize<'de> for Slot<'a> {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            <&serde_json::value::RawValue>::deserialize(deserializer).map(|raw| Self(Some(raw)))
        }
    }

    #[derive(serde::Deserialize)]
    struct Limits<'a> {
        #[serde(default, borrow)]
        max_tokens: Slot<'a>,
        #[serde(default, borrow)]
        max_completion_tokens: Slot<'a>,
    }

    fn locate<'a>(bytes: &[u8], slot: &Slot<'a>) -> Option<(usize, usize, &'a str)> {
        slot.0.map(|raw| {
            let start = raw.get().as_ptr().addr().wrapping_sub(bytes.as_ptr().addr());
            (start, start + raw.get().len(), raw.get())
        })
    }
    // A raw value borrows from `bytes`, so its address locates its span
    let Ok(limits) = serde_json::from_slice::<Limits<'_>>(bytes) else {
        return clamp_max_tokens_reserializing(bytes, limit);
    };
    let unset = |slot: &Slot<'_>| slot.0.is_none_or(|raw| raw.get().trim() == "null");

    // (start, end, replacement)
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    if unset(&limits.max_tokens) && unset(&limits.max_completion_tokens) {
        if let Some((start, end, _)) = locate(bytes, &limits.max_tokens) {
            edits.push((start, end, limit.to_string()));
        } else if let Some(close) = bytes.iter().rposition(|byte| *byte == b'}') {
            let empty = bytes[..close]
                .iter()
                .skip_while(|byte| **byte != b'{')
                .skip(1)
                .all(u8::is_ascii_whitespace);
            let separator = if empty { "" } else { "," };
            edits.push((close, close, format!("{separator}\"max_tokens\":{limit}")));
        }
        tracing::debug!(limit, "set output token limit on a request without one");
    }
    for slot in [&limits.max_tokens, &limits.max_completion_tokens] {
        if let Some((start, end, raw)) = locate(bytes, slot)
            && raw.parse::<u64>().is_ok_and(|current| current > limit as u64)
        {
            edits.push((start, end, limit.to_string()));
            tracing::debug!(limit, "clamped output token limit");
        }
    }

    edits.sort_by_key(|(start, ..)| std::cmp::Reverse(*start));
    let mut body = bytes.to_vec();
    for (start, end, replacement) in edits {
        body.splice(start..end, replacement.bytes());
    }
    body
}

/// Clamp the `max_tokens` field in the request body to the tier limit
///
/// If the requested `max_tokens` exceeds the plan limit, silently cap it.
/// This is friendlier than rejecting the request outright for output tokens.
/// A request that sets no output limit gets the tier limit as its
/// `max_tokens`: left unset, an `OpenAI`-format request's output is bounded
/// only by the model, so neither the tier cap nor the spend check (which
/// estimates on `max_tokens`) would bound it
fn clamp_max_tokens_reserializing(bytes: &[u8], limit: usize) -> Vec<u8> {
    let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return bytes.to_vec();
    };

    let mut modified = false;

    let unset = |field: &str| value.get(field).is_none_or(serde_json::Value::is_null);
    if value.is_object() && unset("max_tokens") && unset("max_completion_tokens") {
        value["max_tokens"] = serde_json::Value::Number(serde_json::Number::from(limit));
        modified = true;
        tracing::debug!(limit, "set output token limit on a request without one");
    }

    // OpenAI format: `max_tokens` or `max_completion_tokens`
    // Anthropic format: `max_tokens` (same field, handled here)
    for field in &["max_tokens", "max_completion_tokens"] {
        if let Some(current) = value.get(*field).and_then(serde_json::Value::as_u64)
            && current > limit as u64
        {
            value[*field] = serde_json::Value::Number(serde_json::Number::from(limit));
            modified = true;
            tracing::debug!(
                field,
                requested = current,
                clamped = limit,
                "clamped output token limit"
            );
        }
    }

    if modified {
        serde_json::to_vec(&value).unwrap_or_else(|_| bytes.to_vec())
    } else {
        bytes.to_vec()
    }
}

/// Extract message text content from a JSON request body
fn extract_message_content(body: &str) -> String {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return String::new();
    };

    let mut content_parts = Vec::new();

    // Extract from top-level system field (Anthropic format)
    if let Some(system) = value.get("system") {
        if let Some(text) = system.as_str() {
            content_parts.push(text.to_owned());
        } else if let Some(parts) = system.as_array() {
            for part in parts {
                if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                    content_parts.push(text.to_owned());
                }
            }
        }
    }

    // Extract from messages array (OpenAI and Anthropic formats)
    if let Some(messages) = value.get("messages").and_then(|m| m.as_array()) {
        for msg in messages {
            // String content
            if let Some(text) = msg.get("content").and_then(|c| c.as_str()) {
                content_parts.push(text.to_owned());
            }
            // Array content (multipart)
            if let Some(parts) = msg.get("content").and_then(|c| c.as_array()) {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                        content_parts.push(text.to_owned());
                    }
                }
            }
        }
    }

    content_parts.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_openai_messages() {
        let body = r#"{"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello world"}]}"#;
        let content = extract_message_content(body);
        assert_eq!(content, "Hello world");
    }

    #[test]
    fn extract_multipart_messages() {
        let body = r#"{"model": "gpt-4o", "messages": [{"role": "user", "content": [{"type": "text", "text": "Look at this"}, {"type": "image", "url": "..."}]}]}"#;
        let content = extract_message_content(body);
        assert_eq!(content, "Look at this");
    }

    #[test]
    fn extract_multiple_messages() {
        let body = r#"{"messages": [{"role": "system", "content": "You are helpful"}, {"role": "user", "content": "Hi there"}]}"#;
        let content = extract_message_content(body);
        assert_eq!(content, "You are helpful\nHi there");
    }

    #[test]
    fn extract_empty_on_invalid_json() {
        let content = extract_message_content("not json");
        assert!(content.is_empty());
    }

    #[test]
    fn clamp_max_tokens_caps_over_limit() {
        let body = serde_json::json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 50000
        });
        let bytes = serde_json::to_vec(&body).unwrap();
        let result = clamp_max_tokens(&bytes, 4096);
        let parsed: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(parsed["max_tokens"], 4096);
    }

    #[test]
    fn clamp_max_tokens_preserves_under_limit() {
        let body = serde_json::json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1000
        });
        let bytes = serde_json::to_vec(&body).unwrap();
        let result = clamp_max_tokens(&bytes, 4096);
        let parsed: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(parsed["max_tokens"], 1000);
    }

    #[test]
    fn clamp_max_completion_tokens_caps_over_limit() {
        let body = serde_json::json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 100_000
        });
        let bytes = serde_json::to_vec(&body).unwrap();
        let result = clamp_max_tokens(&bytes, 32768);
        let parsed: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(parsed["max_completion_tokens"], 32768);
    }

    #[test]
    fn a_request_without_an_output_limit_gets_the_tier_limit() {
        let body = serde_json::json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let bytes = serde_json::to_vec(&body).unwrap();
        let result = clamp_max_tokens(&bytes, 1024);
        let parsed: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(parsed["max_tokens"], 1024);
    }

    #[test]
    fn a_request_with_max_completion_tokens_is_not_given_max_tokens() {
        let body = serde_json::json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 500
        });
        let bytes = serde_json::to_vec(&body).unwrap();
        let result = clamp_max_tokens(&bytes, 1024);
        let parsed: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert!(parsed.get("max_tokens").is_none());
        assert_eq!(parsed["max_completion_tokens"], 500);
    }

    #[test]
    fn clamping_leaves_every_other_byte_as_sent() {
        let body = r#"{ "system":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}}], "max_tokens" : 50000 ,"model":"m", "zeta":1,"alpha":2}"#;
        let clamped = clamp_max_tokens(body.as_bytes(), 4096);
        assert_eq!(String::from_utf8(clamped).unwrap(), body.replace("50000", "4096"));
        // Under the limit, nothing changes at all
        assert_eq!(clamp_max_tokens(body.as_bytes(), 100_000), body.as_bytes());
    }

    #[test]
    fn a_missing_limit_is_inserted_without_touching_the_rest() {
        let body = r#"{"zeta":1, "model":"m", "alpha":[1, 2] }"#;
        let clamped = String::from_utf8(clamp_max_tokens(body.as_bytes(), 1024)).unwrap();
        assert_eq!(clamped, r#"{"zeta":1, "model":"m", "alpha":[1, 2] ,"max_tokens":1024}"#);
        assert_eq!(
            String::from_utf8(clamp_max_tokens(b"{}", 7)).unwrap(),
            r#"{"max_tokens":7}"#
        );
        let null = r#"{"max_tokens":null,"model":"m"}"#;
        assert_eq!(
            String::from_utf8(clamp_max_tokens(null.as_bytes(), 9)).unwrap(),
            r#"{"max_tokens":9,"model":"m"}"#
        );
    }

    #[test]
    fn a_repeated_limit_is_still_clamped() {
        let result = clamp_max_tokens(br#"{"max_tokens":1,"max_tokens":50000}"#, 4096);
        let parsed: serde_json::Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(parsed["max_tokens"], 4096);
    }

    #[test]
    fn clamp_max_tokens_handles_invalid_json() {
        let bytes = b"not json";
        let result = clamp_max_tokens(bytes, 4096);
        assert_eq!(result, bytes);
    }

    #[test]
    fn char_based_token_estimation_handles_code() {
        // Code with minimal whitespace: "fn main(){let x=vec![1,2,3];}" = 30 chars
        let code = "fn main(){let x=vec![1,2,3];}";
        let estimated = code.len().div_ceil(4);
        // 30 chars / 4 = ~8 tokens (reasonable)
        assert_eq!(estimated, 8);

        // Word-based would give: 3 words * 1.3 = 4 tokens (undercount for dense code)
        let word_count = code.split_whitespace().count();
        assert_eq!(word_count, 3); // proves word-based undercounts for code
    }

    #[test]
    fn char_based_token_estimation_handles_prose() {
        // Normal English prose: ~5 chars per word, ~1.3 tokens per word
        // "Hello world this is a test" = 26 chars, 6 words
        let prose = "Hello world this is a test";
        let estimated = prose.len().div_ceil(4);
        // 26 chars / 4 = ~7 tokens (close to 6 words * 1.3 = 7.8)
        assert!((6..=9).contains(&estimated));
    }
}
