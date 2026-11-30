//! Provider shutdown dates of the models the gateway knows, and their
//! documented replacements
//!
//! A request for a model whose shutdown date has arrived is refused with a
//! 400 naming its replacement, before any hold or provider call, instead of
//! failing upstream. Every price table and routable model list is tested
//! against this table, so a retired model cannot linger in one.
//!
//! Sources, read 2026-11-30:
//! - `OpenAI`: <https://developers.openai.com/api/docs/deprecations>
//! - Anthropic: <https://platform.claude.com/docs/en/about-claude/model-deprecations>
//! - Google: <https://aistudio.google.com/docs/deprecations>
//!
//! Add a model here as soon as its provider announces a shutdown date, with
//! the replacement the provider recommends

use std::time::{SystemTime, UNIX_EPOCH};

/// A model's announced shutdown
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shutdown {
    /// Bare model id, as the provider names it (no `provider/` prefix)
    pub model: &'static str,
    /// The provider that serves it
    pub provider: &'static str,
    /// The date requests start failing, `YYYY-MM-DD` (UTC)
    pub date: &'static str,
    /// The replacement the provider recommends
    pub replacement: &'static str,
}

const fn shutdown(
    provider: &'static str,
    model: &'static str,
    date: &'static str,
    replacement: &'static str,
) -> Shutdown {
    Shutdown {
        model,
        provider,
        date,
        replacement,
    }
}

/// Every announced shutdown, retired and upcoming
pub const SHUTDOWNS: &[Shutdown] = &[
    // OpenAI: retired
    shutdown("openai", "dall-e-2", "2026-05-12", "gpt-image-2.6-flare"),
    shutdown("openai", "dall-e-3", "2026-05-12", "gpt-image-2.6-flare"),
    shutdown("openai", "gpt-image-1", "2026-10-23", "gpt-image-2.6-flare"),
    shutdown("openai", "o1", "2026-10-23", "gpt-5.6-sol"),
    shutdown("openai", "o1-pro", "2026-10-23", "gpt-5.6-sol"),
    shutdown("openai", "o1-mini", "2025-10-27", "gpt-5.6-terra"),
    shutdown("openai", "o3-mini", "2026-10-23", "gpt-5.6-sol"),
    shutdown("openai", "o4-mini", "2026-10-23", "gpt-5.6-terra"),
    shutdown("openai", "gpt-4", "2026-10-23", "gpt-5.6-sol"),
    shutdown("openai", "gpt-4-turbo", "2026-10-23", "gpt-5.6-sol"),
    shutdown("openai", "gpt-4.1-nano", "2026-10-23", "gpt-5.6-luna"),
    shutdown("openai", "gpt-4o-2024-05-13", "2026-10-23", "gpt-5.6-sol"),
    shutdown("openai", "gpt-3.5-turbo", "2026-10-23", "gpt-5.6-terra"),
    shutdown("openai", "chatgpt-4o-latest", "2026-02-17", "gpt-5.6-sol"),
    shutdown("openai", "gpt-4.5-preview", "2025-07-14", "gpt-5.6-sol"),
    // OpenAI: upcoming
    shutdown("openai", "gpt-image-1-mini", "2026-12-01", "gpt-image-2.6-flare"),
    shutdown("openai", "gpt-image-1.5", "2026-12-01", "gpt-image-2.6-sunburst"),
    shutdown("openai", "chatgpt-image-latest", "2026-12-01", "gpt-image-2.6-sunburst"),
    shutdown("openai", "gpt-5", "2026-12-11", "gpt-6.1-sol"),
    shutdown("openai", "gpt-5-mini", "2026-12-11", "gpt-6.1-terra"),
    shutdown("openai", "gpt-5-nano", "2026-12-11", "gpt-6-luna"),
    shutdown("openai", "o3", "2026-12-11", "gpt-6.1-sol"),
    shutdown("openai", "tts-1", "2027-01-06", "gpt-realtime-2.1-mini"),
    shutdown("openai", "tts-1-hd", "2027-01-06", "gpt-realtime-2.1-mini"),
    shutdown("openai", "gpt-4o-mini-tts", "2027-01-06", "gpt-realtime-2.1-mini"),
    shutdown("openai", "gpt-4o-2024-08-06", "2027-01-14", "gpt-6-luna"),
    shutdown("openai", "gpt-4o-2024-11-20", "2027-01-14", "gpt-6-luna"),
    shutdown("openai", "gpt-4o-mini-2024-07-18", "2027-01-14", "gpt-6-luna"),
    shutdown("openai", "gpt-4.1-2025-04-14", "2027-01-14", "gpt-6-luna"),
    shutdown("openai", "gpt-4.1-mini-2025-04-14", "2027-01-14", "gpt-6-luna"),
    shutdown("openai", "gpt-image-2", "2027-02-10", "gpt-image-2.6-sunburst"),
    shutdown("openai", "whisper-1", "2027-02-26", "gpt-transcribe"),
    shutdown("openai", "gpt-4o-transcribe", "2027-02-26", "gpt-transcribe"),
    shutdown("openai", "gpt-4o-mini-transcribe", "2027-02-26", "gpt-transcribe"),
    // Anthropic: retired (the undated ids are aliases of the same models)
    shutdown(
        "anthropic",
        "claude-sonnet-4-5-20250929",
        "2026-11-30",
        "claude-sonnet-5-5",
    ),
    shutdown("anthropic", "claude-sonnet-4-5", "2026-11-30", "claude-sonnet-5-5"),
    shutdown("anthropic", "claude-opus-4-1-20250805", "2026-08-05", "claude-opus-4-8"),
    shutdown("anthropic", "claude-opus-4-1", "2026-08-05", "claude-opus-4-8"),
    shutdown("anthropic", "claude-opus-4-20250514", "2026-06-15", "claude-opus-4-8"),
    shutdown("anthropic", "claude-opus-4-0", "2026-06-15", "claude-opus-4-8"),
    shutdown(
        "anthropic",
        "claude-sonnet-4-20250514",
        "2026-06-15",
        "claude-sonnet-5-5",
    ),
    shutdown("anthropic", "claude-sonnet-4-0", "2026-06-15", "claude-sonnet-5-5"),
    shutdown(
        "anthropic",
        "claude-3-haiku-20240307",
        "2026-04-20",
        "claude-haiku-4-5-20251001",
    ),
    shutdown(
        "anthropic",
        "claude-3-5-haiku-20241022",
        "2026-02-19",
        "claude-haiku-4-5-20251001",
    ),
    shutdown(
        "anthropic",
        "claude-3-7-sonnet-20250219",
        "2026-02-19",
        "claude-sonnet-5-5",
    ),
    shutdown("anthropic", "claude-3-opus-20240229", "2026-01-05", "claude-opus-4-8"),
    shutdown(
        "anthropic",
        "claude-3-5-sonnet-20241022",
        "2025-10-28",
        "claude-sonnet-5-5",
    ),
    shutdown(
        "anthropic",
        "claude-3-5-sonnet-20240620",
        "2025-10-28",
        "claude-sonnet-5-5",
    ),
    // Anthropic: upcoming
    shutdown("anthropic", "claude-opus-4-5-20251101", "2027-01-22", "claude-opus-5-5"),
    shutdown("anthropic", "claude-opus-4-5", "2027-01-22", "claude-opus-5-5"),
    // Google: retired
    shutdown("google", "gemini-2.0-flash", "2026-06-01", "gemini-3.6-flash"),
    shutdown("google", "gemini-2.0-flash-001", "2026-06-01", "gemini-3.6-flash"),
    shutdown("google", "gemini-2.0-flash-lite", "2026-06-01", "gemini-3.1-flash-lite"),
    shutdown(
        "google",
        "gemini-2.0-flash-lite-001",
        "2026-06-01",
        "gemini-3.1-flash-lite",
    ),
    shutdown("google", "gemini-3-pro-preview", "2026-03-09", "gemini-3.1-pro-preview"),
    shutdown(
        "google",
        "gemini-3.1-flash-lite-preview",
        "2026-05-25",
        "gemini-3.1-flash-lite",
    ),
    shutdown(
        "google",
        "gemini-embedding-2-preview",
        "2026-11-06",
        "gemini-embedding-2",
    ),
    shutdown("google", "text-embedding-004", "2026-01-14", "gemini-embedding-2"),
    // Google: upcoming
    shutdown("google", "gemini-2.5-pro", "2026-12-01", "gemini-3.8-flash"),
    shutdown("google", "gemini-2.5-flash", "2026-12-01", "gemini-3.5-flash-lite"),
];

/// Days since 1970-01-01 of a `YYYY-MM-DD` date, `None` when malformed
#[must_use]
pub fn days_from_date(date: &str) -> Option<i64> {
    let mut parts = date.splitn(3, '-');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: i64 = parts.next()?.parse().ok()?;
    let day: i64 = parts.next()?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Days from civil (proleptic Gregorian), after Howard Hinnant's algorithm
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// Today in days since 1970-01-01 (UTC)
#[must_use]
pub fn today() -> i64 {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    i64::try_from(secs / 86_400).unwrap_or(i64::MAX)
}

/// Model id without its `provider/` prefix
fn bare(model: &str) -> &str {
    model.rsplit_once('/').map_or(model, |(_, name)| name)
}

/// The announced shutdown of a model (bare or `provider/`-prefixed), if any
#[must_use]
pub fn shutdown_of(model: &str) -> Option<&'static Shutdown> {
    let model = bare(model);
    SHUTDOWNS.iter().find(|s| s.model == model)
}

/// The shutdown of a model retired by `day` (its shutdown date has arrived)
#[must_use]
pub fn retired_on(model: &str, day: i64) -> Option<&'static Shutdown> {
    shutdown_of(model).filter(|s| days_from_date(s.date).is_some_and(|date| date <= day))
}

/// The shutdown of a model already retired today
#[must_use]
pub fn retired(model: &str) -> Option<&'static Shutdown> {
    retired_on(model, today())
}

/// The shutdown of a model whose shutdown date is already in the past,
/// for tests that keep retired models out of price tables and model lists
#[must_use]
pub fn shut_down_before_today(model: &str) -> Option<&'static Shutdown> {
    shutdown_of(model).filter(|s| days_from_date(s.date).is_some_and(|date| date < today()))
}

impl Shutdown {
    /// The client message for a request naming this retired model
    #[must_use]
    pub fn message(&self) -> String {
        format!(
            "model '{}' was retired by its provider on {}; use '{}' instead",
            self.model, self.date, self.replacement
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_has_a_valid_date_and_a_live_replacement() {
        for entry in SHUTDOWNS {
            let date = days_from_date(entry.date);
            assert!(date.is_some(), "{entry:?}");
            // A replacement is never itself retired by the time its model is
            if let Some(next) = shutdown_of(entry.replacement) {
                assert!(
                    days_from_date(next.date) > date,
                    "{} is replaced by {}, which shuts down first",
                    entry.model,
                    entry.replacement
                );
            }
        }
    }

    #[test]
    fn every_model_is_listed_once() {
        for (i, entry) in SHUTDOWNS.iter().enumerate() {
            assert!(
                SHUTDOWNS[i + 1..].iter().all(|other| other.model != entry.model),
                "{} is listed twice",
                entry.model
            );
        }
    }

    #[test]
    fn a_model_is_retired_from_its_shutdown_date() {
        let day = days_from_date("2026-11-30").unwrap();
        assert!(retired_on("claude-sonnet-4-5-20250929", day).is_some());
        assert!(retired_on("anthropic/claude-sonnet-4-5-20250929", day).is_some());
        assert!(retired_on("gpt-image-1-mini", day).is_none(), "retires on 2026-12-01");
        assert!(retired_on("gpt-image-1-mini", day + 1).is_some());
        assert!(retired_on("claude-sonnet-5-5", day).is_none());
    }

    #[test]
    fn the_message_names_the_replacement() {
        let message = retired_on("o3-mini", days_from_date("2026-11-30").unwrap())
            .unwrap()
            .message();
        assert_eq!(
            message,
            "model 'o3-mini' was retired by its provider on 2026-10-23; use 'gpt-5.6-sol' instead"
        );
    }

    #[test]
    fn dates_convert_to_days_since_the_epoch() {
        assert_eq!(days_from_date("1970-01-01"), Some(0));
        assert_eq!(days_from_date("2000-03-01"), Some(11_017));
        assert_eq!(days_from_date("2026-13-01"), None);
        assert_eq!(days_from_date("soon"), None);
    }
}
