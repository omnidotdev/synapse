//! Upstream prices for image models, used to bill managed image requests
//!
//! Source: the `OpenAI` API pricing page (Image tokens, Standard tier) and the
//! image generation guide's cost section, read 2026-11-13 and, for the GPT
//! Image 2 line, 2026-11-30:
//! <https://developers.openai.com/api/docs/pricing>
//! <https://developers.openai.com/api/docs/guides/image-generation#calculating-costs>
//!
//! Only models listed here are billable on Omni's key; a managed generation
//! or edit for any other model is refused before the provider is called.
//! A model its provider has retired (see `synapse_core::lifecycle`) is
//! removed from this table: `gpt-image-1`, `dall-e-2`, and `dall-e-3` are
//! retired and no longer priced
//!
//! A request is held at an upper bound of what it can cost before it is sent
//! and charged from the usage `OpenAI` reports once served, so the hold must
//! never fall below the charge: every input to [`GptImagePrice::estimate_usd`]
//! is rounded up, never down

use crate::types::ImageUsage;

/// Tokens in one million
const PER_MTOK: f64 = 1_000_000.0;

/// Worst-case low-fidelity input tokens for one reference image
///
/// `OpenAI` publishes input image tokenization only for GPT Image 1: shortest
/// side scaled to 512px, 65 base tokens plus 129 per 512px tile. An image with
/// an aspect ratio up to 3:1 spans at most 3 tiles, so 65 + 3 * 129. Used for
/// the pre-request estimate only; the charge uses the usage `OpenAI` reports
const ESTIMATED_INPUT_IMAGE_TOKENS: u64 = 65 + 3 * 129;

/// Extra input tokens per reference image at `input_fidelity=high` (the
/// published worst case, for portrait or landscape inputs)
const ESTIMATED_HIGH_FIDELITY_EXTRA_TOKENS: u64 = 6240;

/// Headroom over `OpenAI`'s output token calculator
///
/// The calculator is an estimate: `gpt-image-2.6-flare` at low quality and
/// 1024x1024 reported 824 output tokens on 2026-11-30 where the calculator
/// gives 823. Five percent covers that rounding with room to spare
const CALCULATOR_HEADROOM: f64 = 1.05;

/// Sizes the gateway sends (`params::prepare` refuses any other), in the
/// column order of the published per-image tables: square, portrait,
/// landscape
const SIZES: [(u32, u32); 3] = [(1024, 1024), (1024, 1536), (1536, 1024)];

/// Output tokens per image for the models before `gpt-image-2`, by quality
/// (low, medium, high) and size (as [`SIZES`]), from the guide's
/// "Output tokens per image" table
const LEGACY_OUTPUT_TOKENS: [[u64; 3]; 3] = [[272, 408, 400], [1056, 1584, 1568], [4160, 6240, 6208]];

/// Text input tokens the provider adds around a prompt
///
/// Reported text input exceeds the prompt's own tokens: a 28-byte, six-word
/// prompt reported 12 on 2026-11-30. Held generously, since a token of text
/// input costs a few millionths of a dollar
const PROMPT_OVERHEAD_TOKENS: usize = 64;

/// How a model's output tokens are known before the request is sent
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutputEstimate {
    /// Published per-image costs and output tokens (models before
    /// `gpt-image-2`), by quality (low, medium, high) and size (as
    /// [`SIZES`]). The dearer of the two is held, since a model's per-image
    /// cost and its token count at its rate do not always agree
    Table {
        /// Per-image output cost in USD
        per_image: [[f64; 3]; 3],
    },
    /// `OpenAI`'s published output token calculator (the GPT Image 2 line):
    /// a tile grid per quality (low, medium, high) scaled by the pixel count,
    /// then a per-quality multiplier
    Calculator {
        /// Tiles along the long edge, by quality
        grid: [u32; 3],
        /// Multiplier applied to the token count, by quality
        multiplier: [f64; 3],
    },
}

/// Prices for one GPT Image model in USD
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GptImagePrice {
    /// Text input, per million tokens
    pub text_input_per_mtok: f64,
    /// Image input, per million tokens
    pub image_input_per_mtok: f64,
    /// Text output, per million tokens (`None` when unpublished, billed at the
    /// image output rate)
    pub text_output_per_mtok: Option<f64>,
    /// Image output, per million tokens
    pub image_output_per_mtok: f64,
    /// How output tokens are estimated before a request is sent
    pub output: OutputEstimate,
    /// Whether every input image is processed at high fidelity, whatever the
    /// request asks (the GPT Image 2 line)
    pub always_high_fidelity: bool,
}

const GPT_IMAGE_1_5: GptImagePrice = GptImagePrice {
    text_input_per_mtok: 5.00,
    image_input_per_mtok: 8.00,
    text_output_per_mtok: Some(10.00),
    image_output_per_mtok: 32.00,
    output: OutputEstimate::Table {
        per_image: [[0.009, 0.013, 0.013], [0.034, 0.05, 0.05], [0.133, 0.2, 0.2]],
    },
    always_high_fidelity: false,
};

const GPT_IMAGE_1_MINI: GptImagePrice = GptImagePrice {
    text_input_per_mtok: 2.00,
    image_input_per_mtok: 2.50,
    text_output_per_mtok: None,
    image_output_per_mtok: 8.00,
    output: OutputEstimate::Table {
        per_image: [[0.005, 0.006, 0.006], [0.011, 0.015, 0.015], [0.036, 0.052, 0.052]],
    },
    always_high_fidelity: false,
};

/// Token rates shared by the GPT Image 2 line, which differ only in how many
/// output tokens a quality uses
const fn gpt_image_2_line(grid: [u32; 3], multiplier: [f64; 3]) -> GptImagePrice {
    GptImagePrice {
        text_input_per_mtok: 5.00,
        image_input_per_mtok: 8.00,
        text_output_per_mtok: None,
        image_output_per_mtok: 30.00,
        output: OutputEstimate::Calculator { grid, multiplier },
        always_high_fidelity: true,
    }
}

/// `gpt-image-2`; its calculator reproduces its published per-image table
const GPT_IMAGE_2: GptImagePrice = gpt_image_2_line([16, 48, 96], [1.0, 1.0, 1.0]);

/// The 2.5 Sunburst and Flare models
const GPT_IMAGE_2_5: GptImagePrice = gpt_image_2_line([16, 24, 48], [1.0, 1.0, 1.0]);

/// The 2.6 Sunburst and Flare models, whose low and medium qualities use
/// several times the 2.5 tokens
const GPT_IMAGE_2_6: GptImagePrice = gpt_image_2_line([16, 24, 48], [4.2, 3.3, 1.0]);

/// Every billable image model, for checks against provider shutdowns
#[cfg(test)]
pub const PRICED_MODELS: &[&str] = &[
    "gpt-image-1.5",
    "gpt-image-1-mini",
    "gpt-image-2",
    "gpt-image-2.5-sunburst",
    "gpt-image-2.5-flare",
    "gpt-image-2.6-sunburst",
    "gpt-image-2.6-flare",
];

/// Prices for a bare model id (no `provider/` prefix), if it is billable
pub fn gpt_image_price(model: &str) -> Option<&'static GptImagePrice> {
    match model {
        "gpt-image-1.5" => Some(&GPT_IMAGE_1_5),
        "gpt-image-1-mini" => Some(&GPT_IMAGE_1_MINI),
        "gpt-image-2" => Some(&GPT_IMAGE_2),
        "gpt-image-2.5-sunburst" | "gpt-image-2.5-flare" => Some(&GPT_IMAGE_2_5),
        "gpt-image-2.6-sunburst" | "gpt-image-2.6-flare" => Some(&GPT_IMAGE_2_6),
        _ => None,
    }
}

/// What a request asks for, as far as its price depends on it
#[derive(Debug, Clone, Copy)]
pub struct EstimateInput<'a> {
    /// Requested quality (`low`, `medium`, `high`, `auto`)
    pub quality: Option<&'a str>,
    /// Requested size (`1024x1024`, `1536x1024`, `1024x1536`, `auto`)
    pub size: Option<&'a str>,
    /// Number of images to produce
    pub n: u32,
    /// Input images sent (references plus any mask)
    pub input_images: u32,
    /// Whether `input_fidelity=high` was requested
    pub high_fidelity: bool,
    /// Prompt length in UTF-8 bytes. A token covers at least one byte, so
    /// this bounds the prompt's tokens from above
    pub prompt_bytes: usize,
}

/// `OpenAI`'s output token calculator for the GPT Image 2 line, as published
/// in the image generation guide's "Calculating costs" widget: the quality's
/// grid on the long edge, scaled to the aspect ratio on the short edge
/// (rounding half to even), times the pixel count term, then the quality's
/// multiplier
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::float_cmp)]
fn calculator_tokens(grid: u32, multiplier: f64, (width, height): (u32, u32)) -> u64 {
    let (long, short) = (width.max(height), width.min(height));
    let scaled = f64::from(grid) * f64::from(short) / f64::from(long);
    let floor = scaled.floor();
    let short_tiles = if scaled - floor == 0.5 {
        floor + floor % 2.0
    } else {
        scaled.round()
    };
    let tiles = f64::from(grid) * short_tiles;
    let pixels = f64::from(width) * f64::from(height);
    let tokens = (tiles * (2_000_000.0 + pixels) / 4_000_000.0).ceil();
    (tokens * multiplier).round() as u64
}

impl GptImagePrice {
    /// Output cost of one image at an explicit quality row and size column
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn output_cost(&self, quality: usize, size: usize) -> f64 {
        match self.output {
            OutputEstimate::Table { per_image } => {
                let tokens = LEGACY_OUTPUT_TOKENS[quality][size] as f64;
                per_image[quality][size].max(tokens * self.image_output_per_mtok / PER_MTOK)
            }
            OutputEstimate::Calculator { grid, multiplier } => {
                let tokens = calculator_tokens(grid[quality], multiplier[quality], SIZES[size]);
                let held = (tokens as f64 * CALCULATOR_HEADROOM).ceil();
                held * self.image_output_per_mtok / PER_MTOK
            }
        }
    }

    /// Per-image output cost, at the most expensive option for `auto` or an
    /// unrecognized quality or size, so the estimate never under-reserves
    fn per_image_cost(&self, quality: Option<&str>, size: Option<&str>) -> f64 {
        let qualities: &[usize] = match quality {
            Some("low") => &[0],
            Some("medium") => &[1],
            Some("high") => &[2],
            _ => &[0, 1, 2],
        };
        let sizes: &[usize] = match size {
            Some("1024x1024") => &[0],
            Some("1024x1536") => &[1],
            Some("1536x1024") => &[2],
            _ => &[0, 1, 2],
        };
        qualities
            .iter()
            .flat_map(|&q| sizes.iter().map(move |&s| self.output_cost(q, s)))
            .fold(0.0, f64::max)
    }

    /// Upstream cost upper bound for a request before it is sent
    pub fn estimate_usd(&self, input: &EstimateInput<'_>) -> f64 {
        let output = self.per_image_cost(input.quality, input.size) * f64::from(input.n);

        let per_input_image = ESTIMATED_INPUT_IMAGE_TOKENS
            + if input.high_fidelity || self.always_high_fidelity {
                ESTIMATED_HIGH_FIDELITY_EXTRA_TOKENS
            } else {
                0
            };
        let image_tokens = per_input_image * u64::from(input.input_images);
        let text_tokens = input.prompt_bytes + PROMPT_OVERHEAD_TOKENS;

        #[allow(clippy::cast_precision_loss)]
        let input_cost = (image_tokens as f64)
            .mul_add(self.image_input_per_mtok, text_tokens as f64 * self.text_input_per_mtok)
            / PER_MTOK;

        output + input_cost
    }

    /// Upstream cost of a served request from the token usage `OpenAI`
    /// reports
    ///
    /// Without a modality breakdown every token is billed at the dearer image
    /// rate, and cached input is billed at the full rate, so a charge never
    /// falls below what the provider bills
    #[allow(clippy::cast_precision_loss)]
    pub fn usage_usd(&self, usage: &ImageUsage) -> f64 {
        let input = usage.input_tokens_details.as_ref().map_or_else(
            || usage.input_tokens as f64 * self.image_input_per_mtok,
            |details| {
                (details.image_tokens as f64).mul_add(
                    self.image_input_per_mtok,
                    details.text_tokens as f64 * self.text_input_per_mtok,
                )
            },
        );

        let text_output_rate = self.text_output_per_mtok.unwrap_or(self.image_output_per_mtok);
        let output = usage.output_tokens_details.as_ref().map_or_else(
            || usage.output_tokens as f64 * self.image_output_per_mtok,
            |details| {
                (details.image_tokens as f64).mul_add(
                    self.image_output_per_mtok,
                    details.text_tokens as f64 * text_output_rate,
                )
            },
        );

        (input + output) / PER_MTOK
    }
}

#[cfg(test)]
#[allow(clippy::suboptimal_flops)]
mod tests {
    use super::*;
    use crate::types::{ImageUsage, TokenDetails};

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    const QUALITIES: [&str; 3] = ["low", "medium", "high"];
    const SIZE_NAMES: [&str; 3] = ["1024x1024", "1024x1536", "1536x1024"];

    /// Output tokens a served image is expected to report, by quality and
    /// size (as [`SIZES`]): `OpenAI`'s calculator, worked by hand from the
    /// published widget, raised to any larger usage seen live
    fn reported_output_tokens(model: &str) -> [[u64; 3]; 3] {
        match model {
            "gpt-image-1.5" | "gpt-image-1-mini" => LEGACY_OUTPUT_TOKENS,
            "gpt-image-2" => [[196, 158, 158], [1756, 1372, 1372], [7024, 5488, 5488]],
            "gpt-image-2.5-sunburst" | "gpt-image-2.5-flare" => [[196, 158, 158], [439, 343, 343], [1756, 1372, 1372]],
            // Low 1024x1024 reported 824 on 2026-11-30 (the calculator says 823)
            "gpt-image-2.6-sunburst" | "gpt-image-2.6-flare" => {
                [[824, 664, 664], [1449, 1132, 1132], [1756, 1372, 1372]]
            }
            other => panic!("no reported tokens for {other}"),
        }
    }

    /// The published per-image cost, where a model has one
    fn published_per_image(model: &str) -> Option<[[f64; 3]; 3]> {
        match model {
            "gpt-image-1.5" => Some([[0.009, 0.013, 0.013], [0.034, 0.05, 0.05], [0.133, 0.2, 0.2]]),
            "gpt-image-1-mini" => Some([[0.005, 0.006, 0.006], [0.011, 0.015, 0.015], [0.036, 0.052, 0.052]]),
            "gpt-image-2" => Some([[0.006, 0.005, 0.005], [0.053, 0.041, 0.041], [0.211, 0.165, 0.165]]),
            _ => None,
        }
    }

    /// What a served request settles at: its reported usage billed at the
    /// model's rates, or the published per-image cost when that is dearer
    #[allow(clippy::cast_precision_loss)]
    fn settled_usd(model: &str, quality: usize, size: usize, n: u32, input_image_tokens: u64, text_tokens: u64) -> f64 {
        let price = gpt_image_price(model).unwrap();
        let output_tokens = reported_output_tokens(model)[quality][size] * u64::from(n);
        let usage = ImageUsage {
            input_tokens: input_image_tokens + text_tokens,
            output_tokens,
            total_tokens: input_image_tokens + text_tokens + output_tokens,
            input_tokens_details: Some(TokenDetails {
                image_tokens: input_image_tokens,
                text_tokens,
            }),
            output_tokens_details: Some(TokenDetails {
                image_tokens: output_tokens,
                text_tokens: 0,
            }),
        };
        let by_usage = price.usage_usd(&usage);
        published_per_image(model).map_or(by_usage, |table| {
            let input = by_usage - output_tokens as f64 * price.image_output_per_mtok / PER_MTOK;
            by_usage.max(input + table[quality][size] * f64::from(n))
        })
    }

    #[test]
    fn only_published_gpt_image_models_are_priced() {
        assert!(gpt_image_price("gpt-image-1.5").is_some());
        assert!(gpt_image_price("gpt-image-1-mini").is_some());
        assert!(gpt_image_price("gpt-image-2.6-flare").is_some());
        assert!(gpt_image_price("gpt-image-1").is_none(), "retired");
        assert!(gpt_image_price("openai/gpt-image-1.5").is_none());
        assert!(gpt_image_price("dall-e-3").is_none());
        assert!(gpt_image_price("gpt-image-3").is_none());
    }

    #[test]
    fn no_priced_model_is_retired() {
        for model in PRICED_MODELS {
            assert!(gpt_image_price(model).is_some(), "{model} is listed but unpriced");
            let past = synapse_core::lifecycle::shut_down_before_today(model);
            assert!(
                past.is_none(),
                "{model} was retired on {:?}; remove its price",
                past.map(|s| s.date)
            );
        }
    }

    #[test]
    fn the_calculator_reproduces_the_published_figures() {
        // The widget's default: GPT-Image-2.6, low, 1024x1024
        assert_eq!(calculator_tokens(16, 4.2, (1024, 1024)), 823);
        assert_eq!(calculator_tokens(16, 4.2, (1536, 1024)), 664);
        assert_eq!(calculator_tokens(24, 3.3, (1024, 1536)), 1132);
        assert_eq!(calculator_tokens(48, 1.0, (1024, 1024)), 1756);

        // gpt-image-2's per-image table is its calculator at $30 per million
        let table = published_per_image("gpt-image-2").unwrap();
        for (q, grid) in [16, 48, 96].into_iter().enumerate() {
            for (s, &size) in SIZES.iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let cost = calculator_tokens(grid, 1.0, size) as f64 * 30.0 / PER_MTOK;
                assert!(
                    (cost - table[q][s]).abs() < 0.0005,
                    "{} {}: {cost}",
                    QUALITIES[q],
                    SIZE_NAMES[s]
                );
            }
        }
    }

    // The hold is the only bound on a managed request's spend, so it must
    // cover what the request settles at for every priced model, quality, and
    // size, `auto` and omitted values included. Both pass through the same
    // markup, so comparing upstream costs is enough
    #[test]
    fn the_hold_covers_the_settled_cost_for_every_model_quality_and_size() {
        let qualities = [Some("low"), Some("medium"), Some("high"), Some("auto"), None];
        let sizes = [
            Some("1024x1024"),
            Some("1024x1536"),
            Some("1536x1024"),
            Some("auto"),
            None,
        ];
        let prompt = "a small blue square on white";
        let pick = |value: Option<&str>, names: &[&str; 3]| -> Vec<usize> {
            names
                .iter()
                .position(|name| Some(*name) == value)
                .map_or_else(|| vec![0, 1, 2], |i| vec![i])
        };

        for model in PRICED_MODELS {
            let price = gpt_image_price(model).unwrap();
            for quality in qualities {
                for size in sizes {
                    for (n, input_images) in [(1, 0), (3, 0), (2, 4)] {
                        let held = price.estimate_usd(&EstimateInput {
                            quality,
                            size,
                            n,
                            input_images,
                            high_fidelity: false,
                            prompt_bytes: prompt.len(),
                        });
                        // Input images at the published high-fidelity worst
                        // case, which the GPT Image 2 line always uses
                        let per_image = if price.always_high_fidelity { 452 + 6240 } else { 452 };
                        // The prompt reported 12 text tokens live
                        for q in pick(quality, &QUALITIES) {
                            for s in pick(size, &SIZE_NAMES) {
                                let settled = settled_usd(model, q, s, n, per_image * u64::from(input_images), 12);
                                assert!(
                                    held >= settled,
                                    "{model} {quality:?} {size:?} n={n} images={input_images}: held {held} < settled {settled}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gpt_image_2_6_low_holds_its_live_usage() {
        // gpt-image-2.6-flare at low quality and 1024x1024 reported 824 image
        // output and 12 text input tokens on 2026-11-30, which the old
        // per-image table held at about a quarter of
        let price = gpt_image_price("gpt-image-2.6-flare").unwrap();
        let held = price.estimate_usd(&EstimateInput {
            quality: Some("low"),
            size: Some("1024x1024"),
            n: 1,
            input_images: 0,
            high_fidelity: false,
            prompt_bytes: "a small blue square on white".len(),
        });
        let settled = (824.0 * 30.0 + 12.0 * 5.0) / PER_MTOK;
        assert!(held >= settled);
        // Within the headroom, not a blanket over-reservation
        assert!(held < settled * 1.1, "held {held}");
    }

    #[test]
    fn auto_quality_and_size_reserve_the_most_expensive_option() {
        let input = |quality, size| EstimateInput {
            quality,
            size,
            n: 1,
            input_images: 0,
            high_fidelity: false,
            prompt_bytes: 0,
        };
        for model in PRICED_MODELS {
            let price = gpt_image_price(model).unwrap();
            let auto = price.estimate_usd(&input(Some("auto"), Some("auto")));
            assert!(close(auto, price.estimate_usd(&input(None, None))));
            for quality in QUALITIES {
                for size in SIZE_NAMES {
                    assert!(auto >= price.estimate_usd(&input(Some(quality), Some(size))));
                }
            }
        }
    }

    // Four references at high fidelity: 4 * (452 + 6240) image tokens at $8/M
    // and a 100-byte prompt plus 64 tokens of overhead at $5/M, on top of one
    // medium square image
    #[test]
    fn reference_images_and_prompt_are_estimated_as_input_tokens() {
        let price = gpt_image_price("gpt-image-1.5").unwrap();
        let input = EstimateInput {
            quality: Some("medium"),
            size: Some("1024x1024"),
            n: 1,
            input_images: 4,
            high_fidelity: true,
            prompt_bytes: 100,
        };
        let expected = 0.034 + (4.0 * 6692.0 * 8.0 + 164.0 * 5.0) / PER_MTOK;
        assert!(close(price.estimate_usd(&input), expected));

        let low = EstimateInput {
            high_fidelity: false,
            ..input
        };
        let expected_low = 0.034 + (4.0 * 452.0 * 8.0 + 164.0 * 5.0) / PER_MTOK;
        assert!(close(price.estimate_usd(&low), expected_low));

        // The GPT Image 2 line reads every input at high fidelity
        let line = gpt_image_price("gpt-image-2.6-sunburst").unwrap();
        assert!(close(line.estimate_usd(&low), line.estimate_usd(&input)));
    }

    #[test]
    fn gpt_image_2_usage_is_billed_at_its_token_rates() {
        let price = gpt_image_price("gpt-image-2.6-sunburst").unwrap();
        let usage = ImageUsage {
            input_tokens: 50,
            output_tokens: 4160,
            total_tokens: 4210,
            input_tokens_details: Some(TokenDetails {
                image_tokens: 0,
                text_tokens: 50,
            }),
            output_tokens_details: None,
        };
        let expected = (50.0 * 5.0 + 4160.0 * 30.0) / PER_MTOK;
        assert!(close(price.usage_usd(&usage), expected));
    }

    #[test]
    fn usage_is_billed_per_modality_at_published_token_rates() {
        let price = gpt_image_price("gpt-image-1.5").unwrap();
        let usage = ImageUsage {
            input_tokens: 10_050,
            output_tokens: 1056,
            total_tokens: 11_106,
            input_tokens_details: Some(TokenDetails {
                image_tokens: 10_000,
                text_tokens: 50,
            }),
            output_tokens_details: None,
        };
        let expected = (10_000.0 * 8.0 + 50.0 * 5.0 + 1056.0 * 32.0) / PER_MTOK;
        assert!(close(price.usage_usd(&usage), expected));
    }

    #[test]
    fn usage_without_a_breakdown_is_billed_at_the_image_rate() {
        let price = gpt_image_price("gpt-image-1-mini").unwrap();
        let usage = ImageUsage {
            input_tokens: 1000,
            output_tokens: 272,
            total_tokens: 1272,
            input_tokens_details: None,
            output_tokens_details: Some(TokenDetails {
                image_tokens: 200,
                text_tokens: 72,
            }),
        };
        // Mini publishes no text output rate, so text output bills as image
        let expected = (1000.0 * 2.5 + 272.0 * 8.0) / PER_MTOK;
        assert!(close(price.usage_usd(&usage), expected));
    }
}
