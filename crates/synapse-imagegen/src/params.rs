//! Per-model image generation parameters
//!
//! `OpenAI`'s image models accept different parameters, and an upstream call
//! with one a model does not take fails outright (a GPT Image model refuses
//! `response_format`, DALL-E 3 refuses `n` above 1). A request is translated
//! to what its model accepts before it is priced or sent: equivalent values
//! are mapped (`hd` quality is `high` on GPT Image, a DALL-E 3 portrait size
//! is the nearest GPT Image portrait size), and a value with no equivalent is
//! refused with a clear 400 instead of an upstream error.
//!
//! Source: the `OpenAI` image generation API reference, read 2026-11-30:
//! <https://developers.openai.com/api/reference/resources/images/methods/generate>
//!
//! GPT Image models always return base64 (`b64_json`). A caller that asks
//! for `response_format: "url"` from one gets the image as a `data:` URL in
//! `url` instead, so the response still has the shape it asked for. A model
//! this module does not know is passed through unchanged

use crate::error::{ImageGenError, Result};
use crate::types::{ImageRequest, ImageResponse};

/// Most images one request produces
const MAX_N: u32 = 10;

/// Model families with distinct parameter sets
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `gpt-image-1`, `gpt-image-1-mini`, `gpt-image-1.5`
    GptImage,
    /// `dall-e-3`
    DallE3,
    /// `dall-e-2`
    DallE2,
    /// Any other model, passed through unchanged
    Other,
}

impl Family {
    /// The family of a bare model id (no `provider/` prefix)
    pub fn of(model: &str) -> Self {
        match model {
            "dall-e-3" => Self::DallE3,
            "dall-e-2" => Self::DallE2,
            m if m.starts_with("gpt-image-") => Self::GptImage,
            _ => Self::Other,
        }
    }
}

/// A generation request translated for its model
#[derive(Debug, Clone)]
pub struct Prepared {
    /// What is priced and sent upstream
    pub request: ImageRequest,
    /// The caller asked a base64-only model for a URL: the image is
    /// returned as a `data:` URL of this media type
    pub url_from_b64: Option<&'static str>,
}

/// Model id without its "provider/" prefix
fn bare(model: &str) -> &str {
    model.split_once('/').map_or(model, |(_, name)| name)
}

fn invalid(message: String) -> ImageGenError {
    ImageGenError::InvalidRequest(message)
}

/// Refuse a value outside `accepted`
fn refuse(field: &str, value: &str, model: &str, accepted: &[&str]) -> ImageGenError {
    invalid(format!(
        "'{field}' '{value}' is not supported by {model}; use one of {}",
        accepted.join(", ")
    ))
}

/// Refuse a field the model does not take at all
fn reject_field<T>(field: &str, value: Option<&T>, model: &str) -> Result<()> {
    if value.is_some() {
        return Err(invalid(format!("'{field}' is not supported by {model}")));
    }
    Ok(())
}

/// Check `n` is within `1..=max`
fn check_n(n: u32, max: u32, model: &str) -> Result<()> {
    if (1..=max).contains(&n) {
        Ok(())
    } else if max == 1 {
        Err(invalid(format!(
            "{model} generates one image per request; 'n' must be 1"
        )))
    } else {
        Err(invalid(format!("'n' must be an integer from 1 to {max}")))
    }
}

/// Translate a generation request to what its model accepts
///
/// # Errors
///
/// Returns `InvalidRequest` for a value the model does not accept and that
/// has no equivalent it does
pub fn prepare(request: &ImageRequest) -> Result<Prepared> {
    let model = bare(&request.model);
    let mut wire = request.clone();
    let url_from_b64 = match Family::of(model) {
        Family::GptImage => gpt_image(request, &mut wire, model)?,
        Family::DallE3 => {
            dall_e_3(request, &mut wire, model)?;
            None
        }
        Family::DallE2 => {
            dall_e_2(request, &mut wire, model)?;
            None
        }
        Family::Other => None,
    };

    Ok(Prepared {
        request: wire,
        url_from_b64,
    })
}

/// GPT Image parameters, answering the media type of a requested URL
fn gpt_image(request: &ImageRequest, wire: &mut ImageRequest, model: &str) -> Result<Option<&'static str>> {
    const SIZES: [&str; 4] = ["auto", "1024x1024", "1536x1024", "1024x1536"];
    const QUALITIES: [&str; 4] = ["auto", "low", "medium", "high"];
    const BACKGROUNDS: [&str; 3] = ["auto", "transparent", "opaque"];
    const FORMATS: [&str; 3] = ["png", "jpeg", "webp"];
    const MODERATIONS: [&str; 2] = ["auto", "low"];

    let mut url_from_b64 = None;

    check_n(request.n, MAX_N, model)?;
    wire.size = match request.size.as_deref() {
        None => None,
        // The DALL-E 3 landscape and portrait sizes, at the nearest
        // GPT Image size with the same orientation
        Some("1792x1024") => Some("1536x1024".to_owned()),
        Some("1024x1792") => Some("1024x1536".to_owned()),
        Some(size) if SIZES.contains(&size) => Some(size.to_owned()),
        Some(size) => return Err(refuse("size", size, model, &SIZES)),
    };
    wire.quality = match request.quality.as_deref() {
        None => None,
        Some("standard") => Some("medium".to_owned()),
        Some("hd") => Some("high".to_owned()),
        Some(quality) if QUALITIES.contains(&quality) => Some(quality.to_owned()),
        Some(quality) => return Err(refuse("quality", quality, model, &QUALITIES)),
    };
    // Always base64 upstream, and the parameter itself is refused
    wire.response_format = None;
    match request.response_format.as_deref() {
        None | Some("b64_json") => {}
        Some("url") => {
            url_from_b64 = Some(match request.output_format.as_deref() {
                Some("jpeg") => "image/jpeg",
                Some("webp") => "image/webp",
                _ => "image/png",
            });
        }
        Some(format) => return Err(refuse("response_format", format, model, &["url", "b64_json"])),
    }
    reject_field("style", request.style.as_ref(), model)?;
    check_choice("background", request.background.as_deref(), model, &BACKGROUNDS)?;
    check_choice("output_format", request.output_format.as_deref(), model, &FORMATS)?;
    check_choice("moderation", request.moderation.as_deref(), model, &MODERATIONS)?;
    if let Some(compression) = request.output_compression {
        if compression > 100 {
            return Err(invalid("'output_compression' must be from 0 to 100".to_owned()));
        }
        if !matches!(request.output_format.as_deref(), Some("jpeg" | "webp")) {
            return Err(invalid(
                "'output_compression' applies only to the jpeg and webp output formats".to_owned(),
            ));
        }
    }
    Ok(url_from_b64)
}

/// DALL-E 3 parameters
fn dall_e_3(request: &ImageRequest, wire: &mut ImageRequest, model: &str) -> Result<()> {
    const SIZES: [&str; 3] = ["1024x1024", "1792x1024", "1024x1792"];
    const QUALITIES: [&str; 2] = ["standard", "hd"];
    const STYLES: [&str; 2] = ["vivid", "natural"];

    check_n(request.n, 1, model)?;
    wire.size = match request.size.as_deref() {
        None | Some("auto") => None,
        Some("1536x1024") => Some("1792x1024".to_owned()),
        Some("1024x1536") => Some("1024x1792".to_owned()),
        Some(size) if SIZES.contains(&size) => Some(size.to_owned()),
        Some(size) => return Err(refuse("size", size, model, &SIZES)),
    };
    wire.quality = match request.quality.as_deref() {
        None | Some("auto") => None,
        Some("low" | "medium") => Some("standard".to_owned()),
        Some("high") => Some("hd".to_owned()),
        Some(quality) if QUALITIES.contains(&quality) => Some(quality.to_owned()),
        Some(quality) => return Err(refuse("quality", quality, model, &QUALITIES)),
    };
    check_choice(
        "response_format",
        request.response_format.as_deref(),
        model,
        &["url", "b64_json"],
    )?;
    check_choice("style", request.style.as_deref(), model, &STYLES)?;
    reject_gpt_image_fields(request, model)?;
    Ok(())
}

/// DALL-E 2 parameters
fn dall_e_2(request: &ImageRequest, wire: &mut ImageRequest, model: &str) -> Result<()> {
    const SIZES: [&str; 3] = ["256x256", "512x512", "1024x1024"];

    check_n(request.n, MAX_N, model)?;
    wire.size = match request.size.as_deref() {
        None | Some("auto") => None,
        Some(size) if SIZES.contains(&size) => Some(size.to_owned()),
        Some(size) => return Err(refuse("size", size, model, &SIZES)),
    };
    // DALL-E 2 has one quality, so a quality choice is not sent
    wire.quality = match request.quality.as_deref() {
        None | Some("auto" | "standard") => None,
        Some(quality) => return Err(refuse("quality", quality, model, &["standard"])),
    };
    check_choice(
        "response_format",
        request.response_format.as_deref(),
        model,
        &["url", "b64_json"],
    )?;
    reject_field("style", request.style.as_ref(), model)?;
    reject_gpt_image_fields(request, model)?;
    Ok(())
}

/// Check an optional field against its accepted values
fn check_choice(field: &str, value: Option<&str>, model: &str, accepted: &[&str]) -> Result<()> {
    match value {
        Some(value) if !accepted.contains(&value) => Err(refuse(field, value, model, accepted)),
        _ => Ok(()),
    }
}

/// Refuse the parameters only GPT Image models take
fn reject_gpt_image_fields(request: &ImageRequest, model: &str) -> Result<()> {
    reject_field("background", request.background.as_ref(), model)?;
    reject_field("output_format", request.output_format.as_ref(), model)?;
    reject_field("output_compression", request.output_compression.as_ref(), model)?;
    reject_field("moderation", request.moderation.as_ref(), model)
}

/// Give a response the shape its caller asked for: a base64 image as a
/// `data:` URL in `url` when a URL was requested from a base64-only model
pub fn shape_response(mut response: ImageResponse, url_from_b64: Option<&str>) -> ImageResponse {
    if let Some(media_type) = url_from_b64 {
        for image in &mut response.data {
            if image.url.is_none()
                && let Some(b64) = image.b64_json.take()
            {
                image.url = Some(format!("data:{media_type};base64,{b64}"));
            }
        }
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ImageData;

    fn request(value: serde_json::Value) -> ImageRequest {
        serde_json::from_value(value).unwrap()
    }

    fn wire(value: serde_json::Value) -> serde_json::Value {
        serde_json::to_value(prepare(&request(value)).unwrap().request).unwrap()
    }

    fn refused(value: serde_json::Value) -> String {
        match prepare(&request(value)) {
            Err(ImageGenError::InvalidRequest(message)) => message,
            other => panic!("expected a 400, got {other:?}"),
        }
    }

    #[test]
    fn a_bare_gpt_image_request_sends_only_what_was_asked() {
        assert_eq!(
            wire(serde_json::json!({ "model": "openai/gpt-image-1-mini", "prompt": "a fox" })),
            serde_json::json!({ "model": "openai/gpt-image-1-mini", "prompt": "a fox", "n": 1 })
        );
    }

    #[test]
    fn gpt_image_never_sends_response_format_and_maps_dall_e_values() {
        let prepared = prepare(&request(serde_json::json!({
            "model": "gpt-image-1", "prompt": "p", "size": "1792x1024", "quality": "hd", "response_format": "url"
        })))
        .unwrap();

        assert_eq!(prepared.request.response_format, None);
        assert_eq!(prepared.request.size.as_deref(), Some("1536x1024"));
        assert_eq!(prepared.request.quality.as_deref(), Some("high"));
        assert_eq!(prepared.url_from_b64, Some("image/png"));

        let b64 = prepare(&request(serde_json::json!({
            "model": "gpt-image-1.5", "prompt": "p", "quality": "standard", "response_format": "b64_json"
        })))
        .unwrap();
        assert_eq!(b64.request.quality.as_deref(), Some("medium"));
        assert_eq!(b64.url_from_b64, None);
    }

    #[test]
    fn gpt_image_refuses_values_with_no_equivalent() {
        assert!(
            refused(serde_json::json!({ "model": "gpt-image-1", "prompt": "p", "size": "256x256" })).contains("size")
        );
        assert!(
            refused(serde_json::json!({ "model": "gpt-image-1", "prompt": "p", "style": "vivid" })).contains("style")
        );
        assert!(refused(serde_json::json!({ "model": "gpt-image-1", "prompt": "p", "n": 11 })).contains("'n'"));
        assert!(
            refused(serde_json::json!({ "model": "gpt-image-1", "prompt": "p", "output_compression": 50 }))
                .contains("jpeg")
        );
    }

    #[test]
    fn dall_e_3_maps_gpt_image_values_and_keeps_its_own() {
        assert_eq!(
            wire(serde_json::json!({
                "model": "dall-e-3", "prompt": "p", "size": "1024x1536", "quality": "high",
                "response_format": "b64_json", "style": "natural"
            })),
            serde_json::json!({
                "model": "dall-e-3", "prompt": "p", "n": 1, "size": "1024x1792", "quality": "hd",
                "response_format": "b64_json", "style": "natural"
            })
        );
    }

    #[test]
    fn dall_e_3_refuses_more_than_one_image_and_gpt_image_parameters() {
        assert!(refused(serde_json::json!({ "model": "dall-e-3", "prompt": "p", "n": 2 })).contains("one image"));
        assert!(
            refused(serde_json::json!({ "model": "dall-e-3", "prompt": "p", "background": "transparent" }))
                .contains("background")
        );
    }

    #[test]
    fn dall_e_2_sends_no_quality_and_checks_its_sizes() {
        assert_eq!(
            wire(serde_json::json!({ "model": "dall-e-2", "prompt": "p", "size": "256x256", "quality": "standard" })),
            serde_json::json!({ "model": "dall-e-2", "prompt": "p", "n": 1, "size": "256x256" })
        );
        assert!(
            refused(serde_json::json!({ "model": "dall-e-2", "prompt": "p", "size": "1792x1024" })).contains("size")
        );
    }

    #[test]
    fn an_unknown_model_is_passed_through() {
        let value = serde_json::json!({
            "model": "other/model", "prompt": "p", "n": 3, "size": "9x9", "response_format": "url"
        });
        assert_eq!(wire(value.clone()), value);
    }

    #[test]
    fn a_url_requested_from_a_base64_model_is_returned_as_a_data_url() {
        let response = ImageResponse {
            created: 1,
            data: vec![ImageData {
                url: None,
                b64_json: Some("AAAA".to_owned()),
                revised_prompt: None,
            }],
            usage: None,
        };

        let shaped = shape_response(response.clone(), Some("image/webp"));
        assert_eq!(shaped.data[0].url.as_deref(), Some("data:image/webp;base64,AAAA"));
        assert_eq!(shaped.data[0].b64_json, None);

        let untouched = shape_response(response, None);
        assert_eq!(untouched.data[0].b64_json.as_deref(), Some("AAAA"));
    }
}
