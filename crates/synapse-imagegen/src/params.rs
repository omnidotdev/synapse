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
//! Source: the `OpenAI` image generation and edit API references, read
//! 2026-11-30:
//! <https://developers.openai.com/api/reference/resources/images/methods/generate>
//! <https://developers.openai.com/api/reference/resources/images/methods/edit>
//!
//! Per-model support those references document, which this module follows:
//!
//! - `background`, `moderation`, `output_format`, `output_compression`
//!   (with `jpeg` or `webp` only) are GPT Image only, on generations and
//!   edits alike
//! - `style` and `response_format` are legacy DALL-E parameters, unsupported
//!   by GPT Image models
//! - `input_fidelity` is an edit parameter: `high` and `low` on
//!   `gpt-image-1.5`, while "`gpt-image-1-mini` supports only `low`", its
//!   default, so it is never sent to `gpt-image-1-mini`
//! - `partial_images` only shapes a streamed response, and the gateway
//!   serves no streamed images, so it is never sent
//! - `n` (1 to 10) and `user` are accepted by every model, except that
//!   DALL-E 3 generates one image per request
//!
//! GPT Image models always return base64 (`b64_json`). A caller that asks
//! for `response_format: "url"` from one gets the image as a `data:` URL in
//! `url` instead, so the response still has the shape it asked for. A model
//! this module does not know is passed through unchanged

use crate::edit::ImageEditRequest;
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
    check_n(request.n, MAX_N, model)?;
    wire.size = gpt_image_size(request.size.as_deref(), model)?;
    wire.quality = gpt_image_quality(request.quality.as_deref(), model)?;
    // Always base64 upstream, and the parameter itself is refused
    wire.response_format = None;
    let url_from_b64 = gpt_image_url_type(
        request.response_format.as_deref(),
        request.output_format.as_deref(),
        model,
    )?;
    reject_field("style", request.style.as_ref(), model)?;
    check_choice("moderation", request.moderation.as_deref(), model, &["auto", "low"])?;
    gpt_image_output(
        request.background.as_deref(),
        request.output_format.as_deref(),
        request.output_compression.map(u32::from),
        model,
    )?;
    Ok(url_from_b64)
}

/// A GPT Image size: the DALL-E 3 landscape and portrait sizes map to the
/// nearest GPT Image size with the same orientation
fn gpt_image_size(size: Option<&str>, model: &str) -> Result<Option<String>> {
    const SIZES: [&str; 4] = ["auto", "1024x1024", "1536x1024", "1024x1536"];
    match size {
        None => Ok(None),
        Some("1792x1024") => Ok(Some("1536x1024".to_owned())),
        Some("1024x1792") => Ok(Some("1024x1536".to_owned())),
        Some(size) if SIZES.contains(&size) => Ok(Some(size.to_owned())),
        Some(size) => Err(refuse("size", size, model, &SIZES)),
    }
}

/// A GPT Image quality: DALL-E `standard` is `medium` and `hd` is `high`
fn gpt_image_quality(quality: Option<&str>, model: &str) -> Result<Option<String>> {
    const QUALITIES: [&str; 4] = ["auto", "low", "medium", "high"];
    match quality {
        None => Ok(None),
        Some("standard") => Ok(Some("medium".to_owned())),
        Some("hd") => Ok(Some("high".to_owned())),
        Some(quality) if QUALITIES.contains(&quality) => Ok(Some(quality.to_owned())),
        Some(quality) => Err(refuse("quality", quality, model, &QUALITIES)),
    }
}

/// The media type of a URL requested from a GPT Image model, which only
/// returns base64 (`None` when base64 was asked for)
fn gpt_image_url_type(
    response_format: Option<&str>,
    output_format: Option<&str>,
    model: &str,
) -> Result<Option<&'static str>> {
    match response_format {
        None | Some("b64_json") => Ok(None),
        Some("url") => Ok(Some(match output_format {
            Some("jpeg") => "image/jpeg",
            Some("webp") => "image/webp",
            _ => "image/png",
        })),
        Some(format) => Err(refuse("response_format", format, model, &["url", "b64_json"])),
    }
}

/// Check the GPT Image output options
fn gpt_image_output(
    background: Option<&str>,
    output_format: Option<&str>,
    output_compression: Option<u32>,
    model: &str,
) -> Result<()> {
    check_choice("background", background, model, &["auto", "transparent", "opaque"])?;
    check_choice("output_format", output_format, model, &["png", "jpeg", "webp"])?;
    if let Some(compression) = output_compression {
        if compression > 100 {
            return Err(invalid("'output_compression' must be from 0 to 100".to_owned()));
        }
        if !matches!(output_format, Some("jpeg" | "webp")) {
            return Err(invalid(
                "'output_compression' applies only to the jpeg and webp output formats".to_owned(),
            ));
        }
    }
    Ok(())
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

/// A text field of an edit form
fn form_text(request: &ImageEditRequest, name: &str) -> Option<String> {
    request
        .parts
        .iter()
        .find(|part| part.name == name && part.file_name.is_none())
        .and_then(|part| std::str::from_utf8(&part.data).ok())
        .map(|value| value.trim().to_owned())
}

/// Set a text field of an edit form in place (keeping its position), or
/// drop it for `None`
fn set_form_text(request: &mut ImageEditRequest, name: &str, value: Option<&str>) {
    match value {
        Some(value) => {
            for part in request.parts.iter_mut().filter(|part| part.name == name) {
                part.data = axum::body::Bytes::from(value.to_owned());
            }
        }
        None => request.parts.retain(|part| part.name != name),
    }
}

/// Translate an image edit form to what its model accepts, exactly as a
/// generation is (see [`prepare`]), rewriting its text fields in place and
/// keeping the rest of the form byte for byte. Answers the media type of a
/// URL requested from a base64-only model
///
/// # Errors
///
/// Returns `InvalidRequest` for a model that cannot edit images, or a value
/// the model does not accept and that has no equivalent it does
pub fn prepare_edit(request: &mut ImageEditRequest) -> Result<Option<&'static str>> {
    let model = bare(&request.model).to_owned();
    let model = model.as_str();
    let text = |name: &str| form_text(request, name);
    let (size, quality, response_format) = (text("size"), text("quality"), text("response_format"));
    let (style, background, output_format) = (text("style"), text("background"), text("output_format"));
    let (output_compression, moderation, input_fidelity) =
        (text("output_compression"), text("moderation"), text("input_fidelity"));

    let mut url_from_b64 = None;
    let (size, quality, response_format, input_fidelity) = match Family::of(model) {
        Family::GptImage => {
            let size = gpt_image_size(size.as_deref(), model)?;
            let quality = gpt_image_quality(quality.as_deref(), model)?;
            // Always base64 upstream, and the field itself is refused
            url_from_b64 = gpt_image_url_type(response_format.as_deref(), output_format.as_deref(), model)?;
            reject_field("style", style.as_ref(), model)?;
            check_choice("moderation", moderation.as_deref(), model, &["auto", "low"])?;
            let compression = output_compression
                .as_deref()
                .map(|c| {
                    c.parse::<u32>()
                        .map_err(|_| invalid("'output_compression' must be from 0 to 100".to_owned()))
                })
                .transpose()?;
            gpt_image_output(background.as_deref(), output_format.as_deref(), compression, model)?;
            // `gpt-image-1-mini` takes only `low` fidelity, its default
            let input_fidelity = input_fidelity.filter(|_| model != "gpt-image-1-mini");
            (size, quality, None, input_fidelity)
        }
        Family::DallE2 => {
            const SIZES: [&str; 3] = ["256x256", "512x512", "1024x1024"];

            if request.image_count != 1 {
                return Err(invalid(format!("{model} edits exactly one image")));
            }
            let size = match size.as_deref() {
                None | Some("auto") => None,
                Some(size) if SIZES.contains(&size) => Some(size.to_owned()),
                Some(size) => return Err(refuse("size", size, model, &SIZES)),
            };
            // DALL-E 2 has one quality, so a quality choice is not sent
            match quality.as_deref() {
                None | Some("auto" | "standard") => {}
                Some(quality) => return Err(refuse("quality", quality, model, &["standard"])),
            }
            check_choice(
                "response_format",
                response_format.as_deref(),
                model,
                &["url", "b64_json"],
            )?;
            for (field, value) in [
                ("style", &style),
                ("background", &background),
                ("output_format", &output_format),
                ("output_compression", &output_compression),
                ("moderation", &moderation),
                ("input_fidelity", &input_fidelity),
            ] {
                reject_field(field, value.as_ref(), model)?;
            }
            (size, None, response_format, None)
        }
        Family::DallE3 => return Err(invalid(format!("{model} does not support image edits"))),
        Family::Other => return Ok(None),
    };

    set_form_text(request, "size", size.as_deref());
    set_form_text(request, "quality", quality.as_deref());
    set_form_text(request, "response_format", response_format.as_deref());
    set_form_text(request, "input_fidelity", input_fidelity.as_deref());
    // Shapes only a streamed response, which the gateway never serves
    set_form_text(request, "partial_images", None);
    request.size = size;
    request.quality = quality;
    request.response_format = response_format;
    request.input_fidelity = input_fidelity;
    Ok(url_from_b64)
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

    fn edit(fields: &[(&str, &str)], images: usize) -> ImageEditRequest {
        let mut parts: Vec<crate::edit::FormPart> = fields
            .iter()
            .map(|(name, value)| crate::edit::FormPart {
                name: (*name).to_owned(),
                file_name: None,
                content_type: None,
                data: axum::body::Bytes::from((*value).to_owned()),
            })
            .collect();
        parts.extend((0..images).map(|_| crate::edit::FormPart {
            name: "image[]".to_owned(),
            file_name: Some("ref.png".to_owned()),
            content_type: Some("image/png".to_owned()),
            data: axum::body::Bytes::from_static(b"png"),
        }));
        ImageEditRequest::from_parts(parts).unwrap()
    }

    fn texts(request: &ImageEditRequest) -> Vec<(String, String)> {
        request
            .parts
            .iter()
            .filter(|part| part.file_name.is_none())
            .map(|part| (part.name.clone(), String::from_utf8(part.data.to_vec()).unwrap()))
            .collect()
    }

    fn pairs(values: &[(&str, &str)]) -> Vec<(String, String)> {
        values.iter().map(|(n, v)| ((*n).to_owned(), (*v).to_owned())).collect()
    }

    #[test]
    fn a_gpt_image_edit_maps_values_in_place_and_drops_response_format() {
        let mut request = edit(
            &[
                ("model", "openai/gpt-image-1-mini"),
                ("prompt", "p"),
                ("quality", "hd"),
                ("size", "1792x1024"),
                ("response_format", "url"),
                ("background", "opaque"),
            ],
            2,
        );

        let url = prepare_edit(&mut request).unwrap();

        assert_eq!(url, Some("image/png"));
        assert_eq!(
            texts(&request),
            pairs(&[
                ("model", "openai/gpt-image-1-mini"),
                ("prompt", "p"),
                ("quality", "high"),
                ("size", "1536x1024"),
                ("background", "opaque"),
            ])
        );
        assert_eq!(
            (request.quality.as_deref(), request.size.as_deref()),
            (Some("high"), Some("1536x1024"))
        );
        assert_eq!(request.parts.iter().filter(|p| p.file_name.is_some()).count(), 2);
    }

    #[test]
    fn a_gpt_image_edit_refuses_values_with_no_equivalent() {
        for fields in [
            [("size", "256x256")],
            [("quality", "ultra")],
            [("style", "vivid")],
            [("moderation", "high")],
            [("output_compression", "50")],
        ] {
            let mut all = vec![("model", "gpt-image-1"), ("prompt", "p")];
            all.extend(fields);
            assert!(
                matches!(prepare_edit(&mut edit(&all, 1)), Err(ImageGenError::InvalidRequest(_))),
                "{fields:?}"
            );
        }
    }

    #[test]
    fn a_dall_e_2_edit_sends_no_quality_and_takes_one_image() {
        let mut request = edit(
            &[
                ("model", "dall-e-2"),
                ("prompt", "p"),
                ("quality", "standard"),
                ("size", "256x256"),
            ],
            1,
        );
        assert_eq!(prepare_edit(&mut request).unwrap(), None);
        assert_eq!(
            texts(&request),
            pairs(&[("model", "dall-e-2"), ("prompt", "p"), ("size", "256x256")])
        );

        let mut two = edit(&[("model", "dall-e-2"), ("prompt", "p")], 2);
        assert!(prepare_edit(&mut two).is_err());
        let mut fidelity = edit(&[("model", "dall-e-2"), ("prompt", "p"), ("input_fidelity", "high")], 1);
        assert!(prepare_edit(&mut fidelity).is_err());
    }

    #[test]
    fn dall_e_3_cannot_edit_and_an_unknown_model_is_passed_through() {
        assert!(prepare_edit(&mut edit(&[("model", "dall-e-3"), ("prompt", "p")], 1)).is_err());

        let fields = [("model", "other/m"), ("prompt", "p"), ("size", "9x9"), ("quality", "q")];
        let mut request = edit(&fields, 1);
        assert_eq!(prepare_edit(&mut request).unwrap(), None);
        assert_eq!(texts(&request), pairs(&fields));
    }

    #[test]
    fn gpt_image_1_mini_is_never_sent_input_fidelity_or_partial_images() {
        let fields = [
            ("model", "openai/gpt-image-1-mini"),
            ("prompt", "p"),
            ("input_fidelity", "high"),
            ("partial_images", "2"),
            ("moderation", "low"),
        ];
        let mut mini = edit(&fields, 1);
        prepare_edit(&mut mini).unwrap();
        assert_eq!(
            texts(&mini),
            pairs(&[
                ("model", "openai/gpt-image-1-mini"),
                ("prompt", "p"),
                ("moderation", "low")
            ])
        );
        assert_eq!(mini.input_fidelity, None, "priced without the high-fidelity surcharge");

        // `gpt-image-1.5` takes both fidelities
        let mut full = edit(
            &[
                ("model", "gpt-image-1.5"),
                ("prompt", "p"),
                ("input_fidelity", "high"),
                ("partial_images", "1"),
            ],
            1,
        );
        prepare_edit(&mut full).unwrap();
        assert_eq!(
            texts(&full),
            pairs(&[("model", "gpt-image-1.5"), ("prompt", "p"), ("input_fidelity", "high")])
        );
        assert_eq!(full.input_fidelity.as_deref(), Some("high"));
    }
}
