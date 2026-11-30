use serde::{Deserialize, Serialize};

/// Image generation request following `OpenAI` API format
///
/// Only the fields a caller sets are sent upstream, translated for the
/// model first (see `params`): models disagree on which parameters they
/// accept, so no default is filled in for them
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageRequest {
    /// Text description of the desired image
    pub prompt: String,
    /// Model identifier (e.g. "dall-e-3", "gpt-image-1")
    pub model: String,
    /// Number of images to generate
    #[serde(default = "default_n")]
    pub n: u32,
    /// Size of generated images (e.g. "1024x1024")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// Quality of generated images (`low`, `medium`, `high`, `auto` on GPT
    /// Image; `standard` or `hd` on DALL-E 3)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    /// Response format (`url` or `b64_json`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// DALL-E 3 style (`vivid` or `natural`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    /// GPT Image background (`auto`, `transparent`, `opaque`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    /// GPT Image output format (`png`, `jpeg`, `webp`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    /// GPT Image output compression for `jpeg` and `webp` (0 to 100)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u8>,
    /// GPT Image moderation level (`auto` or `low`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moderation: Option<String>,
    /// Unique identifier for the end user (optional)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// Default number of images to generate
const fn default_n() -> u32 {
    1
}

/// Single image entry in the response
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageData {
    /// URL of the generated image (when `response_format` is "url")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Base64-encoded image data (when `response_format` is "`b64_json`")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// Revised prompt used by the model (if applicable)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

/// Image generation response following `OpenAI` API format
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageResponse {
    /// Unix timestamp of when the response was created
    pub created: u64,
    /// Array of generated image results
    pub data: Vec<ImageData>,
    /// Token usage reported by GPT Image models
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ImageUsage>,
}

/// Token usage for a GPT Image request, as reported by `OpenAI`
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ImageUsage {
    /// Input tokens (prompt text and input images)
    #[serde(default)]
    pub input_tokens: u64,
    /// Output tokens
    #[serde(default)]
    pub output_tokens: u64,
    /// Input plus output tokens
    #[serde(default)]
    pub total_tokens: u64,
    /// Input tokens by modality
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<TokenDetails>,
    /// Output tokens by modality
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<TokenDetails>,
}

/// Token counts split by modality
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TokenDetails {
    /// Image tokens
    #[serde(default)]
    pub image_tokens: u64,
    /// Text tokens
    #[serde(default)]
    pub text_tokens: u64,
}
