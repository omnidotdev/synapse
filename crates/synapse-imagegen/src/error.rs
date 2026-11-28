use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Serialize;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, ImageGenError>;

/// Image generation service errors with appropriate HTTP status codes
#[derive(Debug, Error)]
pub enum ImageGenError {
    /// Invalid request parameters
    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    /// Request body exceeds the endpoint's size limit
    #[error("Request too large: {0}")]
    PayloadTooLarge(String),

    /// Authentication failed (missing or invalid API key)
    #[error("Authentication failed: {0}")]
    AuthenticationFailed(String),

    /// Provider not found in configuration
    #[error("Provider '{0}' not found")]
    ProviderNotFound(String),

    /// Provider API returned an error
    #[error("Provider API error ({status}): {message}")]
    ProviderApiError { status: u16, message: String },

    /// Network or connection error
    #[error("Connection error: {0}")]
    ConnectionError(String),

    /// Configuration error
    #[error("Configuration error: {0}")]
    ConfigError(String),

    /// Billing service is unavailable and fail-closed mode is configured
    #[error("billing service unavailable")]
    BillingUnavailable,

    /// The credit wallet cannot cover the request's estimated cost
    #[error("insufficient credits: {0}")]
    InsufficientCredits(String),

    /// A managed request named a model with no billable price, so serving it
    /// on Omni's key would bill nothing
    #[error("model '{model}' is not available with managed billing")]
    ModelNotPriced { model: String },

    /// The product includes AI in its tier and this period's fair-use
    /// allowance cannot cover the request. Never charged to the credit wallet
    #[error("the included AI allowance for this period is used up")]
    AllowanceExhausted,

    /// A wallet-billed managed request from an account that is not a paying
    /// customer (a free tier that has never bought credits), refused before
    /// the provider is called whatever its balance of free grants
    #[error("{}", synapse_core::PAYMENT_REQUIRED_MESSAGE)]
    PaymentRequired,

    /// Internal server error
    /// If Some(message), it came from a provider and can be shown
    /// If None, it's an internal error and should not leak details
    #[error("Internal server error")]
    InternalError(Option<String>),
}

impl ImageGenError {
    /// Get the appropriate HTTP status code for this error
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::InvalidRequest(_) | Self::ModelNotPriced { .. } => StatusCode::BAD_REQUEST,
            Self::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::AuthenticationFailed(_) => StatusCode::UNAUTHORIZED,
            Self::ProviderNotFound(_) => StatusCode::NOT_FOUND,
            Self::ConnectionError(_) => StatusCode::BAD_GATEWAY,
            Self::ProviderApiError { status, .. } => match *status {
                400 => StatusCode::BAD_REQUEST,
                401 => StatusCode::UNAUTHORIZED,
                403 => StatusCode::FORBIDDEN,
                429 => StatusCode::TOO_MANY_REQUESTS,
                _ => StatusCode::BAD_GATEWAY,
            },
            Self::BillingUnavailable => StatusCode::SERVICE_UNAVAILABLE,
            Self::InsufficientCredits(_) | Self::AllowanceExhausted | Self::PaymentRequired => {
                StatusCode::PAYMENT_REQUIRED
            }
            Self::ConfigError(_) | Self::InternalError(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// Get the error type string for the response
    pub fn error_type(&self) -> &str {
        match self {
            Self::InvalidRequest(_) | Self::ModelNotPriced { .. } | Self::PayloadTooLarge(_) => "invalid_request_error",
            Self::InsufficientCredits(_) => "insufficient_credits_error",
            Self::AuthenticationFailed(_) => "authentication_error",
            Self::ProviderNotFound(_) => "not_found_error",
            Self::ConnectionError(_) | Self::ProviderApiError { .. } => "api_error",
            Self::BillingUnavailable => "billing_unavailable_error",
            Self::AllowanceExhausted => "allowance_exhausted_error",
            Self::PaymentRequired => synapse_core::PAYMENT_REQUIRED_ERROR_TYPE,
            Self::ConfigError(_) | Self::InternalError(_) => "internal_error",
        }
    }

    /// Message that is safe to expose to API consumers
    pub fn client_message(&self) -> String {
        match self {
            Self::BillingUnavailable => synapse_core::BILLING_UNAVAILABLE_MESSAGE.to_string(),
            Self::InternalError(Some(provider_msg)) => provider_msg.clone(),
            Self::InternalError(None) => "Internal server error".to_string(),
            _ => self.to_string(),
        }
    }
}

/// Error response format compatible with `OpenAI` API
#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: ErrorDetails,
}

#[derive(Debug, Serialize)]
struct ErrorDetails {
    message: String,
    r#type: String,
    code: u16,
}

impl IntoResponse for ImageGenError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let message = self.client_message();

        let error_response = ErrorResponse {
            error: ErrorDetails {
                message,
                r#type: self.error_type().to_string(),
                code: status.as_u16(),
            },
        };

        (status, Json(error_response)).into_response()
    }
}
