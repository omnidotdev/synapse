use http::StatusCode;
use synapse_core::{BILLING_UNAVAILABLE_MESSAGE, HttpError};
use thiserror::Error;

/// Errors that can occur during LLM operations
#[derive(Debug, Error)]
pub enum LlmError {
    /// Requested model was not found in any configured provider
    #[error("model not found: {model}")]
    ModelNotFound { model: String },

    /// Named provider does not exist in configuration
    #[error("provider not found: {provider}")]
    ProviderNotFound { provider: String },

    /// Upstream provider returned an error
    #[error("upstream error: {0}")]
    Upstream(String),

    /// Error during streaming response
    #[error("streaming error: {0}")]
    Streaming(String),

    /// Client sent a malformed or invalid request
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Request lacks required authentication credentials
    #[error("authentication required")]
    Unauthorized,

    /// Client has exceeded their rate limit
    #[error("rate limit exceeded")]
    RateLimited {
        /// Seconds until the rate limit resets
        retry_after: u64,
    },

    /// Client has insufficient credits for the estimated request cost
    #[error("insufficient credits: {message}")]
    InsufficientCredits { message: String },

    /// The product includes AI in its tier and this period's fair-use
    /// allowance cannot cover the request. Never charged to the credit wallet
    #[error("the included AI allowance for this period is used up")]
    AllowanceExhausted,

    /// A wallet-billed managed request from an account that is not a paying
    /// customer (a free tier that has never bought credits), refused before
    /// the provider is called whatever its balance of free grants
    #[error("{}", synapse_core::PAYMENT_REQUIRED_MESSAGE)]
    PaymentRequired,

    /// A managed (Omni-key) request named a model the gateway has no price
    /// for. Serving it would bill $0, so it is refused before the provider is
    /// called; the same model stays available with the caller's own key
    #[error("model {model} is not available with managed billing; bring your own provider key to use it")]
    ModelNotPriced { model: String },

    /// A product-scoped key named a model outside its product's policy
    #[error("model {model} is not available for this API key; GET /v1/models lists the models it can use")]
    ModelNotAllowed { model: String },

    /// The managed request's spend could not be reserved because billing is
    /// unreachable, so it was refused before the provider was called
    #[error("billing service unavailable")]
    BillingUnavailable,

    /// Unexpected internal error
    #[error("internal error: {0}")]
    Internal(#[from] anyhow::Error),
}

impl LlmError {
    /// Whether this error should trigger a failover attempt
    ///
    /// Retryable errors indicate a transient provider issue where trying
    /// an equivalent model on another provider may succeed.
    pub const fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Upstream(_)
                | Self::Streaming(_)
                | Self::RateLimited { .. }
                | Self::BillingUnavailable
                | Self::Internal(_)
        )
    }
}

impl HttpError for LlmError {
    fn status_code(&self) -> StatusCode {
        match self {
            Self::ModelNotFound { .. } | Self::ProviderNotFound { .. } => StatusCode::NOT_FOUND,
            Self::Upstream(_) => StatusCode::BAD_GATEWAY,
            Self::Streaming(_) | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Self::BillingUnavailable => StatusCode::SERVICE_UNAVAILABLE,
            Self::InvalidRequest(_) | Self::ModelNotPriced { .. } | Self::ModelNotAllowed { .. } => {
                StatusCode::BAD_REQUEST
            }
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::RateLimited { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::InsufficientCredits { .. } | Self::AllowanceExhausted | Self::PaymentRequired => {
                StatusCode::PAYMENT_REQUIRED
            }
        }
    }

    fn error_type(&self) -> &str {
        match self {
            Self::ModelNotFound { .. } | Self::ProviderNotFound { .. } => "not_found_error",
            Self::Upstream(_) => "upstream_error",
            Self::Streaming(_) => "streaming_error",
            Self::InvalidRequest(_) | Self::ModelNotPriced { .. } | Self::ModelNotAllowed { .. } => {
                "invalid_request_error"
            }
            Self::Unauthorized => "authentication_error",
            Self::RateLimited { .. } => "rate_limit_error",
            Self::InsufficientCredits { .. } => "insufficient_credits_error",
            Self::AllowanceExhausted => "allowance_exhausted_error",
            Self::PaymentRequired => synapse_core::PAYMENT_REQUIRED_ERROR_TYPE,
            Self::BillingUnavailable => "billing_unavailable_error",
            Self::Internal(_) => "internal_error",
        }
    }

    fn client_message(&self) -> String {
        match self {
            Self::BillingUnavailable => BILLING_UNAVAILABLE_MESSAGE.to_owned(),
            Self::Internal(_) => "an internal error occurred".to_owned(),
            // The detail names upstream hosts and URLs, so it stays in the logs
            Self::Upstream(_) => "the model provider could not be reached".to_owned(),
            Self::Streaming(_) => "the response stream was interrupted".to_owned(),
            other => other.to_string(),
        }
    }
}
