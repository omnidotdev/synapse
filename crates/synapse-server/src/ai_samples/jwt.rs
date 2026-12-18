//! Verification of the end user's Gatekeeper JWT against its JWKS
//!
//! Supports `EdDSA` (Ed25519, what Gatekeeper signs with), `RS256`, and
//! `ES256`. The audience is not checked: tokens are minted for each
//! product's own resource, and the token is only ever used here to learn
//! the user's consent, which is then confirmed live at the userinfo endpoint

use aws_lc_rs::signature::{self, RsaPublicKeyComponents, UnparsedPublicKey};
use base64::Engine;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use serde::Deserialize;
use serde_json::{Map, Value};

/// Clock skew tolerated on `exp` and `nbf`, in seconds
const LEEWAY_SECS: u64 = 30;

/// Base64url, with or without padding
const B64URL: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::URL_SAFE,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// Why a JWT was refused
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum JwtError {
    #[error("token is malformed")]
    Malformed,
    #[error("token algorithm is not supported")]
    UnsupportedAlgorithm,
    #[error("no signing key matches the token")]
    UnknownKey,
    #[error("token signature is invalid")]
    BadSignature,
    #[error("token issuer does not match")]
    WrongIssuer,
    #[error("token is expired")]
    Expired,
    #[error("token is not yet valid")]
    NotYetValid,
    #[error("token has no subject")]
    MissingSubject,
}

/// One key of a JSON Web Key Set
#[derive(Debug, Clone, Deserialize)]
pub struct Jwk {
    pub kty: String,
    #[serde(default)]
    pub kid: Option<String>,
    #[serde(default)]
    pub crv: Option<String>,
    #[serde(default)]
    pub x: Option<String>,
    #[serde(default)]
    pub y: Option<String>,
    #[serde(default)]
    pub n: Option<String>,
    #[serde(default)]
    pub e: Option<String>,
}

/// A JSON Web Key Set
#[derive(Debug, Clone, Deserialize)]
pub struct JwkSet {
    pub keys: Vec<Jwk>,
}

/// Signing algorithms accepted
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Algorithm {
    EdDsa,
    Rs256,
    Es256,
}

#[derive(Deserialize)]
struct Header {
    alg: String,
    #[serde(default)]
    kid: Option<String>,
}

/// The claims of a verified token
#[derive(Debug, Clone)]
pub struct VerifiedToken {
    pub sub: String,
    pub exp: u64,
    pub claims: Map<String, Value>,
}

/// Whether a token has the three-segment shape of a JWS
pub fn is_jwt(token: &str) -> bool {
    let mut parts = token.split('.');
    let shaped = (0..3).all(|_| {
        parts.next().is_some_and(|p| {
            !p.is_empty()
                && p.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'=')
        })
    });
    shaped && parts.next().is_none()
}

/// The token's claims WITHOUT verifying it, for a pre-check that can only
/// ever skip capture, never allow it
pub fn unverified_claims(token: &str) -> Option<Map<String, Value>> {
    if !is_jwt(token) {
        return None;
    }
    let payload = token.split('.').nth(1)?;
    decode_json(payload).ok()
}

/// Verify a token's signature against `keys`, then its issuer and validity
/// window at `now` (Unix seconds)
pub fn verify(token: &str, keys: &[Jwk], issuer: &str, now: u64) -> Result<VerifiedToken, JwtError> {
    if !is_jwt(token) {
        return Err(JwtError::Malformed);
    }
    let mut parts = token.split('.');
    let (Some(header_b64), Some(payload_b64), Some(signature_b64)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(JwtError::Malformed);
    };

    let header: Header = decode_json(header_b64)?;
    let algorithm = match header.alg.as_str() {
        "EdDSA" | "Ed25519" => Algorithm::EdDsa,
        "RS256" => Algorithm::Rs256,
        "ES256" => Algorithm::Es256,
        _ => return Err(JwtError::UnsupportedAlgorithm),
    };
    let signature = B64URL.decode(signature_b64).map_err(|_| JwtError::Malformed)?;
    let message_len = header_b64.len() + 1 + payload_b64.len();
    let message = &token.as_bytes()[..message_len];

    let mut candidates = keys
        .iter()
        .filter(|key| header.kid.is_none() || key.kid == header.kid)
        .filter(|key| key_matches(key, algorithm))
        .peekable();
    if candidates.peek().is_none() {
        return Err(JwtError::UnknownKey);
    }
    if !candidates.any(|key| verify_with(key, algorithm, message, &signature)) {
        return Err(JwtError::BadSignature);
    }

    let claims: Map<String, Value> = decode_json(payload_b64)?;
    if claims.get("iss").and_then(Value::as_str) != Some(issuer) {
        return Err(JwtError::WrongIssuer);
    }
    let exp = claims.get("exp").and_then(Value::as_u64).ok_or(JwtError::Expired)?;
    if exp.saturating_add(LEEWAY_SECS) <= now {
        return Err(JwtError::Expired);
    }
    if let Some(nbf) = claims.get("nbf").and_then(Value::as_u64)
        && nbf > now.saturating_add(LEEWAY_SECS)
    {
        return Err(JwtError::NotYetValid);
    }
    let sub = claims
        .get("sub")
        .and_then(Value::as_str)
        .filter(|sub| !sub.is_empty())
        .ok_or(JwtError::MissingSubject)?
        .to_owned();

    Ok(VerifiedToken { sub, exp, claims })
}

fn key_matches(key: &Jwk, algorithm: Algorithm) -> bool {
    match algorithm {
        Algorithm::EdDsa => key.kty == "OKP" && key.crv.as_deref() == Some("Ed25519"),
        Algorithm::Rs256 => key.kty == "RSA",
        Algorithm::Es256 => key.kty == "EC" && key.crv.as_deref() == Some("P-256"),
    }
}

fn verify_with(key: &Jwk, algorithm: Algorithm, message: &[u8], sig: &[u8]) -> bool {
    let decode = |field: Option<&String>| field.and_then(|v| B64URL.decode(v).ok());
    match algorithm {
        Algorithm::EdDsa => decode(key.x.as_ref()).is_some_and(|x| {
            UnparsedPublicKey::new(&signature::ED25519, x)
                .verify(message, sig)
                .is_ok()
        }),
        Algorithm::Rs256 => match (decode(key.n.as_ref()), decode(key.e.as_ref())) {
            (Some(n), Some(e)) => RsaPublicKeyComponents { n, e }
                .verify(&signature::RSA_PKCS1_2048_8192_SHA256, message, sig)
                .is_ok(),
            _ => false,
        },
        Algorithm::Es256 => match (decode(key.x.as_ref()), decode(key.y.as_ref())) {
            (Some(x), Some(y)) if x.len() == 32 && y.len() == 32 => {
                let mut point = Vec::with_capacity(65);
                point.push(0x04);
                point.extend_from_slice(&x);
                point.extend_from_slice(&y);
                UnparsedPublicKey::new(&signature::ECDSA_P256_SHA256_FIXED, point)
                    .verify(message, sig)
                    .is_ok()
            }
            _ => false,
        },
    }
}

fn decode_json<T: serde::de::DeserializeOwned>(segment: &str) -> Result<T, JwtError> {
    let bytes = B64URL.decode(segment).map_err(|_| JwtError::Malformed)?;
    serde_json::from_slice(&bytes).map_err(|_| JwtError::Malformed)
}

#[cfg(test)]
pub mod test_support {
    //! Ed25519 keys and tokens for tests

    use aws_lc_rs::rand::SystemRandom;
    use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};
    use base64::Engine;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;

    /// An Ed25519 signing key with its JWK
    pub struct TestKey {
        pair: Ed25519KeyPair,
        pub kid: String,
    }

    impl TestKey {
        pub fn generate(kid: &str) -> Self {
            let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
            Self {
                pair: Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap(),
                kid: kid.to_owned(),
            }
        }

        pub fn jwk(&self) -> serde_json::Value {
            serde_json::json!({
                "kty": "OKP",
                "crv": "Ed25519",
                "alg": "EdDSA",
                "kid": self.kid,
                "x": URL_SAFE_NO_PAD.encode(self.pair.public_key().as_ref()),
            })
        }

        pub fn jwks(&self) -> serde_json::Value {
            serde_json::json!({ "keys": [self.jwk()] })
        }

        pub fn sign(&self, claims: &serde_json::Value) -> String {
            let header = serde_json::json!({ "alg": "EdDSA", "typ": "JWT", "kid": self.kid });
            let header = URL_SAFE_NO_PAD.encode(header.to_string());
            let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
            let message = format!("{header}.{payload}");
            let sig = self.pair.sign(message.as_bytes());
            format!("{message}.{}", URL_SAFE_NO_PAD.encode(sig.as_ref()))
        }
    }

    pub fn now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::test_support::{TestKey, now};
    use super::*;

    const ISSUER: &str = "https://identity.omni.dev";

    fn keys(key: &TestKey) -> Vec<Jwk> {
        serde_json::from_value::<JwkSet>(key.jwks()).unwrap().keys
    }

    #[test]
    fn a_valid_token_verifies() {
        let key = TestKey::generate("k1");
        let token = key.sign(&json!({ "iss": ISSUER, "sub": "usr_1", "exp": now() + 300, "aud": "facet" }));
        let verified = verify(&token, &keys(&key), ISSUER, now()).unwrap();
        assert_eq!(verified.sub, "usr_1");
        assert_eq!(verified.claims["aud"], "facet");
    }

    #[test]
    fn a_token_signed_by_another_key_is_refused() {
        let key = TestKey::generate("k1");
        let forger = TestKey::generate("k1");
        let token = forger.sign(&json!({ "iss": ISSUER, "sub": "usr_1", "exp": now() + 300 }));
        assert_eq!(
            verify(&token, &keys(&key), ISSUER, now()).unwrap_err(),
            JwtError::BadSignature
        );
    }

    #[test]
    fn a_tampered_payload_is_refused() {
        let key = TestKey::generate("k1");
        let token = key.sign(&json!({ "iss": ISSUER, "sub": "usr_1", "exp": now() + 300 }));
        let mut parts: Vec<&str> = token.split('.').collect();
        let forged = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(json!({ "iss": ISSUER, "sub": "usr_2", "exp": now() + 300 }).to_string());
        parts[1] = &forged;
        assert_eq!(
            verify(&parts.join("."), &keys(&key), ISSUER, now()).unwrap_err(),
            JwtError::BadSignature
        );
    }

    #[test]
    fn issuer_expiry_and_algorithm_are_checked() {
        let key = TestKey::generate("k1");
        let wrong_issuer = key.sign(&json!({ "iss": "https://evil.test", "sub": "u", "exp": now() + 300 }));
        assert_eq!(
            verify(&wrong_issuer, &keys(&key), ISSUER, now()).unwrap_err(),
            JwtError::WrongIssuer
        );

        let expired = key.sign(&json!({ "iss": ISSUER, "sub": "u", "exp": now() - 600 }));
        assert_eq!(
            verify(&expired, &keys(&key), ISSUER, now()).unwrap_err(),
            JwtError::Expired
        );

        let none_alg = format!(
            "{}.{}.sig",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(r#"{"alg":"none"}"#),
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .encode(json!({ "iss": ISSUER, "sub": "u", "exp": now() + 300 }).to_string())
        );
        assert_eq!(
            verify(&none_alg, &keys(&key), ISSUER, now()).unwrap_err(),
            JwtError::UnsupportedAlgorithm
        );
    }

    #[test]
    fn an_unknown_key_id_is_reported() {
        let key = TestKey::generate("k1");
        let other = TestKey::generate("k2");
        let token = other.sign(&json!({ "iss": ISSUER, "sub": "u", "exp": now() + 300 }));
        assert_eq!(
            verify(&token, &keys(&key), ISSUER, now()).unwrap_err(),
            JwtError::UnknownKey
        );
    }

    #[test]
    fn jwt_shape_is_detected() {
        assert!(is_jwt("a.b.c"));
        assert!(!is_jwt("opaque_token_value"));
        assert!(!is_jwt("a.b"));
        assert!(!is_jwt("a.b.c.d.e"));
        assert!(!is_jwt("a..c"));
    }
}
