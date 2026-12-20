use serde::Deserialize;

/// Configuration for extracting client IP addresses
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientIpConfig {
    /// Number of trusted proxy hops for X-Forwarded-For
    ///
    /// Count only HTTP proxies that set or append the header. The client is
    /// the entry this many positions from the right of the header, counted
    /// back from the socket peer, and `0` ignores the header and uses the
    /// socket peer. Unset trusts one hop when the socket peer is a private,
    /// loopback, link-local or shared (CGNAT) address, or when there is no
    /// socket peer, and keys a public peer on its own address
    #[serde(default)]
    pub trusted_hops: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::ClientIpConfig;

    #[test]
    fn parses_trusted_hops() {
        let config: ClientIpConfig = toml::from_str("trusted_hops = 2").unwrap();
        assert_eq!(config.trusted_hops, Some(2));
    }

    #[test]
    fn trusted_hops_defaults_to_unset() {
        let config: ClientIpConfig = toml::from_str("").unwrap();
        assert_eq!(config.trusted_hops, None);
    }

    #[test]
    fn rejects_unknown_keys_and_negative_hops() {
        assert!(toml::from_str::<ClientIpConfig>("trusted_proxies = 2").is_err());
        assert!(toml::from_str::<ClientIpConfig>("trusted_hops = -1").is_err());
    }
}
