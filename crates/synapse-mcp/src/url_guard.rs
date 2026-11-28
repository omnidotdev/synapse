//! Refusal of tool arguments that point a fetching server at internal
//! addresses (server-side request forgery)
//!
//! Every string in a call's arguments that looks like a URL is checked: its
//! scheme must be HTTP(S), its host must not be a cluster or local name, and
//! every address it resolves to must be public

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use crate::error::McpError;

/// Host suffixes that only resolve inside the cluster or the host
const INTERNAL_SUFFIXES: &[&str] = &[".svc", ".cluster.local", ".internal", ".local", ".localhost"];

/// Check every URL in a tool call's arguments
///
/// # Errors
///
/// Returns [`McpError::BlockedUrl`] for the first URL that is not public
pub async fn check_arguments(
    tool: &str,
    arguments: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<(), McpError> {
    let mut urls = Vec::new();
    if let Some(arguments) = arguments {
        for value in arguments.values() {
            collect_urls(value, &mut urls);
        }
    }
    for url in urls {
        if !is_public_url(&url).await {
            tracing::warn!(tool, "refused a tool call naming a non-public URL");
            return Err(McpError::BlockedUrl { tool: tool.to_owned() });
        }
    }
    Ok(())
}

fn collect_urls(value: &serde_json::Value, urls: &mut Vec<String>) {
    match value {
        serde_json::Value::String(s) if s.contains("://") => urls.push(s.trim().to_owned()),
        serde_json::Value::Array(items) => items.iter().for_each(|v| collect_urls(v, urls)),
        serde_json::Value::Object(map) => map.values().for_each(|v| collect_urls(v, urls)),
        _ => {}
    }
}

/// Whether a URL is HTTP(S) to a host that resolves only to public addresses
async fn is_public_url(raw: &str) -> bool {
    let Ok(url) = url::Url::parse(raw) else {
        return false;
    };
    if !matches!(url.scheme(), "http" | "https") {
        return false;
    }
    let port = url.port_or_known_default().unwrap_or(80);
    match url.host() {
        Some(url::Host::Ipv4(ip)) => is_public_ip(IpAddr::V4(ip)),
        Some(url::Host::Ipv6(ip)) => is_public_ip(IpAddr::V6(ip)),
        Some(url::Host::Domain(name)) => {
            let name = name.trim_end_matches('.').to_ascii_lowercase();
            if name == "localhost" || !name.contains('.') || INTERNAL_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                return false;
            }
            tokio::net::lookup_host((name.as_str(), port)).await.is_ok_and(|addrs| {
                let addrs: Vec<_> = addrs.collect();
                !addrs.is_empty() && addrs.iter().all(|addr| is_public_ip(addr.ip()))
            })
        }
        None => false,
    }
}

/// Whether an address is reachable on the public internet
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => is_public_v4(ip),
        IpAddr::V6(ip) => ip.to_ipv4_mapped().map_or_else(|| is_public_v6(ip), is_public_v4),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    !(ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_documentation()
        || a == 0
        // Carrier-grade NAT, often a cluster's pod or service range
        || (a == 100 && (64..128).contains(&b))
        // Benchmarking and reserved ranges
        || (a == 198 && (b == 18 || b == 19))
        || a >= 240)
}

const fn is_public_v6(ip: Ipv6Addr) -> bool {
    let first = ip.segments()[0];
    !(ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        // Unique local (fc00::/7), which includes cloud metadata at fd00:ec2::254
        || (first & 0xfe00) == 0xfc00
        // Link-local (fe80::/10)
        || (first & 0xffc0) == 0xfe80
        // Documentation (2001:db8::/32)
        || (first == 0x2001 && ip.segments()[1] == 0x0db8))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(url: &str) -> serde_json::Map<String, serde_json::Value> {
        serde_json::json!({ "url": url, "max_length": 5000 })
            .as_object()
            .cloned()
            .unwrap()
    }

    #[tokio::test]
    async fn internal_addresses_are_refused() {
        for url in [
            "http://127.0.0.1/",
            "http://localhost:3000/health",
            "http://10.0.0.5/",
            "http://172.20.1.1/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://0.0.0.0/",
            "http://[::1]/",
            "http://[fd00:ec2::254]/",
            "http://[fe80::1]/",
            "http://[::ffff:10.0.0.1]/",
            "http://synapse-api.fractal-synapse.svc/",
            "http://valkey.default.svc.cluster.local:6379/",
            "http://metadata.google.internal/",
            "http://intranet/",
            "file:///etc/passwd",
            "gopher://example.com/",
        ] {
            assert!(
                check_arguments("fetch__fetch", Some(&args(url))).await.is_err(),
                "{url} must be refused"
            );
        }
    }

    #[tokio::test]
    async fn a_url_nested_in_the_arguments_is_checked() {
        let nested = serde_json::json!({ "requests": [{ "target": "http://10.1.2.3/" }] })
            .as_object()
            .cloned()
            .unwrap();

        assert!(check_arguments("fetch__fetch", Some(&nested)).await.is_err());
    }

    #[tokio::test]
    async fn arguments_without_urls_pass() {
        let plain = serde_json::json!({ "query": "rust async", "count": 5 })
            .as_object()
            .cloned()
            .unwrap();

        assert!(check_arguments("brave__search", Some(&plain)).await.is_ok());
        assert!(check_arguments("brave__search", None).await.is_ok());
    }

    #[test]
    fn public_addresses_are_public() {
        assert!(is_public_ip("93.184.216.34".parse().unwrap()));
        assert!(is_public_ip("2606:4700::1111".parse().unwrap()));
        assert!(!is_public_ip("10.0.0.1".parse().unwrap()));
    }
}
