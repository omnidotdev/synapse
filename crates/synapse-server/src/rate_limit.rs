use std::collections::HashMap;
use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex, Once};

use axum::body::Body;
use axum::extract::{ConnectInfo, Request};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use http::{HeaderMap, StatusCode};
use synapse_core::BillingIdentity;
use synapse_ratelimit::RequestLimiter;

/// Requests in flight per billing identity, capped per gateway replica
#[derive(Debug)]
pub struct ConcurrencyLimiter {
    max: u32,
    in_flight: Arc<Mutex<HashMap<String, u32>>>,
}

/// One admitted request, released when the response body is finished or
/// dropped (a streamed response holds it until the stream ends)
#[derive(Debug)]
pub struct InFlight {
    key: String,
    in_flight: Arc<Mutex<HashMap<String, u32>>>,
}

impl ConcurrencyLimiter {
    /// Allow at most `max` requests in flight per identity
    pub fn new(max: u32) -> Self {
        Self {
            max: max.max(1),
            in_flight: Arc::default(),
        }
    }

    /// Admit one request for `key`, or `None` when it already has the
    /// maximum in flight
    pub fn try_acquire(&self, key: &str) -> Option<InFlight> {
        let mut in_flight = self.in_flight.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = in_flight.entry(key.to_owned()).or_insert(0);
        let admitted = *count < self.max;
        if admitted {
            *count += 1;
        }
        drop(in_flight);
        if !admitted {
            return None;
        }
        Some(InFlight {
            key: key.to_owned(),
            in_flight: Arc::clone(&self.in_flight),
        })
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut in_flight = self.in_flight.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = in_flight.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                in_flight.remove(&self.key);
            }
        }
    }
}

/// The rate limiting key of an authenticated request: its billing identity
fn entity_key(request: &Request) -> Option<String> {
    request
        .extensions()
        .get::<BillingIdentity>()
        .map(|identity| format!("{}:{}:{}", identity.app_id, identity.entity_type, identity.entity_id))
}

/// Rate limiting middleware using an Arc-wrapped limiter
///
/// Runs after authentication, so an authenticated request is limited per
/// billing identity (rate and concurrency) and an unauthenticated one per IP,
/// both under the global limit
pub async fn rate_limit_middleware_arc(
    limiter: Arc<RequestLimiter>,
    concurrency: Option<Arc<ConcurrencyLimiter>>,
    trusted_hops: Option<usize>,
    request: Request,
    next: Next,
) -> Response {
    // Check global rate limit
    if let Err(e) = limiter.check_global().await {
        return rate_limit_response(&e);
    }

    // An unauthenticated request is limited per IP. An authenticated one is
    // limited per billing identity instead: products call from their own
    // servers, so one IP carries every user of a product and a per-IP limit
    // would let one user lock the rest out
    let Some(entity) = entity_key(&request) else {
        let peer = request
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .map(|ConnectInfo(addr)| addr.ip());
        if peer.is_none() {
            NO_PEER_WARNING.call_once(|| {
                tracing::warn!(
                    "rate limiter sees no socket peer: serve the router with \
                     into_make_service_with_connect_info::<SocketAddr>(), or requests \
                     without a forwarded address skip the per-IP limit"
                );
            });
        }
        let hops = trusted_hops_for(trusted_hops, peer);
        if let Some(ip) = extract_client_ip(request.headers(), peer, hops)
            && let Err(e) = limiter.check_ip(&rate_limit_address(ip)).await
        {
            return rate_limit_response(&e);
        }
        return next.run(request).await;
    };

    if let Err(e) = limiter.check_entity(&entity).await {
        return rate_limit_response(&e);
    }

    let Some(concurrency) = concurrency else {
        return next.run(request).await;
    };
    let Some(admitted) = concurrency.try_acquire(&entity) else {
        tracing::warn!(entity = %entity, "concurrent request limit reached");
        return too_many_in_flight();
    };

    // Hold the slot until the body is finished, so a stream counts for its
    // whole length
    let (parts, body) = next.run(request).await.into_parts();
    let body = Body::from_stream(body.into_data_stream().map(move |chunk| {
        let _ = &admitted;
        chunk
    }));
    Response::from_parts(parts, body)
}

fn too_many_in_flight() -> Response {
    let body = serde_json::json!({
        "error": {
            "type": "rate_limited",
            "message": "too many requests in progress for this account, wait for one to finish and try again",
        }
    });
    let mut response = (StatusCode::TOO_MANY_REQUESTS, axum::Json(body)).into_response();
    response
        .headers_mut()
        .insert("retry-after", http::HeaderValue::from_static("1"));
    response
}

/// Trusted proxy hops when `server.client_ip.trusted_hops` is unset and the
/// connection comes from an internal address: one proxy (an ingress or load
/// balancer) on the same network appends the client to `x-forwarded-for`
pub const DEFAULT_TRUSTED_HOPS: usize = 1;

/// Logged at startup when rate limiting is on and `trusted_hops` is unset
///
/// The unset default trusts a private peer to have written the right-most
/// entry, which only holds when that peer is an HTTP proxy. An L4 hop that
/// rewrites the source address (a Kubernetes Service, docker-proxy, a TCP
/// load balancer on a private network) or a client on the same network
/// leaves the client writing that entry itself
pub const UNSET_HOPS_WARNING: &str = "server.client_ip.trusted_hops is unset, so one X-Forwarded-For hop is \
     trusted for connections from private addresses. Count only HTTP proxies that set or append \
     X-Forwarded-For. If a load balancer, NAT or Kubernetes Service hands Synapse a private source \
     address, or clients share its network, set trusted_hops explicitly (0 when no such proxy exists)";

/// Warns once when requests arrive without a socket peer
static NO_PEER_WARNING: Once = Once::new();

/// Proxy hops to trust for one request
///
/// A configured `trusted_hops` is always used. When it is unset, one hop is
/// trusted only if the socket peer is a private, loopback, link-local or
/// shared (CGNAT) address, the way a proxy on the same network connects. A
/// peer on a public address is treated as the client itself, so a client
/// reaching an exposed listener cannot choose its key with a forged header.
/// A private peer is not proof of an HTTP proxy, which is why an unset value
/// logs [`UNSET_HOPS_WARNING`] at startup
pub const fn trusted_hops_for(configured: Option<usize>, peer: Option<IpAddr>) -> usize {
    match (configured, peer) {
        (Some(hops), _) => hops,
        (None, Some(peer)) if !is_internal(peer) => 0,
        (None, _) => DEFAULT_TRUSTED_HOPS,
    }
}

/// Whether an address belongs to a private network rather than the internet
const fn is_internal(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            // 100.64.0.0/10, shared address space used by CGNAT and some
            // cluster networks
            let shared = a == 100 && (b & 0xc0) == 64;
            v4.is_private() || v4.is_loopback() || v4.is_link_local() || shared
        }
        IpAddr::V6(v6) => v6.is_loopback() || v6.is_unique_local() || v6.is_unicast_link_local(),
    }
}

/// Find the client address behind `trusted_hops` proxies
///
/// The socket peer is hop 0 and `x-forwarded-for` is counted back from it,
/// so the client is the entry `trusted_hops` positions from the right. Entries
/// left of that were written by the client or an untrusted proxy and are
/// never decoded. When the header has fewer entries than `trusted_hops`, the
/// left-most entry present is used. `0` hops, a missing header, or a chosen
/// entry that is not an IP address all fall back to the socket peer. An IPv4
/// address written as IPv6 (`::ffff:192.0.2.1`) is returned as IPv4.
/// `x-real-ip` is not read: it holds one address with no hop count to check
pub fn extract_client_ip(headers: &HeaderMap, peer: Option<IpAddr>, trusted_hops: usize) -> Option<IpAddr> {
    let peer = peer.map(|ip| ip.to_canonical());
    if trusted_hops == 0 {
        return peer;
    }

    // walk entries right to left on the raw bytes, across every header line
    // (a proxy may add its own line instead of appending), so bytes a client
    // wrote further left can never fail the read
    let mut chosen = None;
    let mut remaining = trusted_hops;
    'lines: for value in headers.get_all("x-forwarded-for").iter().rev() {
        for entry in value.as_bytes().rsplit(|&byte| byte == b',') {
            chosen = Some(entry);
            remaining -= 1;
            if remaining == 0 {
                break 'lines;
            }
        }
    }

    chosen
        .and_then(|entry| std::str::from_utf8(entry).ok())
        .and_then(parse_ip)
        .or(peer)
}

/// Parse a forwarded entry: a bare address, one with a port (`1.2.3.4:5678`,
/// `[::1]:80`), a bracketed IPv6 address, or one with a zone id (`fe80::1%eth0`)
fn parse_ip(entry: &str) -> Option<IpAddr> {
    let entry = entry.trim();
    let ip = entry
        .parse::<IpAddr>()
        .ok()
        .or_else(|| entry.parse::<SocketAddr>().ok().map(|addr| addr.ip()))
        .or_else(|| {
            let bare = entry
                .strip_prefix('[')
                .and_then(|inner| inner.strip_suffix(']'))
                .unwrap_or(entry);
            let address = bare.split_once('%').map_or(bare, |(address, _zone)| address);
            address.parse::<Ipv6Addr>().ok().map(IpAddr::V6)
        })?;
    Some(ip.to_canonical())
}

/// The rate limit bucket for a client address
///
/// An IPv6 client is usually handed a whole /64, so keying each address apart
/// would give one client endless fresh buckets: an IPv6 address counts as its
/// /64 (`2001:db8:abcd:12::/64`). IPv4 addresses count as themselves
pub fn rate_limit_address(ip: IpAddr) -> String {
    match ip.to_canonical() {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => {
            let network = Ipv6Addr::from(v6.to_bits() & (u128::MAX << 64));
            format!("{network}/64")
        }
    }
}

fn rate_limit_response(error: &synapse_ratelimit::RateLimitError) -> Response {
    match error {
        synapse_ratelimit::RateLimitError::Exceeded { retry_after } => {
            let body = serde_json::json!({
                "error": {
                    "type": "rate_limited",
                    "message": format!("rate limit exceeded, retry after {retry_after}s"),
                }
            });

            let mut response = (StatusCode::TOO_MANY_REQUESTS, axum::Json(body)).into_response();

            if let Ok(val) = retry_after.to_string().parse() {
                response.headers_mut().insert("retry-after", val);
            }

            response
        }
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "rate limiter error").into_response(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::Router;
    use axum::body::Body;
    use axum::routing::get;
    use http::{Request as HttpRequest, StatusCode};
    use synapse_config::{RateLimitConfig, RequestRateLimit};
    use synapse_core::{BillingIdentity, BillingMode};
    use tower::ServiceExt;

    use std::net::{IpAddr, SocketAddr};

    use axum::extract::ConnectInfo;
    use http::{HeaderMap, HeaderValue};

    use super::{
        ConcurrencyLimiter, DEFAULT_TRUSTED_HOPS, UNSET_HOPS_WARNING, extract_client_ip, rate_limit_address,
        rate_limit_middleware_arc, trusted_hops_for,
    };

    fn limit(requests: u32) -> RequestRateLimit {
        RequestRateLimit {
            requests,
            window: "1m".to_owned(),
        }
    }

    fn router(config: &RateLimitConfig, concurrency: Option<Arc<ConcurrencyLimiter>>) -> Router {
        router_with_hops(config, concurrency, None)
    }

    fn router_with_hops(
        config: &RateLimitConfig,
        concurrency: Option<Arc<ConcurrencyLimiter>>,
        trusted_hops: Option<usize>,
    ) -> Router {
        let limiter = Arc::new(synapse_ratelimit::create_request_limiter(config).unwrap());
        Router::new()
            .route("/", get(|| async { "ok" }))
            .layer(axum::middleware::from_fn(move |req, next| {
                let limiter = Arc::clone(&limiter);
                let concurrency = concurrency.clone();
                async move { rate_limit_middleware_arc(limiter, concurrency, trusted_hops, req, next).await }
            }))
    }

    fn config(global: u32, per_ip: u32, per_entity: u32) -> RateLimitConfig {
        RateLimitConfig {
            storage: synapse_config::RateLimitStorage::Memory,
            global: Some(limit(global)),
            per_ip: Some(limit(per_ip)),
            per_entity: Some(limit(per_entity)),
            max_concurrent_per_entity: None,
            tokens: None,
        }
    }

    /// A request from `entity` (authenticated) or anonymous, all from one IP
    fn request(entity: Option<&str>) -> HttpRequest<Body> {
        let mut request = HttpRequest::builder()
            .uri("/")
            .header("x-forwarded-for", "10.0.0.1")
            .body(Body::empty())
            .unwrap();
        if let Some(entity) = entity {
            request.extensions_mut().insert(BillingIdentity {
                app_id: "beacon".to_owned(),
                entity_type: "organization".to_owned(),
                entity_id: entity.to_owned(),
                mode: BillingMode::Managed,
                plan: None,
            });
        }
        request
    }

    async fn status(router: &Router, entity: Option<&str>) -> StatusCode {
        router.clone().oneshot(request(entity)).await.unwrap().status()
    }

    #[tokio::test]
    async fn one_account_over_its_limit_does_not_block_another_on_the_same_ip() {
        let router = router(&config(1000, 2, 3), None);

        for _ in 0..3 {
            assert_eq!(status(&router, Some("org_a")).await, StatusCode::OK);
        }
        let refused = router.clone().oneshot(request(Some("org_a"))).await.unwrap();
        assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(refused.headers().contains_key("retry-after"));

        // Same IP, different account: its own budget, and the per-IP limit
        // (2) does not apply to authenticated requests
        for _ in 0..3 {
            assert_eq!(status(&router, Some("org_b")).await, StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn anonymous_requests_keep_the_per_ip_limit() {
        let router = router(&config(1000, 2, 100), None);

        assert_eq!(status(&router, None).await, StatusCode::OK);
        assert_eq!(status(&router, None).await, StatusCode::OK);
        assert_eq!(status(&router, None).await, StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn the_global_limit_is_a_ceiling_over_every_account() {
        let router = router(&config(4, 100, 100), None);

        for entity in ["org_a", "org_b", "org_c", "org_d"] {
            assert_eq!(status(&router, Some(entity)).await, StatusCode::OK);
        }
        assert_eq!(status(&router, Some("org_e")).await, StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn the_concurrency_cap_holds_a_slot_until_the_body_is_dropped() {
        let concurrency = Arc::new(ConcurrencyLimiter::new(1));
        let router = router(&config(1000, 100, 100), Some(Arc::clone(&concurrency)));

        let first = router.clone().oneshot(request(Some("org_a"))).await.unwrap();
        assert_eq!(first.status(), StatusCode::OK);

        // The first body is still open, so the account is at its cap
        assert_eq!(status(&router, Some("org_a")).await, StatusCode::TOO_MANY_REQUESTS);
        // Another account is unaffected
        let other = router.clone().oneshot(request(Some("org_b"))).await.unwrap();
        assert_eq!(other.status(), StatusCode::OK);

        drop(first);
        let again = router.clone().oneshot(request(Some("org_a"))).await.unwrap();
        assert_eq!(again.status(), StatusCode::OK);
        drop((other, again));
    }

    /// An anonymous request from socket `peer` with the given headers
    fn anonymous(peer: &str, headers: &[(&str, &str)]) -> HttpRequest<Body> {
        let mut builder = HttpRequest::builder()
            .uri("/")
            .extension(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        builder.body(Body::empty()).unwrap()
    }

    async fn anonymous_status(router: &Router, peer: &str, headers: &[(&str, &str)]) -> StatusCode {
        router.clone().oneshot(anonymous(peer, headers)).await.unwrap().status()
    }

    const EDGE: &str = "10.0.0.2:41000";

    #[tokio::test]
    async fn a_spoofed_leading_entry_cannot_rotate_the_per_ip_key() {
        let router = router(&config(1000, 1, 100), None);

        let first = [("x-forwarded-for", "203.0.113.7")];
        assert_eq!(anonymous_status(&router, EDGE, &first).await, StatusCode::OK);
        for spoofed in ["1.2.3.4, 203.0.113.7", "5.6.7.8, 203.0.113.7"] {
            let headers = [("x-forwarded-for", spoofed)];
            assert_eq!(
                anonymous_status(&router, EDGE, &headers).await,
                StatusCode::TOO_MANY_REQUESTS
            );
        }
    }

    #[tokio::test]
    async fn a_spoofed_leading_entry_cannot_rotate_the_key_at_configured_hops() {
        let router = router_with_hops(&config(1000, 1, 100), None, Some(2));

        let first = [("x-forwarded-for", "203.0.113.7, 10.0.0.9")];
        assert_eq!(anonymous_status(&router, EDGE, &first).await, StatusCode::OK);
        let spoofed = [("x-forwarded-for", "1.2.3.4, 203.0.113.7, 10.0.0.9")];
        assert_eq!(
            anonymous_status(&router, EDGE, &spoofed).await,
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[tokio::test]
    async fn clients_behind_one_proxy_get_separate_per_ip_limits() {
        let router = router(&config(1000, 1, 100), None);

        for client in ["203.0.113.7", "203.0.113.8"] {
            let headers = [("x-forwarded-for", client)];
            assert_eq!(anonymous_status(&router, EDGE, &headers).await, StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn zero_hops_keys_on_the_socket_peer() {
        let router = router_with_hops(&config(1000, 1, 100), None, Some(0));

        let a = [("x-forwarded-for", "203.0.113.7")];
        let b = [("x-forwarded-for", "203.0.113.8")];
        assert_eq!(anonymous_status(&router, "198.51.100.1:5000", &a).await, StatusCode::OK);
        assert_eq!(
            anonymous_status(&router, "198.51.100.1:5001", &b).await,
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(anonymous_status(&router, "198.51.100.2:5000", &a).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn a_missing_or_malformed_header_keys_on_the_socket_peer() {
        let router = router(&config(1000, 1, 100), None);

        // without the header the per-IP limit used to be skipped entirely
        assert_eq!(
            anonymous_status(&router, "198.51.100.1:5000", &[]).await,
            StatusCode::OK
        );
        assert_eq!(
            anonymous_status(&router, "198.51.100.1:5001", &[]).await,
            StatusCode::TOO_MANY_REQUESTS
        );
        let malformed = [("x-forwarded-for", "not-an-ip")];
        assert_eq!(
            anonymous_status(&router, "198.51.100.1:5002", &malformed).await,
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            anonymous_status(&router, "198.51.100.2:5000", &malformed).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn x_real_ip_is_ignored() {
        let app = router(&config(1000, 1, 100), None);

        // without x-forwarded-for, rotating x-real-ip does not change the key
        let first = [("x-real-ip", "203.0.113.7")];
        let rotated = [("x-real-ip", "203.0.113.8")];
        assert_eq!(anonymous_status(&app, EDGE, &first).await, StatusCode::OK);
        assert_eq!(
            anonymous_status(&app, EDGE, &rotated).await,
            StatusCode::TOO_MANY_REQUESTS
        );

        // with it, x-real-ip does not override the forwarded client
        let router = router(&config(1000, 1, 100), None);
        let first = [("x-forwarded-for", "203.0.113.9"), ("x-real-ip", "203.0.113.7")];
        let rotated = [("x-forwarded-for", "203.0.113.9"), ("x-real-ip", "203.0.113.8")];
        assert_eq!(anonymous_status(&router, EDGE, &first).await, StatusCode::OK);
        assert_eq!(
            anonymous_status(&router, EDGE, &rotated).await,
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    const PEER: &str = "10.0.0.2";

    fn peer() -> IpAddr {
        PEER.parse().unwrap()
    }

    fn forwarded(values: &[&str]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for value in values {
            headers.append("x-forwarded-for", HeaderValue::from_str(value).unwrap());
        }
        headers
    }

    fn key(values: &[&str], hops: usize) -> Option<String> {
        extract_client_ip(&forwarded(values), Some(peer()), hops).map(|ip| ip.to_string())
    }

    #[test]
    fn the_default_trusts_one_hop() {
        assert_eq!(DEFAULT_TRUSTED_HOPS, 1);
    }

    #[test]
    fn one_hop_reads_the_right_most_entry() {
        assert_eq!(key(&["203.0.113.7"], 1).as_deref(), Some("203.0.113.7"));
        assert_eq!(key(&["1.2.3.4, 203.0.113.7"], 1).as_deref(), Some("203.0.113.7"));
    }

    #[test]
    fn hops_count_back_from_the_socket_peer() {
        let chain = ["1.2.3.4, 203.0.113.7, 10.0.0.9"];
        assert_eq!(key(&chain, 1).as_deref(), Some("10.0.0.9"));
        assert_eq!(key(&chain, 2).as_deref(), Some("203.0.113.7"));
        assert_eq!(key(&chain, 3).as_deref(), Some("1.2.3.4"));
    }

    #[test]
    fn more_hops_than_entries_uses_the_left_most_entry() {
        assert_eq!(key(&["203.0.113.7, 10.0.0.9"], 5).as_deref(), Some("203.0.113.7"));
    }

    #[test]
    fn zero_hops_uses_the_socket_peer() {
        assert_eq!(key(&["203.0.113.7"], 0).as_deref(), Some(PEER));
    }

    #[test]
    fn a_missing_header_uses_the_socket_peer() {
        assert_eq!(key(&[], 1).as_deref(), Some(PEER));
    }

    #[test]
    fn a_malformed_entry_uses_the_socket_peer() {
        assert_eq!(key(&["not-an-ip"], 1).as_deref(), Some(PEER));
        assert_eq!(key(&[""], 1).as_deref(), Some(PEER));
        assert_eq!(key(&["203.0.113.7, "], 1).as_deref(), Some(PEER));
    }

    #[test]
    fn a_non_utf8_header_uses_the_socket_peer() {
        let mut headers = HeaderMap::new();
        headers.insert("x-forwarded-for", HeaderValue::from_bytes(b"203.0.113.7\xff").unwrap());
        assert_eq!(extract_client_ip(&headers, Some(peer()), 1), Some(peer()));
    }

    #[test]
    fn entries_with_ports_are_parsed() {
        assert_eq!(key(&["203.0.113.7:5678"], 1).as_deref(), Some("203.0.113.7"));
        assert_eq!(key(&["[2001:db8::1]:443"], 1).as_deref(), Some("2001:db8::1"));
    }

    #[test]
    fn multiple_header_lines_read_as_one_list() {
        assert_eq!(key(&["1.2.3.4", "203.0.113.7"], 1).as_deref(), Some("203.0.113.7"));
        assert_eq!(key(&["1.2.3.4, 5.6.7.8", "203.0.113.7"], 2).as_deref(), Some("5.6.7.8"));
    }

    #[test]
    fn x_real_ip_alone_is_not_a_client_address() {
        let mut headers = HeaderMap::new();
        headers.insert("x-real-ip", HeaderValue::from_static("203.0.113.7"));
        assert_eq!(extract_client_ip(&headers, Some(peer()), 1), Some(peer()));
        assert_eq!(extract_client_ip(&headers, None, 1), None);
    }

    #[test]
    fn non_utf8_bytes_left_of_the_chosen_entry_are_never_decoded() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-forwarded-for",
            HeaderValue::from_bytes(b"\xff, 203.0.113.7").unwrap(),
        );
        assert_eq!(extract_client_ip(&headers, Some(peer()), 1), "203.0.113.7".parse().ok());
        let own_line = forwarded_bytes(&[b"\xff", b"203.0.113.7"]);
        assert_eq!(
            extract_client_ip(&own_line, Some(peer()), 1),
            "203.0.113.7".parse().ok()
        );
        // the chosen entry itself is not UTF-8: fall back to the peer
        assert_eq!(extract_client_ip(&headers, Some(peer()), 2), Some(peer()));
    }

    fn forwarded_bytes(values: &[&[u8]]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for value in values {
            headers.append("x-forwarded-for", HeaderValue::from_bytes(value).unwrap());
        }
        headers
    }

    #[tokio::test]
    async fn a_non_utf8_prefix_cannot_escape_the_per_ip_bucket() {
        let router = router(&config(1000, 1, 100), None);

        let first = [("x-forwarded-for", "203.0.113.7")];
        assert_eq!(anonymous_status(&router, EDGE, &first).await, StatusCode::OK);
        let request = HttpRequest::builder()
            .uri("/")
            .header(
                "x-forwarded-for",
                HeaderValue::from_bytes(b"\xff, 203.0.113.7").unwrap(),
            )
            .extension(ConnectInfo(EDGE.parse::<SocketAddr>().unwrap()))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            router.clone().oneshot(request).await.unwrap().status(),
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[tokio::test]
    async fn a_direct_client_cannot_rotate_its_key_with_the_default_hops() {
        let router = router(&config(1000, 1, 100), None);
        let client = "198.51.100.1:5000";

        let first = [("x-forwarded-for", "1.1.1.1")];
        let rotated = [("x-forwarded-for", "1.1.1.2")];
        assert_eq!(anonymous_status(&router, client, &first).await, StatusCode::OK);
        assert_eq!(
            anonymous_status(&router, client, &rotated).await,
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[tokio::test]
    async fn one_ipv6_slash_64_shares_a_per_ip_bucket() {
        let router = router_with_hops(&config(1000, 1, 100), None, Some(0));

        assert_eq!(
            anonymous_status(&router, "[2001:db8:abcd:12::1]:5000", &[]).await,
            StatusCode::OK
        );
        assert_eq!(
            anonymous_status(&router, "[2001:db8:abcd:12::2]:5000", &[]).await,
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            anonymous_status(&router, "[2001:db8:abcd:13::1]:5000", &[]).await,
            StatusCode::OK
        );
    }

    #[test]
    fn ipv4_mapped_addresses_count_as_ipv4() {
        let mapped: IpAddr = "::ffff:203.0.113.7".parse().unwrap();
        assert_eq!(
            extract_client_ip(&HeaderMap::new(), Some(mapped), 0),
            "203.0.113.7".parse().ok()
        );
        assert_eq!(key(&["::ffff:203.0.113.7"], 1).as_deref(), Some("203.0.113.7"));
        assert_eq!(rate_limit_address(mapped), "203.0.113.7");
    }

    #[test]
    fn ipv6_is_bucketed_by_its_slash_64() {
        assert_eq!(
            rate_limit_address("2001:db8:abcd:12:aaaa::1".parse().unwrap()),
            "2001:db8:abcd:12::/64"
        );
        assert_eq!(
            rate_limit_address("2001:db8:abcd:12::1".parse().unwrap()),
            rate_limit_address("2001:db8:abcd:12:ffff:ffff:ffff:ffff".parse().unwrap())
        );
        assert_ne!(
            rate_limit_address("2001:db8:abcd:12::1".parse().unwrap()),
            rate_limit_address("2001:db8:abcd:13::1".parse().unwrap())
        );
        assert_eq!(rate_limit_address("203.0.113.7".parse().unwrap()), "203.0.113.7");
    }

    #[test]
    fn bracketed_ipv6_and_zone_ids_are_parsed() {
        assert_eq!(key(&["[2001:db8::1]"], 1).as_deref(), Some("2001:db8::1"));
        assert_eq!(key(&["fe80::1%eth0"], 1).as_deref(), Some("fe80::1"));
    }

    #[test]
    fn whitespace_around_entries_is_ignored() {
        assert_eq!(key(&["1.2.3.4 ,\t203.0.113.7\t"], 1).as_deref(), Some("203.0.113.7"));
        assert_eq!(key(&["1.2.3.4,,203.0.113.7"], 2).as_deref(), Some(PEER));
    }

    #[test]
    fn unset_hops_trust_one_proxy_only_from_internal_peers() {
        for internal in [
            "10.0.0.2",
            "172.16.0.1",
            "192.168.1.1",
            "127.0.0.1",
            "100.64.0.1",
            "fd00::1",
            "::1",
            "::ffff:10.0.0.2",
        ] {
            assert_eq!(trusted_hops_for(None, internal.parse().ok()), 1, "{internal}");
        }
        for public in [
            "198.51.100.1",
            "203.0.113.7",
            "100.128.0.1",
            "2001:db8::1",
            "::ffff:198.51.100.1",
        ] {
            assert_eq!(trusted_hops_for(None, public.parse().ok()), 0, "{public}");
        }
        // no socket peer (an embedded router): only the header can say anything
        assert_eq!(trusted_hops_for(None, None), DEFAULT_TRUSTED_HOPS);
    }

    // REVIEW 2: unset hops, no HTTP proxy, private peer from an L4 hop (k8s
    // Service SNAT, docker-proxy, a TCP load balancer on a private network).
    // The default cannot tell this from an HTTP proxy, so the client's own
    // entry is trusted and can rotate. The startup warning covers it, and an
    // explicit `trusted_hops = 0` closes it
    #[tokio::test]
    async fn review2_unset_hops_behind_snat_needs_explicit_config() {
        let snat = "10.0.0.5:30000";
        let first = [("x-forwarded-for", "1.1.1.1")];
        let rotated = [("x-forwarded-for", "1.1.1.2")];

        let unset = router(&config(1000, 1, 100), None);
        assert_eq!(anonymous_status(&unset, snat, &first).await, StatusCode::OK);
        assert_eq!(anonymous_status(&unset, snat, &rotated).await, StatusCode::OK);

        let explicit = router_with_hops(&config(1000, 1, 100), None, Some(0));
        assert_eq!(anonymous_status(&explicit, snat, &first).await, StatusCode::OK);
        assert_eq!(
            anonymous_status(&explicit, snat, &rotated).await,
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[test]
    fn review2_unset_hops_warning_points_at_explicit_config() {
        for phrase in [
            "trusted_hops",
            "Kubernetes Service",
            "NAT",
            "0 when no such proxy exists",
        ] {
            assert!(UNSET_HOPS_WARNING.contains(phrase), "warning does not mention {phrase}");
        }
    }

    #[test]
    fn configured_hops_are_always_used() {
        assert_eq!(trusted_hops_for(Some(0), "10.0.0.2".parse().ok()), 0);
        assert_eq!(trusted_hops_for(Some(1), "198.51.100.1".parse().ok()), 1);
        assert_eq!(trusted_hops_for(Some(3), None), 3);
    }
}
