use rmcp::model::{CallToolRequestParams, CallToolResult, Tool};
use rmcp::service::{RoleClient, RunningService, ServiceExt as _};
use rmcp::transport::TokioChildProcess;
use synapse_config::{HttpConfig, McpAuthConfig, McpServerType, StdioConfig};
use tokio::sync::Mutex;

use crate::error::McpError;

/// Env vars a stdio MCP server inherits from the gateway: enough to find and
/// run its runtime, never the gateway's own secrets (provider keys, gateway
/// secret, billing key). Anything else it needs is set in its `env` config
const INHERITED_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "XDG_CACHE_HOME",
    "NPM_CONFIG_CACHE",
    "UV_CACHE_DIR",
];

/// Build the command for a stdio MCP server with a cleared environment
fn stdio_command(config: &StdioConfig) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(&config.command);
    cmd.args(&config.args);
    cmd.env_clear();
    for key in INHERITED_ENV {
        if let Some(value) = std::env::var_os(key) {
            cmd.env(key, value);
        }
    }
    for (k, v) in &config.env {
        cmd.env(k, v);
    }
    cmd
}

/// Connected MCP downstream client wrapping a running rmcp service
pub struct McpClient {
    service: Mutex<RunningService<RoleClient, ()>>,
    server_name: String,
    server_config: McpServerType,
}

impl McpClient {
    /// Connect to a downstream MCP server
    pub async fn connect(name: &str, server_type: &McpServerType) -> Result<Self, McpError> {
        let service = match server_type {
            McpServerType::Stdio(config) => Self::connect_stdio(config).await?,
            McpServerType::Sse(config) => Self::connect_sse(config).await?,
            McpServerType::StreamableHttp(config) => Self::connect_streamable_http(config).await?,
        };

        tracing::info!(server = name, "connected to MCP server");

        Ok(Self {
            service: Mutex::new(service),
            server_name: name.to_string(),
            server_config: server_type.clone(),
        })
    }

    async fn connect_stdio(config: &StdioConfig) -> Result<RunningService<RoleClient, ()>, McpError> {
        let cmd = stdio_command(config);

        let transport =
            TokioChildProcess::new(cmd).map_err(|e| McpError::Transport(format!("failed to spawn process: {e}")))?;

        ().serve(transport)
            .await
            .map_err(|e| McpError::Transport(format!("STDIO handshake failed: {e}")))
    }

    async fn connect_sse(config: &HttpConfig) -> Result<RunningService<RoleClient, ()>, McpError> {
        use rmcp::transport::StreamableHttpClientTransport;
        use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;

        let mut transport_config = StreamableHttpClientTransportConfig::with_uri(config.url.as_str());

        // Apply auth header if configured
        if let Some(McpAuthConfig::Token { ref token }) = config.auth {
            use secrecy::ExposeSecret;
            transport_config = transport_config.auth_header(format!("Bearer {}", token.expose_secret()));
        }

        let client = reqwest::Client::new();
        let transport = StreamableHttpClientTransport::with_client(client, transport_config);

        ().serve(transport)
            .await
            .map_err(|e| McpError::Transport(format!("SSE handshake failed: {e}")))
    }

    async fn connect_streamable_http(config: &HttpConfig) -> Result<RunningService<RoleClient, ()>, McpError> {
        use rmcp::transport::StreamableHttpClientTransport;
        use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;

        let mut transport_config = StreamableHttpClientTransportConfig::with_uri(config.url.as_str());

        // Apply auth header if configured
        if let Some(McpAuthConfig::Token { ref token }) = config.auth {
            use secrecy::ExposeSecret;
            transport_config = transport_config.auth_header(format!("Bearer {}", token.expose_secret()));
        }

        let client = reqwest::Client::new();
        let transport = StreamableHttpClientTransport::with_client(client, transport_config);

        ().serve(transport)
            .await
            .map_err(|e| McpError::Transport(format!("StreamableHTTP handshake failed: {e}")))
    }

    /// List all tools available on this server
    pub async fn list_tools(&self) -> Result<Vec<Tool>, McpError> {
        self.service
            .lock()
            .await
            .list_all_tools()
            .await
            .map_err(|e| McpError::Transport(format!("list_tools failed on {}: {e}", self.server_name)))
    }

    /// Call a tool on this server, reconnecting once on transport failure
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Option<serde_json::Map<String, serde_json::Value>>,
    ) -> Result<CallToolResult, McpError> {
        // First attempt: clone arguments so we retain them for the retry
        let first_result = {
            let guard = self.service.lock().await;
            let mut params = CallToolRequestParams::new(name.to_string());
            if let Some(ref args) = arguments {
                params = params.with_arguments(args.clone());
            }
            guard.call_tool(params).await
        };

        if let Ok(result) = first_result {
            return Ok(result);
        }

        // Transport failure, reconnect and retry once
        tracing::warn!(server = %self.server_name, "MCP transport failure, reconnecting");

        let new_service = match &self.server_config {
            McpServerType::Stdio(c) => Self::connect_stdio(c).await?,
            McpServerType::Sse(c) => Self::connect_sse(c).await?,
            McpServerType::StreamableHttp(c) => Self::connect_streamable_http(c).await?,
        };

        let mut guard = self.service.lock().await;
        *guard = new_service;

        let mut params = CallToolRequestParams::new(name.to_string());
        if let Some(args) = arguments {
            params = params.with_arguments(args);
        }
        guard.call_tool(params).await.map_err(|e| {
            McpError::Execution(format!(
                "tool '{}' failed on {} after reconnect: {e}",
                name, self.server_name
            ))
        })
    }

    /// Get the server name
    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Gracefully shut down the connection
    pub async fn shutdown(self) -> Result<(), McpError> {
        self.service
            .into_inner()
            .cancel()
            .await
            .map_err(|e| McpError::Transport(format!("shutdown failed: {e}")))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn stdio_server_gets_only_its_own_env() {
        let config = StdioConfig {
            command: "true".to_string(),
            args: vec![],
            env: HashMap::from([("BRAVE_API_KEY".to_string(), "k".to_string())]),
        };
        let cmd = stdio_command(&config);
        let keys: Vec<String> = cmd
            .as_std()
            .get_envs()
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();

        assert!(keys.contains(&"BRAVE_API_KEY".to_string()));
        for key in &keys {
            assert!(
                key == "BRAVE_API_KEY" || INHERITED_ENV.contains(&key.as_str()),
                "unexpected env var passed to MCP server: {key}"
            );
        }
    }

    #[tokio::test]
    async fn stdio_server_does_not_inherit_gateway_secrets() {
        // Cargo sets CARGO_PKG_NAME for every test process, so it stands in for a secret
        assert!(std::env::var_os("CARGO_PKG_NAME").is_some());
        let config = StdioConfig {
            command: "sh".to_string(),
            args: vec!["-c".to_string(), "env".to_string()],
            env: HashMap::new(),
        };
        let mut cmd = stdio_command(&config);
        let output = cmd.output().await.unwrap();
        let env = String::from_utf8_lossy(&output.stdout);
        assert!(!env.contains("CARGO_PKG_NAME="), "child inherited the parent env");
    }
}
