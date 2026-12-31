//! GitHub Broker client for the native Buzz dev MCP server (M2).
//!
//! Every call is scoped to the harness-supplied turn identity (`_meta.buzz`,
//! injected by buzz-agent from the ACP `session/prompt` `_meta.buzz`). The
//! model never supplies an identity, and no GitHub token ever reaches this
//! process: the broker performs OAuth and returns only a one-time bind link,
//! binding status, or a short-lived git handle used exclusively in the child
//! shell environment.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use hmac::{Hmac, KeyInit, Mac};
use rmcp::model::{CallToolResult, ContentBlock};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

const BROKER_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// Token refresh on the broker can take up to ~15s, so allow a little more.
const BROKER_TIMEOUT: Duration = Duration::from_secs(18);
const MAX_RESPONSE_BYTES: usize = 64 * 1024;

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmptyParams {}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BindStatusParams {
    /// Optional repository in owner/repo form.
    #[serde(default)]
    pub repo: Option<String>,
}

#[derive(Clone)]
struct BrokerConfig {
    base_url: String,
    bot_id: String,
    secret: [u8; 32],
}

/// Client for the internal broker (`GITHUB_BROKER_URL`). Cloneable and safe to
/// share; holds no per-turn state.
#[derive(Clone)]
pub struct GithubClient {
    cfg: Option<BrokerConfig>,
    http: Option<reqwest::Client>,
    clock: Arc<dyn Fn() -> i64 + Send + Sync>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnMeta {
    pub turn_id: String,
    pub bot_id: String,
    pub is_dm: bool,
    pub author: Option<String>,
}

/// Error categories surfaced to the model as actionable text. Raw broker
/// `message` fields, tokens, handles and secrets are never included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrokerError {
    NotConfigured,
    NoTurnContext,
    Broker {
        code: String,
        sso_url: Option<String>,
    },
}

impl BrokerError {
    pub fn code(&self) -> &str {
        match self {
            Self::NotConfigured => "app_not_configured",
            Self::NoTurnContext => "no_turn_context",
            Self::Broker { code, .. } => code,
        }
    }

    pub fn user_message(&self) -> String {
        let (code, sso_url) = match self {
            Self::NotConfigured => ("app_not_configured", &None),
            Self::NoTurnContext => ("no_turn_context", &None),
            Self::Broker { code, sso_url } => (code.as_str(), sso_url),
        };
        let base = match code {
            "not_bound" => "GitHub isn't connected for you. DM me `bind github`.",
            "bind_not_allowed_in_channel" => "I can only start GitHub binding in a DM.",
            "reauth_required" => {
                "Your GitHub authorization expired. DM me `bind github` to reconnect."
            }
            "sso_required" => "Authorize the app for your org's SSO, then try again.",
            "repo_not_allowed" => "This bot isn't allowed to touch that repository.",
            "push_not_allowed" => "This bot has read-only access to that repository.",
            "repo_not_accessible" => "Your GitHub account can't access that repository.",
            "turn_unknown" | "turn_expired" => {
                "This request is no longer active. Please ask again."
            }
            "rate_limited" => "Too many GitHub bind requests. Please wait a bit and try again.",
            "handle_invalid" => {
                "GitHub authorization expired for this request. Please try again."
            }
            "bind_code_invalid" => "This bind link is invalid, expired, or already used.",
            "app_not_configured" => {
                "GitHub isn't configured for this bot right now. Please tell Paul."
            }
            "broker_unavailable" => "The GitHub broker is unavailable. Please try again shortly.",
            "invalid_signature" | "unauthorized" => {
                "The GitHub broker rejected this bot's configuration. Please tell Paul."
            }
            "bad_request" => "That GitHub request wasn't valid.",
            "no_turn_context" => {
                "I can't tell who this GitHub action is for. Please ask again in a DM or channel message."
            }
            "oauth_failed" => "GitHub authorization failed. Please try again.",
            _ => "GitHub returned an error. Please try again.",
        };
        match (code, sso_url) {
            ("sso_required", Some(url)) if valid_http_url(url) => format!("{base}\n{url}"),
            _ => base.to_owned(),
        }
    }
}

fn broker_code(code: &str) -> BrokerError {
    BrokerError::Broker {
        code: code.to_owned(),
        sso_url: None,
    }
}

fn valid_http_url(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.chars().any(char::is_whitespace) {
        return false;
    }
    let Ok(parsed) = url::Url::parse(trimmed) else {
        return false;
    };
    matches!(parsed.scheme(), "http" | "https") && parsed.host_str().is_some()
}

fn decode_hmac_secret(value: &str) -> Result<[u8; 32], String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err("GITHUB_BROKER_HMAC_SECRET is empty".into());
    }
    if trimmed.contains("CHANGE_ME") {
        return Err("GITHUB_BROKER_HMAC_SECRET is a placeholder".into());
    }
    let raw = trimmed.trim_end_matches('=');
    let decoded = base64::engine::general_purpose::STANDARD_NO_PAD
        .decode(raw)
        .map_err(|_| "GITHUB_BROKER_HMAC_SECRET is not valid standard base64".to_owned())?;
    decoded
        .try_into()
        .map_err(|_| "GITHUB_BROKER_HMAC_SECRET must decode to exactly 32 bytes".to_owned())
}

fn normalize_base_url(url: &str) -> Result<String, String> {
    let trimmed = url.trim();
    let parsed = url::Url::parse(trimmed)
        .map_err(|e| format!("GITHUB_BROKER_URL is not a valid URL: {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err("GITHUB_BROKER_URL must be an http:// or https:// URL".into());
    }
    if parsed.host_str().is_none() {
        return Err("GITHUB_BROKER_URL must include a host".into());
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("GITHUB_BROKER_URL must not include credentials, query or fragment".into());
    }
    let mut normalized = parsed.to_string();
    while normalized.ends_with('/') {
        normalized.pop();
    }
    Ok(normalized)
}

impl GithubClient {
    /// Read `GITHUB_BROKER_*` from the process environment. Invalid/partial
    /// configuration leaves the client disabled (tools return a config error)
    /// without preventing the MCP server from starting.
    pub fn from_env() -> Self {
        Self::from_parts(
            std::env::var("GITHUB_BROKER_URL").ok().as_deref(),
            std::env::var("GITHUB_BROKER_BOT_ID").ok().as_deref(),
            std::env::var("GITHUB_BROKER_HMAC_SECRET").ok().as_deref(),
        )
    }

    /// Build from explicit values (tests and `from_env`). All absent/empty
    /// disables the client; a partial or invalid set logs a warning naming the
    /// variable (never the value) and disables it.
    pub fn from_parts(url: Option<&str>, bot_id: Option<&str>, secret_b64: Option<&str>) -> Self {
        let clock: Arc<dyn Fn() -> i64 + Send + Sync> = Arc::new(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0)
        });
        Self::from_parts_with_clock(url, bot_id, secret_b64, clock)
    }

    fn from_parts_with_clock(
        url: Option<&str>,
        bot_id: Option<&str>,
        secret_b64: Option<&str>,
        clock: Arc<dyn Fn() -> i64 + Send + Sync>,
    ) -> Self {
        let url = url.map(str::trim).filter(|s| !s.is_empty());
        let bot_id = bot_id.map(str::trim).filter(|s| !s.is_empty());
        let secret = secret_b64.map(str::trim).filter(|s| !s.is_empty());
        let present = usize::from(url.is_some())
            + usize::from(bot_id.is_some())
            + usize::from(secret.is_some());
        let mut cfg = None;
        if present == 3 {
            let parsed = (|| -> Result<BrokerConfig, String> {
                let base_url = normalize_base_url(url.expect("present"))?;
                let bot_id_raw = bot_id.expect("present");
                if bot_id_raw.len() > 64
                    || !bot_id_raw
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
                {
                    return Err("GITHUB_BROKER_BOT_ID has invalid characters".into());
                }
                let secret = decode_hmac_secret(secret.expect("present"))?;
                Ok(BrokerConfig {
                    base_url,
                    bot_id: bot_id_raw.to_owned(),
                    secret,
                })
            })();
            match parsed {
                Ok(c) => cfg = Some(c),
                Err(err) => {
                    tracing::warn!(target: "github_broker", error = %err, "GitHub broker disabled: invalid configuration");
                }
            }
        } else if present != 0 {
            tracing::warn!(
                target: "github_broker",
                "GitHub broker disabled: GITHUB_BROKER_URL, GITHUB_BROKER_BOT_ID and GITHUB_BROKER_HMAC_SECRET must be set together"
            );
        }
        if cfg.is_none() {
            return Self {
                cfg: None,
                http: None,
                clock,
            };
        }
        let http = match buzz_core::http::client_builder()
            .connect_timeout(BROKER_CONNECT_TIMEOUT)
            .timeout(BROKER_TIMEOUT)
            .no_proxy()
            .build()
        {
            Ok(client) => Some(client),
            Err(err) => {
                tracing::warn!(target: "github_broker", error = %err, "GitHub broker disabled: HTTP client init failed");
                None
            }
        };
        let cfg = if http.is_some() { cfg } else { None };
        Self { cfg, http, clock }
    }

    pub fn is_configured(&self) -> bool {
        self.cfg.is_some() && self.http.is_some()
    }

    /// Internal-derived git proxy base (`<GITHUB_BROKER_URL>/github/git/`).
    /// Deliberately does not use the public `proxy_base` returned by the
    /// broker: git traffic stays on the internal network.
    pub fn proxy_base(&self) -> Option<String> {
        self.cfg
            .as_ref()
            .map(|c| format!("{}/github/git/", c.base_url.trim_end_matches('/')))
    }

    /// Base64 form of the HMAC secret (for output redaction only). Never logged.
    pub fn secret_base64(&self) -> Option<String> {
        self.cfg
            .as_ref()
            .map(|c| base64::engine::general_purpose::STANDARD.encode(c.secret))
    }

    /// Extract and validate the harness-supplied `_meta.buzz` object.
    ///
    /// Fail-closed: missing/malformed meta, or a `bot_id` that does not match
    /// this process's configured bot, yields `NoTurnContext`.
    pub fn extract_turn_meta(&self, meta: &Map<String, Value>) -> Result<TurnMeta, BrokerError> {
        let cfg = self.cfg.as_ref().ok_or(BrokerError::NotConfigured)?;
        let buzz = meta
            .get("buzz")
            .and_then(Value::as_object)
            .ok_or(BrokerError::NoTurnContext)?;
        let turn_id = buzz
            .get("turn_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(BrokerError::NoTurnContext)?;
        let bot_id = buzz
            .get("bot_id")
            .and_then(Value::as_str)
            .filter(|s| *s == cfg.bot_id)
            .ok_or(BrokerError::NoTurnContext)?;
        let is_dm = buzz
            .get("is_dm")
            .and_then(Value::as_bool)
            .ok_or(BrokerError::NoTurnContext)?;
        let author = buzz
            .get("author")
            .and_then(Value::as_str)
            .map(str::to_owned);
        Ok(TurnMeta {
            turn_id: turn_id.to_owned(),
            bot_id: bot_id.to_owned(),
            is_dm,
            author,
        })
    }

    async fn post_signed(
        &self,
        path: &str,
        turn_id: &str,
        body: &[u8],
    ) -> Result<Vec<u8>, BrokerError> {
        let cfg = self.cfg.as_ref().ok_or(BrokerError::NotConfigured)?;
        let http = self.http.as_ref().ok_or(BrokerError::NotConfigured)?;
        let timestamp = (self.clock)();
        let signature = sign_request_header(&cfg.secret, &cfg.bot_id, turn_id, body, timestamp);
        let url = format!(
            "{}/{}",
            cfg.base_url.trim_end_matches('/'),
            path.trim_start_matches('/')
        );
        let mut response = http
            .post(&url)
            .header("Content-Type", "application/json")
            .header("X-Buzz-Bot", &cfg.bot_id)
            .header("X-Buzz-Turn", turn_id)
            .header("X-Buzz-Signature", signature)
            .body(body.to_vec())
            .send()
            .await
            .map_err(|err| {
                tracing::debug!(target: "github_broker", path, error = %err, "broker request failed");
                broker_code("broker_unavailable")
            })?;
        let status = response.status();
        if response
            .content_length()
            .is_some_and(|len| len > MAX_RESPONSE_BYTES as u64)
        {
            return Err(broker_code("broker_unavailable"));
        }
        // Read with a hard cap instead of buffering an arbitrary response.
        let mut bytes: Vec<u8> = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| broker_code("broker_unavailable"))?
        {
            if bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                return Err(broker_code("broker_unavailable"));
            }
            bytes.extend_from_slice(&chunk);
        }
        if status.is_success() {
            return Ok(bytes);
        }
        #[derive(Deserialize)]
        struct ErrorEnvelope {
            error: Option<String>,
            #[serde(default)]
            sso_url: Option<String>,
        }
        if let Ok(envelope) = serde_json::from_slice::<ErrorEnvelope>(&bytes) {
            if let Some(code) = envelope
                .error
                .as_deref()
                .map(str::trim)
                .filter(|c| !c.is_empty())
            {
                return Err(BrokerError::Broker {
                    code: code.to_owned(),
                    sso_url: envelope.sso_url.filter(|u| valid_http_url(u)),
                });
            }
        }
        let code = if status.is_server_error() {
            "broker_unavailable"
        } else if status == reqwest::StatusCode::UNAUTHORIZED {
            "unauthorized"
        } else {
            "upstream_error"
        };
        Err(broker_code(code))
    }

    pub async fn bind_start(&self, turn: &TurnMeta) -> Result<BindStartResponse, BrokerError> {
        if !turn.is_dm {
            return Err(broker_code("bind_not_allowed_in_channel"));
        }
        let body = serialize_body(&serde_json::json!({ "turn_id": turn.turn_id }))?;
        let bytes = self
            .post_signed("v1/bind/start", &turn.turn_id, &body)
            .await?;
        let response: BindStartResponse =
            serde_json::from_slice(&bytes).map_err(|_| broker_code("upstream_error"))?;
        if !valid_http_url(&response.url) {
            return Err(broker_code("upstream_error"));
        }
        Ok(response)
    }

    pub async fn bind_status(
        &self,
        turn: &TurnMeta,
        repo: Option<&str>,
    ) -> Result<BindStatusView, BrokerError> {
        let body_value = match repo {
            Some(repo) => serde_json::json!({ "turn_id": turn.turn_id, "repo": repo }),
            None => serde_json::json!({ "turn_id": turn.turn_id }),
        };
        let body = serialize_body(&body_value)?;
        let bytes = self
            .post_signed("v1/bind/status", &turn.turn_id, &body)
            .await?;
        let mut view: BindStatusView =
            serde_json::from_slice(&bytes).map_err(|_| broker_code("upstream_error"))?;
        if view.bound && view.reauth_required.unwrap_or(false) && repo.is_none() {
            return Err(broker_code("reauth_required"));
        }
        view.reauth_required = None;
        Ok(view)
    }

    pub async fn unbind(&self, turn: &TurnMeta) -> Result<(), BrokerError> {
        let body = serialize_body(&serde_json::json!({ "turn_id": turn.turn_id }))?;
        self.post_signed("v1/bind/unbind", &turn.turn_id, &body)
            .await?;
        Ok(())
    }

    pub async fn git_handle(&self, turn: &TurnMeta) -> Result<GitHandle, BrokerError> {
        let body = serialize_body(&serde_json::json!({ "turn_id": turn.turn_id }))?;
        let bytes = self
            .post_signed("v1/git/handle", &turn.turn_id, &body)
            .await?;
        let response: WireGitHandle =
            serde_json::from_slice(&bytes).map_err(|_| broker_code("upstream_error"))?;
        let valid = response.handle.len() >= 16
            && response.handle.len() <= 128
            && response
                .handle
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        if !valid || response.expires_in == 0 {
            return Err(broker_code("upstream_error"));
        }
        Ok(GitHandle {
            handle: response.handle,
        })
    }
}

fn serialize_body(value: &Value) -> Result<Vec<u8>, BrokerError> {
    serde_json::to_vec(value).map_err(|_| broker_code("bad_request"))
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BindStartResponse {
    pub url: String,
    pub expires_in: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RepoMode {
    pub repo: String,
    pub mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BindStatusView {
    pub bound: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub login: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reauth_required: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub repos: Vec<RepoMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accessible: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub can_push: Option<bool>,
}

#[derive(Deserialize)]
struct WireGitHandle {
    handle: String,
    expires_in: u64,
}

/// Short-lived git credential handed to the child shell environment only.
/// Deliberately not `Debug` (an accidental log would leak the handle).
pub struct GitHandle {
    pub handle: String,
}

/// Build the HMAC signature header value for a `/v1/*` request. Mirrors the Go
/// broker (`deploy/github-broker/turns.go`).
pub(crate) fn sign_request_header(
    secret: &[u8; 32],
    bot_id: &str,
    turn_id: &str,
    body: &[u8],
    t: i64,
) -> String {
    let body_hex = hex::encode(Sha256::digest(body));
    let payload = format!("{bot_id}\n{turn_id}\n{t}\n{body_hex}");
    let mut mac = Hmac::<Sha256>::new_from_slice(secret).expect("HMAC accepts any key length");
    mac.update(payload.as_bytes());
    format!("t={t},v1={}", hex::encode(mac.finalize().into_bytes()))
}

/// Validate/normalize the optional `repo` tool argument. Empty → `None`;
/// invalid → user-facing error text.
pub fn normalize_repo(repo: Option<&str>) -> Result<Option<String>, String> {
    let Some(repo) = repo else {
        return Ok(None);
    };
    let trimmed = repo.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let invalid = || "Repository must look like `owner/repo`.".to_owned();
    let Some((owner, name)) = trimmed.split_once('/') else {
        return Err(invalid());
    };
    if name.contains('/') || owner.is_empty() || name.is_empty() || trimmed.len() > 200 {
        return Err(invalid());
    }
    for part in [owner, name] {
        if part == "."
            || part == ".."
            || !part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        {
            return Err(invalid());
        }
    }
    Ok(Some(trimmed.to_owned()))
}

fn success_text(text: impl Into<String>) -> CallToolResult {
    CallToolResult::success(vec![ContentBlock::text(text.into())])
}

fn error_text(text: impl Into<String>) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(text.into())])
}

fn error_envelope(err: &BrokerError) -> String {
    serde_json::json!({
        "error": err.code(),
        "message": err.user_message(),
    })
    .to_string()
}

/// `github_bind_start`: start a per-user GitHub connection. DM-only; returns a
/// one-time link. Never asks for or accepts a token in chat.
pub async fn tool_bind_start(client: &GithubClient, meta: &Map<String, Value>) -> CallToolResult {
    let turn = match client.extract_turn_meta(meta) {
        Ok(turn) => turn,
        Err(err) => return error_text(error_envelope(&err)),
    };
    match client.bind_start(&turn).await {
        Ok(response) => success_text(serde_json::to_string(&response).unwrap_or_default()),
        Err(err) => error_text(error_envelope(&err)),
    }
}

/// `github_bind_status`: show the triggering user's GitHub connection state.
pub async fn tool_bind_status(
    client: &GithubClient,
    params: &BindStatusParams,
    meta: &Map<String, Value>,
) -> CallToolResult {
    let repo = match normalize_repo(params.repo.as_deref()) {
        Ok(repo) => repo,
        Err(msg) => return error_text(msg),
    };
    let turn = match client.extract_turn_meta(meta) {
        Ok(turn) => turn,
        Err(err) => return error_text(error_envelope(&err)),
    };
    match client.bind_status(&turn, repo.as_deref()).await {
        Ok(view) => success_text(serde_json::to_string(&view).unwrap_or_default()),
        Err(err) => error_text(error_envelope(&err)),
    }
}

/// `github_unbind`: delete the triggering user's binding.
pub async fn tool_unbind(client: &GithubClient, meta: &Map<String, Value>) -> CallToolResult {
    let turn = match client.extract_turn_meta(meta) {
        Ok(turn) => turn,
        Err(err) => return error_text(error_envelope(&err)),
    };
    match client.unbind(&turn).await {
        Ok(()) => success_text(r#"{"ok":true}"#),
        Err(err) => error_text(error_envelope(&err)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta_map(turn_id: &str, bot_id: &str, is_dm: bool) -> Map<String, Value> {
        serde_json::json!({
            "buzz": {
                "turn_id": turn_id,
                "author": "npub1example",
                "author_hex": "11".repeat(32),
                "channel_id": "chan-1",
                "is_dm": is_dm,
                "bot_id": bot_id,
            }
        })
        .as_object()
        .unwrap()
        .clone()
    }

    fn test_client() -> GithubClient {
        let secret = base64::engine::general_purpose::STANDARD.encode([7u8; 32]);
        GithubClient::from_parts(Some("http://broker:8080"), Some("designer"), Some(&secret))
    }

    #[test]
    fn hmac_golden_vector_matches_go_broker() {
        let secret = [0x42u8; 32];
        let header = sign_request_header(
            &secret,
            "designer",
            "turn-1",
            br#"{"turn_id":"turn-1"}"#,
            1_767_000_000,
        );
        assert_eq!(
            header,
            "t=1767000000,v1=f81047713fec7731d2504450ffba35e8277855ed4cac5ff57c03f9ae05dad4e9"
        );
    }

    #[test]
    fn config_validation_disables_on_partial_or_invalid() {
        assert!(!GithubClient::from_parts(None, None, None).is_configured());
        assert!(!GithubClient::from_parts(Some("http://broker:8080"), None, None).is_configured());
        assert!(
            !GithubClient::from_parts(Some("ftp://broker"), Some("designer"), Some("bad"))
                .is_configured()
        );
        let good_secret = base64::engine::general_purpose::STANDARD.encode([1u8; 32]);
        for bad in [
            "http://:8080",
            "http://broker:8080?x=1",
            "http://broker:8080#frag",
            "http://user:pw@broker:8080",
        ] {
            assert!(
                !GithubClient::from_parts(Some(bad), Some("designer"), Some(&good_secret))
                    .is_configured(),
                "{bad} should be rejected"
            );
        }
        let secret = base64::engine::general_purpose::STANDARD.encode([1u8; 32]);
        let client =
            GithubClient::from_parts(Some("http://broker:8080/"), Some("designer"), Some(&secret));
        assert!(client.is_configured());
        assert_eq!(
            client.proxy_base().as_deref(),
            Some("http://broker:8080/github/git/")
        );
        assert_eq!(client.secret_base64().as_deref(), Some(secret.as_str()));
    }

    #[test]
    fn extract_turn_meta_fails_closed() {
        let client = test_client();
        assert_eq!(
            client.extract_turn_meta(&Map::new()).unwrap_err(),
            BrokerError::NoTurnContext
        );
        assert_eq!(
            client
                .extract_turn_meta(&meta_map("turn-1", "designer", true))
                .unwrap()
                .turn_id,
            "turn-1"
        );
        assert_eq!(
            client
                .extract_turn_meta(&meta_map("turn-1", "librarian", true))
                .unwrap_err(),
            BrokerError::NoTurnContext
        );
        let no_is_dm = serde_json::json!({"buzz":{"turn_id":"t","bot_id":"designer"}})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            client.extract_turn_meta(&no_is_dm).unwrap_err(),
            BrokerError::NoTurnContext
        );
        let disabled = GithubClient::from_parts(None, None, None);
        assert_eq!(
            disabled
                .extract_turn_meta(&meta_map("t", "designer", true))
                .unwrap_err(),
            BrokerError::NotConfigured
        );
    }

    #[test]
    fn error_messages_are_actionable_and_never_echo_payloads() {
        let cases = [
            ("not_bound", "DM me `bind github`"),
            ("reauth_required", "expired"),
            (
                "bind_not_allowed_in_channel",
                "only start GitHub binding in a DM",
            ),
            ("repo_not_allowed", "isn't allowed to touch that repository"),
            ("push_not_allowed", "read-only access"),
            ("repo_not_accessible", "can't access that repository"),
            ("sso_required", "SSO"),
            ("turn_expired", "ask again"),
            ("rate_limited", "Too many GitHub bind requests"),
            ("handle_invalid", "expired"),
            ("app_not_configured", "isn't configured"),
            ("broker_unavailable", "unavailable"),
            ("invalid_signature", "configuration"),
            ("something_new", "GitHub returned an error"),
        ];
        for (code, needle) in cases {
            let msg = broker_code(code).user_message();
            assert!(msg.contains(needle), "{code}: {msg}");
        }
        let sso = BrokerError::Broker {
            code: "sso_required".into(),
            sso_url: Some("https://github.com/orgs/TRADE-3/sso?authorization_request=abc".into()),
        };
        assert!(sso
            .user_message()
            .contains("https://github.com/orgs/TRADE-3/sso"));
        let bad_sso = BrokerError::Broker {
            code: "sso_required".into(),
            sso_url: Some("javascript:alert(1)".into()),
        };
        assert!(!bad_sso.user_message().contains("javascript"));
    }

    #[test]
    fn normalize_repo_accepts_owner_repo_and_rejects_junk() {
        assert_eq!(normalize_repo(None).unwrap(), None);
        assert_eq!(normalize_repo(Some("  ")).unwrap(), None);
        assert_eq!(
            normalize_repo(Some(" TRADE-3/frontend "))
                .unwrap()
                .as_deref(),
            Some("TRADE-3/frontend")
        );
        for bad in [
            "frontend", "a/b/c", "../x", "a/..", "a b/c", "/repo", "owner/",
        ] {
            assert!(normalize_repo(Some(bad)).is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn bind_start_requires_dm_before_contacting_broker() {
        let client = test_client();
        let meta = meta_map("turn-1", "designer", false);
        let result = tool_bind_start(&client, &meta).await;
        assert_eq!(result.is_error, Some(true));
        let text = result.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("bind_not_allowed_in_channel"), "{text}");
        assert!(text.contains("only start GitHub binding in a DM"), "{text}");
    }

    #[tokio::test]
    async fn tool_without_meta_fails_closed() {
        let client = test_client();
        let result = tool_bind_status(&client, &BindStatusParams::default(), &Map::new()).await;
        assert_eq!(result.is_error, Some(true));
        let text = result.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("no_turn_context"), "{text}");
    }

    #[tokio::test]
    async fn tool_when_unconfigured_reports_app_not_configured() {
        let client = GithubClient::from_parts(None, None, None);
        let result = tool_unbind(&client, &meta_map("turn-1", "designer", true)).await;
        assert_eq!(result.is_error, Some(true));
        let text = result.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("app_not_configured"), "{text}");
    }
}
