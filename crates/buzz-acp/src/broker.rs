//! GitHub Broker client for the ACP harness (M1 — harness identity).
//!
//! The harness registers each real user turn with the broker
//! (`POST /v1/turns`) and attaches the same identity as `_meta.buzz` on
//! `session/prompt`. The broker resolves whose GitHub token a tool call may
//! use from this harness-supplied turn record; the model never supplies or
//! sees an identity. See `docs/github-broker.md` in
//! `favoritemedium/tr3-buzz-deploy-management`.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256};

/// Extra lease added to the registration TTL so a long (but bounded) turn does
/// not expire its broker turn mid-flight.
pub(crate) const TURN_TTL_SLACK_SECS: u64 = 300;

/// Total time budget for one best-effort `POST /v1/turns` call. A slow or
/// unreachable broker must never stall replies.
const REGISTER_TIMEOUT: Duration = Duration::from_millis(1500);
const REGISTER_CONNECT_TIMEOUT: Duration = Duration::from_millis(300);

/// Per-turn identity attached to `session/prompt._meta.buzz` and registered
/// with the broker as `/v1/turns`. Built only from harness-observed admission
/// metadata, never from prompt text or model output.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(crate) struct TurnMeta {
    pub turn_id: String,
    /// NIP-19 `npub1…` form of `author_hex` (what the broker stores).
    pub author: String,
    /// Effective author pubkey from the inbound author gate (hex).
    pub author_hex: String,
    pub channel_id: String,
    pub is_dm: bool,
    pub bot_id: String,
}

impl TurnMeta {
    /// Build turn meta from the admission trigger. Returns `None` (fail closed,
    /// omit `_meta` and skip registration) when the trigger author is not a
    /// valid 32-byte hex pubkey.
    pub(crate) fn from_trigger(
        turn_id: &str,
        trigger: &crate::queue::TurnTrigger,
        channel_id: uuid::Uuid,
        is_dm: bool,
        bot_id: &str,
    ) -> Option<Self> {
        use nostr::{PublicKey, ToBech32};
        let pk = PublicKey::from_hex(&trigger.author_hex).ok()?;
        let author = pk.to_bech32().ok()?;
        Some(Self {
            turn_id: turn_id.to_owned(),
            author,
            author_hex: trigger.author_hex.clone(),
            channel_id: channel_id.to_string(),
            is_dm,
            bot_id: bot_id.to_owned(),
        })
    }
}

/// Validated `GITHUB_BROKER_*` configuration. Secret material is omitted from
/// `Debug` output.
#[derive(Clone)]
pub(crate) struct BrokerConfig {
    base_url: url::Url,
    pub bot_id: String,
    hmac_secret: [u8; 32],
    http: reqwest::Client,
    register_timeout: Duration,
}

impl std::fmt::Debug for BrokerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrokerConfig")
            .field("base_url", &self.base_url.as_str())
            .field("bot_id", &self.bot_id)
            .field("hmac_secret", &"<redacted>")
            .finish()
    }
}

fn valid_bot_id(id: &str) -> bool {
    let mut chars = id.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphanumeric() => {}
        _ => return false,
    }
    id.len() <= 64 && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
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

impl BrokerConfig {
    /// Parse the three `GITHUB_BROKER_*` values. All absent/empty disables the
    /// feature (`Ok(None)`); a partial or invalid set is a configuration error
    /// so a broken setup fails closed at startup instead of silently skipping
    /// identity registration.
    pub(crate) fn from_parts(
        url: Option<&str>,
        bot_id: Option<&str>,
        secret_b64: Option<&str>,
    ) -> Result<Option<Self>, String> {
        let url = url.map(str::trim).filter(|s| !s.is_empty());
        let bot_id = bot_id.map(str::trim).filter(|s| !s.is_empty());
        let secret = secret_b64.map(str::trim).filter(|s| !s.is_empty());
        let present = usize::from(url.is_some())
            + usize::from(bot_id.is_some())
            + usize::from(secret.is_some());
        if present == 0 {
            return Ok(None);
        }
        if present != 3 {
            return Err(
                "GITHUB_BROKER_URL, GITHUB_BROKER_BOT_ID and GITHUB_BROKER_HMAC_SECRET must be set together"
                    .into(),
            );
        }
        let url = url.expect("checked present");
        let bot_id = bot_id.expect("checked present");
        let secret = secret.expect("checked present");

        if !valid_bot_id(bot_id) {
            return Err(format!(
                "GITHUB_BROKER_BOT_ID must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}} (got {} chars)",
                bot_id.len()
            ));
        }
        let parsed = url::Url::parse(url)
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
        if !normalized.ends_with('/') {
            normalized.push('/');
        }
        let base_url = url::Url::parse(&normalized)
            .map_err(|e| format!("GITHUB_BROKER_URL normalization failed: {e}"))?;
        let hmac_secret = decode_hmac_secret(secret)?;
        let http = buzz_core::http::client_builder()
            .connect_timeout(REGISTER_CONNECT_TIMEOUT)
            .timeout(REGISTER_TIMEOUT)
            .no_proxy()
            .build()
            .map_err(|e| format!("failed to build GitHub broker HTTP client: {e}"))?;

        Ok(Some(Self {
            base_url,
            bot_id: bot_id.to_owned(),
            hmac_secret,
            http,
            register_timeout: REGISTER_TIMEOUT,
        }))
    }

    pub(crate) fn base_url(&self) -> String {
        self.base_url.as_str().trim_end_matches('/').to_owned()
    }

    pub(crate) fn hmac_secret_base64(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(self.hmac_secret)
    }

    /// Best-effort registration of a turn with the broker. Callers log failures
    /// and continue the prompt; M2 tools fail closed if no turn is registered.
    pub(crate) async fn register_turn(
        &self,
        meta: &TurnMeta,
        ttl_seconds: u64,
    ) -> Result<(), String> {
        #[derive(serde::Serialize)]
        struct TurnBody<'a> {
            turn_id: &'a str,
            npub: &'a str,
            channel_id: &'a str,
            is_dm: bool,
            ttl_seconds: u64,
        }

        let body = serde_json::to_vec(&TurnBody {
            turn_id: &meta.turn_id,
            npub: &meta.author,
            channel_id: &meta.channel_id,
            is_dm: meta.is_dm,
            ttl_seconds,
        })
        .map_err(|e| format!("failed to serialize turn registration: {e}"))?;
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| format!("system clock before unix epoch: {e}"))?
            .as_secs() as i64;
        let signature =
            sign_request_header(&self.hmac_secret, &self.bot_id, &meta.turn_id, &body, t);
        let url = self
            .base_url
            .join("v1/turns")
            .map_err(|e| format!("failed to build broker turns URL: {e}"))?;
        let request = self
            .http
            .post(url)
            .header("Content-Type", "application/json")
            .header("X-Buzz-Bot", &self.bot_id)
            .header("X-Buzz-Turn", &meta.turn_id)
            .header("X-Buzz-Signature", signature)
            .body(body);
        let response = tokio::time::timeout(self.register_timeout, request.send())
            .await
            .map_err(|_| {
                format!(
                    "broker registration timed out after {:?}",
                    self.register_timeout
                )
            })?
            .map_err(|e| format!("broker registration request failed: {e}"))?;
        if response.status() == reqwest::StatusCode::NO_CONTENT {
            Ok(())
        } else {
            Err(format!(
                "broker registration returned HTTP {}",
                response.status().as_u16()
            ))
        }
    }
}

/// Build the HMAC signature header value for a `/v1/*` request.
///
/// Input: `bot_id + "\n" + turn_id + "\n" + t + "\n" + sha256hex(raw_body)`,
/// HMAC-SHA256 with the base64-decoded 32-byte bot secret. Mirrors the Go
/// broker (`deploy/github-broker/turns.go`).
pub(crate) fn sign_request_header(
    secret: &[u8; 32],
    bot_id: &str,
    turn_id: &str,
    body: &[u8],
    t: i64,
) -> String {
    let payload = signature_payload(bot_id, turn_id, t, body);
    let mut mac = Hmac::<Sha256>::new_from_slice(secret).expect("HMAC accepts any key length");
    mac.update(payload.as_bytes());
    format!("t={t},v1={}", hex::encode(mac.finalize().into_bytes()))
}

fn signature_payload(bot_id: &str, turn_id: &str, t: i64, body: &[u8]) -> String {
    let body_hex = hex::encode(Sha256::digest(body));
    format!("{bot_id}\n{turn_id}\n{t}\n{body_hex}")
}

/// True for environment variable names whose value must never appear in wire
/// debug/observer logs.
fn is_secret_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper == "BUZZ_AUTH_TAG"
        || ["_KEY", "_SECRET", "_TOKEN", "_PASSWORD"]
            .iter()
            .any(|suffix| upper.ends_with(suffix))
}

/// Redact secret environment values from an outbound ACP JSON-RPC message
/// before it is written to debug logs. Only `params.mcpServers[*].env[*]`
/// entries whose name looks secret are masked; everything else is preserved.
pub(crate) fn redact_wire_value(value: &mut serde_json::Value) {
    if let Some(servers) = value
        .pointer_mut("/params/mcpServers")
        .and_then(|v| v.as_array_mut())
    {
        for server in servers {
            if let Some(env) = server.get_mut("env").and_then(|v| v.as_array_mut()) {
                for entry in env {
                    let is_secret = entry
                        .get("name")
                        .and_then(|v| v.as_str())
                        .is_some_and(is_secret_env_name);
                    if is_secret {
                        if let Some(obj) = entry.as_object_mut() {
                            obj.insert(
                                "value".to_owned(),
                                serde_json::Value::String("<redacted>".to_owned()),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_golden_vector_matches_go_broker() {
        // Same fixed vector as `TestTurnHMACVerification` in
        // deploy/github-broker/turns_test.go.
        let secret = [0x42u8; 32];
        let body = br#"{"turn_id":"turn-1"}"#;
        let header = sign_request_header(&secret, "designer", "turn-1", body, 1_767_000_000);
        assert_eq!(
            header,
            "t=1767000000,v1=f81047713fec7731d2504450ffba35e8277855ed4cac5ff57c03f9ae05dad4e9"
        );
    }

    #[test]
    fn hmac_signing_covers_every_input() {
        let secret = [0x42u8; 32];
        let base = sign_request_header(&secret, "designer", "turn-1", br#"{"a":1}"#, 100);
        assert_ne!(
            base,
            sign_request_header(&secret, "librarian", "turn-1", br#"{"a":1}"#, 100)
        );
        assert_ne!(
            base,
            sign_request_header(&secret, "designer", "turn-2", br#"{"a":1}"#, 100)
        );
        assert_ne!(
            base,
            sign_request_header(&secret, "designer", "turn-1", br#"{"a":2}"#, 100)
        );
        assert_ne!(
            base,
            sign_request_header(&secret, "designer", "turn-1", br#"{"a":1}"#, 101)
        );
        assert_ne!(
            base,
            sign_request_header(&[0x43u8; 32], "designer", "turn-1", br#"{"a":1}"#, 100)
        );
    }

    #[test]
    fn decode_hmac_secret_accepts_padded_and_raw_standard_base64() {
        let bytes = [7u8; 32];
        let padded = base64::engine::general_purpose::STANDARD.encode(bytes);
        let raw = padded.trim_end_matches('=');
        assert_eq!(decode_hmac_secret(&padded).unwrap(), bytes);
        assert_eq!(decode_hmac_secret(raw).unwrap(), bytes);
        assert_eq!(decode_hmac_secret(&format!("  {raw}\n")).unwrap(), bytes);
    }

    #[test]
    fn decode_hmac_secret_rejects_bad_values() {
        assert!(decode_hmac_secret("").is_err());
        assert!(decode_hmac_secret("CHANGE_ME_BASE64_32_BYTES").is_err());
        assert!(decode_hmac_secret("not-base64!!!").is_err());
        let short = base64::engine::general_purpose::STANDARD.encode([1u8; 31]);
        let long = base64::engine::general_purpose::STANDARD.encode([1u8; 33]);
        assert!(decode_hmac_secret(&short).is_err());
        assert!(decode_hmac_secret(&long).is_err());
    }

    #[test]
    fn from_parts_disabled_when_all_absent_or_empty() {
        assert!(BrokerConfig::from_parts(None, None, None)
            .unwrap()
            .is_none());
        assert!(BrokerConfig::from_parts(Some(""), Some(" "), Some(""))
            .unwrap()
            .is_none());
    }

    #[test]
    fn from_parts_rejects_partial_or_invalid_values() {
        let secret = base64::engine::general_purpose::STANDARD.encode([1u8; 32]);
        assert!(BrokerConfig::from_parts(Some("http://broker:8080"), None, None).is_err());
        assert!(
            BrokerConfig::from_parts(Some("http://broker:8080"), Some("designer"), None).is_err()
        );
        assert!(
            BrokerConfig::from_parts(Some("ftp://broker"), Some("designer"), Some(&secret))
                .is_err()
        );
        assert!(
            BrokerConfig::from_parts(Some("http://broker"), Some("-bad"), Some(&secret)).is_err()
        );
        assert!(
            BrokerConfig::from_parts(Some("http://broker"), Some("designer"), Some("bad")).is_err()
        );
        assert!(BrokerConfig::from_parts(
            Some("http://user:pw@broker"),
            Some("designer"),
            Some(&secret)
        )
        .is_err());
    }

    #[test]
    fn from_parts_normalizes_url_and_redacts_debug() {
        let secret = base64::engine::general_purpose::STANDARD.encode([9u8; 32]);
        let cfg =
            BrokerConfig::from_parts(Some("http://broker:8080"), Some("designer"), Some(&secret))
                .unwrap()
                .unwrap();
        assert_eq!(cfg.base_url(), "http://broker:8080");
        assert_eq!(cfg.base_url(), "http://broker:8080");
        assert_eq!(cfg.hmac_secret_base64(), secret);
        let debug = format!("{cfg:?}");
        assert!(debug.contains("designer"));
        assert!(debug.contains("<redacted>"));
        assert!(!debug.contains(&secret));
    }

    #[test]
    fn turn_meta_from_trigger_needs_valid_hex_author() {
        let trigger = crate::queue::TurnTrigger {
            author_hex: "11".repeat(32),
            is_dm: true,
        };
        let channel = uuid::Uuid::new_v4();
        let meta = TurnMeta::from_trigger("turn-1", &trigger, channel, false, "designer").unwrap();
        assert_eq!(meta.turn_id, "turn-1");
        assert!(meta.author.starts_with("npub1"));
        assert_eq!(meta.author_hex, trigger.author_hex);
        assert_eq!(meta.channel_id, channel.to_string());
        assert!(!meta.is_dm);
        assert_eq!(meta.bot_id, "designer");

        let bad = crate::queue::TurnTrigger {
            author_hex: "zz".into(),
            is_dm: true,
        };
        assert!(TurnMeta::from_trigger("turn-1", &bad, channel, true, "designer").is_none());
    }

    #[test]
    fn redact_wire_value_masks_only_secret_env_values() {
        let mut msg = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": {
                "cwd": "/workspace",
                "mcpServers": [{
                    "name": "buzz-dev-mcp",
                    "command": "buzz-dev-mcp",
                    "args": [],
                    "env": [
                        {"name": "BUZZ_RELAY_URL", "value": "ws://relay"},
                        {"name": "BUZZ_PRIVATE_KEY", "value": "nsec-super-secret"},
                        {"name": "GITHUB_BROKER_HMAC_SECRET", "value": "hmac-super-secret"},
                        {"name": "BUZZ_AUTH_TAG", "value": "auth-tag-secret"},
                        {"name": "GITHUB_BROKER_BOT_ID", "value": "designer"}
                    ]
                }]
            }
        });
        redact_wire_value(&mut msg);
        let env = msg["params"]["mcpServers"][0]["env"].as_array().unwrap();
        assert_eq!(env[0]["value"], "ws://relay");
        assert_eq!(env[1]["value"], "<redacted>");
        assert_eq!(env[2]["value"], "<redacted>");
        assert_eq!(env[3]["value"], "<redacted>");
        assert_eq!(env[4]["value"], "designer");
    }
}
