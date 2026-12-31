use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};

use serde::Deserialize;

use super::ToolResult;
use crate::llm::client::read_bytes_capped;

pub const DEFAULT_MAX_CHARS: usize = 20_000;
pub const MAX_MAX_CHARS: usize = 60_000;
pub const MAX_BYTES: usize = 512_000;
const MAX_REDIRECTS: usize = 5;

#[derive(Debug, Deserialize)]
struct WebFetchArgs {
    url: String,
    max_chars: Option<usize>,
}

pub async fn fetch(arguments: &str) -> ToolResult {
    let args: WebFetchArgs = match serde_json::from_str(arguments) {
        Ok(a) => a,
        Err(err) => {
            return ToolResult {
                ok: false,
                name: "web_fetch".into(),
                summary: "web_fetch: invalid arguments".into(),
                content: format!("error: invalid arguments: {err}"),
            };
        }
    };

    let url = args.url.trim();
    let mut parsed = match url::Url::parse(url) {
        Ok(u) => u,
        Err(err) => {
            return ToolResult {
                ok: false,
                name: "web_fetch".into(),
                summary: "web_fetch: invalid url".into(),
                content: format!("error: invalid url: {err}"),
            };
        }
    };
    if let Err(msg) = validate_public_http_url(&parsed).await {
        return ToolResult {
            ok: false,
            name: "web_fetch".into(),
            summary: "web_fetch: blocked url".into(),
            content: msg,
        };
    }

    let max_chars = args
        .max_chars
        .unwrap_or(DEFAULT_MAX_CHARS)
        .min(MAX_MAX_CHARS);
    let client = match reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(10))
        .timeout(std::time::Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::none())
        .user_agent("llama-studio/0.1")
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return ToolResult {
                ok: false,
                name: "web_fetch".into(),
                summary: "web_fetch: client error".into(),
                content: format!("error: failed to build HTTP client: {err}"),
            };
        }
    };

    let mut redirects = 0usize;
    let response = loop {
        let resp = match client.get(parsed.clone()).send().await {
            Ok(r) => r,
            Err(err) => {
                return ToolResult {
                    ok: false,
                    name: "web_fetch".into(),
                    summary: "web_fetch: request failed".into(),
                    content: format!("error: request failed: {err}"),
                };
            }
        };
        if resp.status().is_redirection() {
            if redirects >= MAX_REDIRECTS {
                return ToolResult {
                    ok: false,
                    name: "web_fetch".into(),
                    summary: "web_fetch: too many redirects".into(),
                    content: format!("error: too many redirects (limit {MAX_REDIRECTS})"),
                };
            }
            let Some(location) = resp.headers().get(reqwest::header::LOCATION) else {
                return ToolResult {
                    ok: false,
                    name: "web_fetch".into(),
                    summary: "web_fetch: redirect missing location".into(),
                    content: "error: redirect response missing Location header".into(),
                };
            };
            let location = match location.to_str() {
                Ok(v) => v,
                Err(_) => {
                    return ToolResult {
                        ok: false,
                        name: "web_fetch".into(),
                        summary: "web_fetch: invalid redirect".into(),
                        content: "error: redirect Location header was not valid UTF-8".into(),
                    };
                }
            };
            let next = match parsed.join(location) {
                Ok(u) => u,
                Err(err) => {
                    return ToolResult {
                        ok: false,
                        name: "web_fetch".into(),
                        summary: "web_fetch: invalid redirect".into(),
                        content: format!("error: invalid redirect URL: {err}"),
                    };
                }
            };
            if let Err(msg) = validate_public_http_url(&next).await {
                return ToolResult {
                    ok: false,
                    name: "web_fetch".into(),
                    summary: "web_fetch: blocked redirect".into(),
                    content: msg,
                };
            }
            parsed = next;
            redirects += 1;
            continue;
        }
        break resp;
    };

    let status = response.status();
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let (bytes, body_truncated) = match read_bytes_capped(response, MAX_BYTES).await {
        Ok(v) => v,
        Err(err) => {
            return ToolResult {
                ok: false,
                name: "web_fetch".into(),
                summary: format!("web_fetch: read failed ({status})"),
                content: format!("error: failed to read response body: {err}"),
            };
        }
    };

    let mut body = bytes_to_text(&bytes, &content_type);
    if body_truncated {
        body.push_str("\n[truncated: response body exceeded byte limit]");
    }
    if body.chars().count() > max_chars {
        body = body.chars().take(max_chars).collect::<String>();
        body.push_str("\n[truncated]");
    }

    let ok = status.is_success();
    let summary = format!("web_fetch: {status}");
    let content =
        format!("url: {parsed}\nstatus: {status}\ncontent_type: {content_type}\n\n{body}");
    ToolResult {
        ok,
        name: "web_fetch".into(),
        summary,
        content,
    }
}

async fn validate_public_http_url(url: &url::Url) -> Result<(), String> {
    match url.scheme() {
        "http" | "https" => {}
        _ => return Err("error: only http/https URLs are allowed".into()),
    }
    let Some(host) = url.host_str() else {
        return Err("error: URL is missing a host".into());
    };
    let host_lower = host.trim_end_matches('.').to_ascii_lowercase();
    if is_blocked_hostname(&host_lower) {
        return Err(format!(
            "error: blocked host '{host}'. web_fetch only allows public http/https URLs (localhost/private/link-local targets are blocked for safety)."
        ));
    }

    if let Ok(ip) = host_lower.parse::<IpAddr>() {
        if is_blocked_ip(ip) {
            return Err(format!(
                "error: blocked IP address '{ip}'. web_fetch only allows public http/https URLs."
            ));
        }
        return Ok(());
    }

    let port = url.port_or_known_default().unwrap_or(443);
    let addrs =
        tokio::task::spawn_blocking(move || format!("{host_lower}:{port}").to_socket_addrs())
            .await
            .map_err(|e| format!("error: failed to resolve host: {e}"))?
            .map_err(|e| format!("error: failed to resolve host: {e}"))?;

    let mut saw_any = false;
    for addr in addrs {
        saw_any = true;
        if is_blocked_ip(addr.ip()) {
            return Err(format!(
                "error: blocked host '{}' because it resolves to non-public address {}.",
                url.host_str().unwrap_or_default(),
                addr.ip()
            ));
        }
    }
    if !saw_any {
        return Err("error: host did not resolve to any address".into());
    }
    Ok(())
}

fn is_blocked_hostname(host: &str) -> bool {
    matches!(
        host,
        "localhost" | "localhost.localdomain" | "metadata.google.internal"
    ) || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".home.arpa")
}

fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => is_blocked_ipv6(v6),
    }
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_multicast()
        || ip.is_documentation()
        // 0.0.0.0/8, shared address space 100.64.0.0/10, benchmarking 198.18.0.0/15, reserved
        || ip.octets()[0] == 0
        || (ip.octets()[0] == 100 && (64..=127).contains(&ip.octets()[1]))
        || (ip.octets()[0] == 198 && (18..=19).contains(&ip.octets()[1]))
        || ip.octets()[0] >= 240
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_blocked_ipv4(v4);
    }
    ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || ip.is_unique_local()
        || ip.is_unicast_link_local()
        // documentation 2001:db8::/32
        || (ip.segments()[0] == 0x2001 && ip.segments()[1] == 0x0db8)
}

fn bytes_to_text(bytes: &[u8], content_type: &str) -> String {
    let raw = String::from_utf8_lossy(bytes).to_string();
    if content_type.contains("text/html") || looks_like_html(&raw) {
        html_to_text(&raw)
    } else {
        raw
    }
}

fn looks_like_html(s: &str) -> bool {
    let lower = s.trim_start().to_ascii_lowercase();
    lower.starts_with("<!doctype html") || lower.starts_with("<html") || lower.contains("<body")
}

fn html_to_text(html: &str) -> String {
    // Minimal dependency-free HTML to text: drop script/style blocks, strip tags,
    // decode a few entities, and collapse whitespace. Good enough for v1 fetch.
    let mut s = html.to_string();
    for tag in ["script", "style", "noscript"] {
        s = remove_tag_blocks(&s, tag);
    }
    let mut out = String::with_capacity(s.len().min(32_000));
    let mut in_tag = false;
    let mut last_was_space = false;
    for ch in s.chars() {
        match ch {
            '<' => {
                in_tag = true;
                if !last_was_space {
                    out.push('\n');
                    last_was_space = true;
                }
            }
            '>' => in_tag = false,
            _ if in_tag => {}
            _ => {
                let c = if ch.is_whitespace() { ' ' } else { ch };
                if c == ' ' {
                    if !last_was_space {
                        out.push(' ');
                        last_was_space = true;
                    }
                } else {
                    out.push(c);
                    last_was_space = false;
                }
            }
        }
    }
    decode_entities(&out)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn remove_tag_blocks(input: &str, tag: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let rest_lower = &lower[i..];
        if let Some(pos) = rest_lower.find(&open) {
            let pos = i + pos;
            out.push_str(&input[i..pos]);
            let after_open = pos + open.len();
            let rest_lower2 = &lower[after_open..];
            if let Some(end) = rest_lower2.find(&close) {
                i = after_open + end + close.len();
                continue;
            } else {
                // Unclosed; drop the rest.
                return out;
            }
        } else {
            out.push_str(&input[i..]);
            break;
        }
    }
    out
}

fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_private_and_local_ips() {
        assert!(is_blocked_ip("127.0.0.1".parse().unwrap()));
        assert!(is_blocked_ip("10.0.0.1".parse().unwrap()));
        assert!(is_blocked_ip("192.168.1.2".parse().unwrap()));
        assert!(is_blocked_ip("169.254.169.254".parse().unwrap()));
        assert!(is_blocked_ip("::1".parse().unwrap()));
        assert!(is_blocked_ip("fc00::1".parse().unwrap()));
        assert!(!is_blocked_ip("93.184.216.34".parse().unwrap()));
    }

    #[test]
    fn blocks_local_hostnames() {
        assert!(is_blocked_hostname("localhost"));
        assert!(is_blocked_hostname("foo.localhost"));
        assert!(is_blocked_hostname("printer.local"));
        assert!(!is_blocked_hostname("example.com"));
    }
}
