//! Web search via a SearXNG metasearch instance.
//!
//! SearXNG exposes a JSON API at `GET {base}/search?q=...&format=json`.
//! Note: many instances disable the JSON format by default; the error below
//! tells the user how to enable it (`search.formats: [html, json]` in
//! settings.yml).

use serde::Deserialize;

use super::ToolResult;
use crate::llm::client::{extract_error_message, read_bytes_capped};

pub const DEFAULT_MAX_RESULTS: usize = 5;
pub const MAX_MAX_RESULTS: usize = 10;
pub const DEFAULT_SNIPPET_CHARS: usize = 500;
pub const DEFAULT_TOTAL_CHARS: usize = 8_000;
const MAX_RESPONSE_BYTES: usize = 512 * 1024;

#[derive(Debug, Deserialize)]
struct SearchArgs {
    query: String,
    category: Option<String>,
    max_results: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct SearxResponse {
    #[serde(default)]
    results: Vec<SearxResult>,
}

#[derive(Debug, Deserialize)]
struct SearxResult {
    url: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    content: String,
}

fn fail(name: &str, summary: &str, content: String) -> ToolResult {
    ToolResult {
        ok: false,
        name: name.into(),
        summary: summary.into(),
        content,
    }
}

/// Run a SearXNG search. `base_url` may include no trailing slash
/// (e.g. "http://127.0.0.1:8080" or "http://127.0.0.1:8080/searxng").
pub async fn search(arguments: &str, base_url: Option<&str>) -> ToolResult {
    const NAME: &str = "web_search";
    let args: SearchArgs = match serde_json::from_str(arguments) {
        Ok(a) => a,
        Err(err) => {
            return fail(
                NAME,
                "web_search: invalid arguments",
                format!("error: invalid arguments: {err}"),
            );
        }
    };

    let query = args.query.trim();
    if query.is_empty() {
        return fail(
            NAME,
            "web_search: empty query",
            "error: query must not be empty".into(),
        );
    }
    let Some(base_url) = base_url.map(str::trim).filter(|s| !s.is_empty()) else {
        return fail(
            NAME,
            "web_search: not configured",
            "error: no SearXNG base URL configured. Set SEARXNG_URL, the SearXNG URL field in the UI, or agent config searxng_base_url.".into(),
        );
    };
    let base = base_url.trim_end_matches('/');
    let base_with_slash = format!("{base}/");
    let parsed = match url::Url::parse(&base_with_slash) {
        Ok(u) => u,
        Err(err) => {
            return fail(
                NAME,
                "web_search: invalid base url",
                format!("error: invalid SearXNG base URL '{base}': {err}"),
            );
        }
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return fail(
            NAME,
            "web_search: unsupported url scheme",
            "error: SearXNG base URL must be http/https".into(),
        );
    }

    let max_results = args
        .max_results
        .unwrap_or(DEFAULT_MAX_RESULTS)
        .min(MAX_MAX_RESULTS);
    // Join against a base that ends with '/' so `.../searxng` becomes `.../searxng/search`.
    let mut url = match parsed.join("search") {
        Ok(u) => u,
        Err(err) => {
            return fail(
                NAME,
                "web_search: invalid base url",
                format!("error: {err}"),
            );
        }
    };
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("q", query);
        pairs.append_pair("format", "json");
        if let Some(cat) = args
            .category
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            pairs.append_pair("categories", cat);
        }
    }

    let client = match reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(10))
        .timeout(std::time::Duration::from_secs(30))
        .redirect(reqwest::redirect::Policy::limited(5))
        .user_agent("llama-studio/0.1")
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return fail(
                NAME,
                "web_search: client error",
                format!("error: failed to build HTTP client: {err}"),
            );
        }
    };

    let response = match client.get(url.clone()).send().await {
        Ok(r) => r,
        Err(err) => {
            return fail(
                NAME,
                "web_search: request failed",
                format!("error: request to {base} failed: {err}"),
            );
        }
    };
    let status = response.status();
    let (bytes, truncated) = match read_bytes_capped(response, MAX_RESPONSE_BYTES).await {
        Ok(v) => v,
        Err(err) => {
            return fail(
                NAME,
                &format!("web_search: read failed ({status})"),
                format!("error: failed to read response body: {err}"),
            );
        }
    };
    let body = String::from_utf8_lossy(&bytes).to_string();
    if !status.is_success() {
        let detail = extract_error_message(&body);
        let hint = if status.as_u16() == 403 {
            "\nhint: if this is SearXNG, enable the JSON format (settings.yml: search.formats: [html, json])."
        } else {
            ""
        };
        let snippet: String = detail.chars().take(1200).collect();
        return fail(
            NAME,
            &format!("web_search: HTTP {status}"),
            format!("error: SearXNG returned {status}{hint}\n{snippet}"),
        );
    }

    let parsed_resp: SearxResponse = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(err) => {
            let snippet: String = body.chars().take(500).collect();
            let trunc_note = if truncated {
                " (response was truncated)"
            } else {
                ""
            };
            return fail(
                NAME,
                "web_search: bad JSON response",
                format!(
                    "error: could not parse SearXNG JSON response{trunc_note}: {err}\nbody: {snippet}"
                ),
            );
        }
    };

    if parsed_resp.results.is_empty() {
        return ToolResult {
            ok: true,
            name: NAME.into(),
            summary: "web_search: 0 results".into(),
            content: format!("query: {query}\nno results"),
        };
    }

    let mut out = format!("query: {query}\nresults:\n");
    let mut total = 0usize;
    let mut shown = 0usize;
    for r in parsed_resp.results.iter().take(max_results) {
        let mut snippet = r.content.trim().to_string();
        if snippet.chars().count() > DEFAULT_SNIPPET_CHARS {
            let cut: String = snippet.chars().take(DEFAULT_SNIPPET_CHARS).collect();
            snippet = format!("{cut}…");
        }
        let entry = format!(
            "{}. {} <{}>\n{}\n\n",
            shown + 1,
            r.title.trim(),
            r.url,
            snippet
        );
        if total + entry.chars().count() > DEFAULT_TOTAL_CHARS && shown > 0 {
            out.push_str("[truncated]\n");
            break;
        }
        out.push_str(&entry);
        total += entry.chars().count();
        shown += 1;
    }

    ToolResult {
        ok: true,
        name: NAME.into(),
        summary: format!("web_search: {shown} result(s)"),
        content: out,
    }
}
