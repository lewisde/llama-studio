use std::time::Duration;

use futures::channel::mpsc;
use futures::{SinkExt, StreamExt};
use reqwest::header::{ACCEPT, CONTENT_TYPE};
use serde::Deserialize;

use super::stream::{SseEvent, SseParser};
use super::types::{ChatMessage, ToolDefinition};

#[derive(Debug, Clone)]
pub struct LlmClient {
    pub(crate) http: reqwest::Client,
    pub base_url: String,
    pub model: String,
}

#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("http error: {0}")]
    Http(String),
    #[error("http status {status}: {body}")]
    Status { status: u16, body: String },
}

impl LlmClient {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            // Per-read idle timeout (applies to headers and resets on every body
            // frame). Unlike `.timeout(...)`, this does NOT cap total generation
            // length, so long thinking/streaming responses are never cut off.
            .read_timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| LlmError::Http(e.to_string()))?;
        Ok(Self {
            http,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
        })
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    pub async fn list_models(&self) -> Result<Vec<String>, LlmError> {
        let fut = async {
            let resp = self
                .http
                .get(self.url("/models"))
                .send()
                .await
                .map_err(|e| LlmError::Http(e.to_string()))?;
            let status = resp.status();
            let (bytes, truncated) = read_bytes_capped(resp, 4 * 1024 * 1024)
                .await
                .map_err(|e| LlmError::Http(e.to_string()))?;
            let body = String::from_utf8_lossy(&bytes).to_string();
            if !status.is_success() {
                let msg = extract_error_message(&body);
                return Err(LlmError::Status {
                    status: status.as_u16(),
                    body: msg,
                });
            }
            if truncated {
                return Err(LlmError::Http("models response exceeded size limit".into()));
            }
            let parsed: ModelsResponse = serde_json::from_str(&body)
                .map_err(|e| LlmError::Http(format!("invalid /models JSON: {e}")))?;
            // Dedupe: prefer preset entries over cache-discovered duplicates.
            let mut out: Vec<String> = Vec::new();
            let mut seen_exact = std::collections::HashSet::new();
            let mut seen_norm = std::collections::HashSet::new();
            // First pass: presets.
            for m in &parsed.data {
                if m.source.as_deref() != Some("preset") {
                    continue;
                }
                if !seen_exact.insert(m.id.clone()) {
                    continue;
                }
                seen_norm.insert(normalize_model_id_for_dedupe(&m.id));
                out.push(m.id.clone());
            }
            // Second pass: non-presets (cache/etc), skipping normalized duplicates.
            for m in &parsed.data {
                if m.source.as_deref() == Some("preset") {
                    continue;
                }
                if !seen_exact.insert(m.id.clone()) {
                    continue;
                }
                let norm = normalize_model_id_for_dedupe(&m.id);
                if !seen_norm.insert(norm) {
                    continue;
                }
                out.push(m.id.clone());
            }
            Ok(out)
        };
        tokio::time::timeout(Duration::from_secs(30), fut)
            .await
            .map_err(|_| LlmError::Http("timed out after 30s listing models".into()))?
    }

    /// Stream chat completions. Returns a receiver of SSE events and an abort handle.
    ///
    /// Fatal request/HTTP/stream failures are delivered as `SseEvent::Error`.
    /// Dropping the receiver or aborting `AbortHandle` cancels the HTTP request.
    pub fn chat_completions_stream(
        &self,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        temperature: Option<f32>,
    ) -> (mpsc::UnboundedReceiver<SseEvent>, tokio::task::AbortHandle) {
        let (mut tx, rx) = mpsc::unbounded();
        let http = self.http.clone();
        let url = self.url("/chat/completions");
        let model = self.model.clone();
        let handle_rt = tokio::runtime::Handle::try_current()
            .unwrap_or_else(|_| crate::shared_tokio_runtime().handle().clone());
        let join = handle_rt.spawn(async move {
            let mut body = serde_json::json!({
                "model": model,
                "messages": messages,
                "stream": true,
                "cache_prompt": true,
                "stream_options": {"include_usage": true},
            });
            if !tools.is_empty() {
                body["tools"] = serde_json::to_value(&tools).unwrap_or_default();
            }
            if let Some(t) = temperature {
                body["temperature"] = serde_json::json!(t);
            }
            let resp = match http
                .post(url)
                .header(CONTENT_TYPE, "application/json")
                .header(ACCEPT, "text/event-stream")
                .json(&body)
                .send()
                .await
            {
                Ok(r) => r,
                Err(err) => {
                    let hint = if err.is_timeout() {
                        " (timed out waiting for server response — model may still be loading)"
                    } else if err.is_connect() {
                        " (could not connect — is llama-server running and listening at this base URL?)"
                    } else {
                        ""
                    };
                    let _ = tx.send(SseEvent::Error(format!("request error: {err}{hint}"))).await;
                    return;
                }
            };
            if !resp.status().is_success() {
                let status = resp.status();
                let (bytes, _) = read_bytes_capped(resp, 64 * 1024).await.unwrap_or_default();
                let body_text = String::from_utf8_lossy(&bytes);
                let detail = extract_error_message(&body_text);
                let _ = tx.send(SseEvent::Error(format!("HTTP {}: {detail}", status.as_u16()))).await;
                return;
            }
            let mut stream = resp.bytes_stream();
            let mut parser = SseParser::default();
            let mut saw_finish_reason = false;
            while let Some(chunk) = stream.next().await {
                match chunk {
                    Ok(bytes) => {
                        for ev in parser.push(&bytes) {
                            let done = matches!(ev, SseEvent::Done);
                            if let SseEvent::Chunk(c) = &ev
                                && c.choices.iter().any(|ch| ch.finish_reason.is_some())
                            {
                                saw_finish_reason = true;
                            }
                            if tx.send(ev).await.is_err() {
                                return;
                            }
                            if done {
                                return;
                            }
                        }
                        if parser.is_done() {
                            return;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(SseEvent::Error(format!("stream interrupted: {err}"))).await;
                        return;
                    }
                }
            }
            // Stream ended (EOF) without `data: [DONE]`.
            if saw_finish_reason {
                // Tolerate gateways that close cleanly right after finish_reason.
                let _ = tx.send(SseEvent::Done).await;
            } else {
                let _ = tx
                    .send(SseEvent::Error("stream closed unexpectedly before completion (no finish_reason or [DONE])".into()))
                    .await;
            }
        });
        (rx, join.abort_handle())
    }
}

/// Read at most `max_bytes` of a response body by streaming chunks and dropping
/// the stream once the cap is reached (never buffers the whole body first).
pub(crate) async fn read_bytes_capped(
    response: reqwest::Response,
    max_bytes: usize,
) -> Result<(Vec<u8>, bool), reqwest::Error> {
    let mut stream = response.bytes_stream();
    let mut buf = Vec::with_capacity(max_bytes.min(64 * 1024));
    let mut truncated = false;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if buf.len() + chunk.len() > max_bytes {
            let remaining = max_bytes.saturating_sub(buf.len());
            buf.extend_from_slice(&chunk[..remaining.min(chunk.len())]);
            truncated = true;
            break;
        }
        buf.extend_from_slice(&chunk);
    }
    Ok((buf, truncated))
}

/// Extract a concise, human-readable message from an OpenAI-style error body.
pub(crate) fn extract_error_message(body: &str) -> String {
    #[derive(Deserialize)]
    struct ErrorEnvelope {
        #[serde(default)]
        error: Option<serde_json::Value>,
        #[serde(default)]
        message: Option<String>,
    }
    if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(body) {
        if let Some(err) = env.error {
            if let Some(msg) = err.get("message").and_then(|m| m.as_str()) {
                return msg.chars().take(2000).collect();
            }
            if let Some(msg) = err.as_str() {
                return msg.chars().take(2000).collect();
            }
            let s = err.to_string();
            return s.chars().take(2000).collect();
        }
        if let Some(msg) = env.message {
            return msg.chars().take(2000).collect();
        }
    }
    let trimmed = body.trim();
    trimmed.chars().take(2000).collect()
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
    #[serde(default)]
    source: Option<String>,
}

fn normalize_model_id_for_dedupe(id: &str) -> String {
    let lower = id.to_ascii_lowercase();
    let without_gguf = lower.replace("gguf", "");
    without_gguf
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}
