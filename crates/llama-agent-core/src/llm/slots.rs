use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::llm::client::{extract_error_message, read_bytes_capped};

/// Per-session KV cache persistence via llama-server's `/slots` REST API
/// (requires the server to be launched with `--slot-save-path`).
///
/// llama-server's contract (verified against llama.cpp):
/// - Route: `POST /slots/{id_slot}?action=save` or `?action=restore`.
/// - Body: `{"filename": "<bare name>"}`; the server prepends `--slot-save-path`
///   and rejects `/`, `\`, and other special characters via `fs_validate_filename`.
/// - In router mode, `POST /slots/...` is proxied by `model` in the JSON body.
///
/// This is a best-effort optimization only: llama-server still matches prompt
/// prefixes (`cache_prompt: true`) for correctness. Failures never fail a turn.
/// Note: slot snapshots assume requests run on slot `slot_id` (default 0, which
/// matches llama-server's default `--parallel 1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotCache {
    /// Directory where slot snapshot files live (must match the server's `--slot-save-path`).
    pub save_dir: PathBuf,
    /// Stable per-conversation identifier.
    pub session_id: String,
    /// Server slot index to save/restore (default 0).
    #[serde(default)]
    pub slot_id: u32,
}

impl Default for SlotCache {
    fn default() -> Self {
        Self {
            save_dir: default_save_dir(),
            session_id: "default".into(),
            slot_id: 0,
        }
    }
}

/// Default slot directory: `$HOME/.cache/llama-studio/slots`.
pub fn default_save_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".cache/llama-studio/slots"))
        .unwrap_or_else(|| PathBuf::from(".llama-studio-slots"))
}

fn http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap_or_default()
        })
        .clone()
}

fn unsupported_servers() -> &'static Mutex<HashSet<String>> {
    static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(HashSet::new()))
}

fn sanitize_part(s: &str, max_len: usize) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(max_len)
        .collect();
    while out.starts_with('.') {
        out.remove(0);
    }
    out
}

fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for b in bytes {
        h ^= *b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

impl SlotCache {
    /// Bare filename (no directory components), unique per session + model and
    /// always valid under llama.cpp's `fs_validate_filename`.
    pub fn filename_for(&self, model: &str) -> String {
        let session = sanitize_part(&self.session_id, 40);
        let session = if session.is_empty() {
            "default".to_string()
        } else {
            session
        };
        let model_slug = sanitize_part(model, 24);
        let hash = fnv1a32(format!("{}\u{1f}{model}", self.session_id).as_bytes());
        format!("slot_{session}_{model_slug}_{hash:08x}.bin")
    }

    pub fn slot_file(&self, model: &str) -> PathBuf {
        self.save_dir.join(self.filename_for(model))
    }

    /// Strip a trailing `/v1` (or `/`) from an OpenAI-style base URL to get
    /// the server root that hosts `/slots/...`.
    fn root_url(base_url: &str) -> String {
        base_url
            .trim_end_matches('/')
            .trim_end_matches("/v1")
            .trim_end_matches('/')
            .to_string()
    }

    fn slots_url(base_url: &str, slot_id: u32) -> String {
        format!("{}/slots/{slot_id}", Self::root_url(base_url))
    }

    /// Whether this server has not already told us slot actions are unsupported.
    pub fn may_support_slots(&self, base_url: &str) -> bool {
        let root = Self::root_url(base_url);
        !unsupported_servers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&root)
    }

    fn note_result(root: &str, op: &str, status: reqwest::StatusCode, body: &str) {
        let msg = extract_error_message(body);
        let lower = msg.to_ascii_lowercase();
        let unsupported = status.as_u16() == 404
            || status.as_u16() == 501
            || lower.contains("does not support slots");
        if unsupported {
            eprintln!(
                "[llama-studio] slot {op} unsupported by server at {root} (HTTP {status}); disabling slot persistence for this server in this run"
            );
            unsupported_servers()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(root.to_string());
        } else {
            eprintln!(
                "[llama-studio] slot {op} failed at {root} (HTTP {status}): {}",
                msg.chars().take(200).collect::<String>()
            );
        }
    }

    /// Remove slot files older than `max_age` (bounded disk usage).
    pub fn cleanup(&self, max_age: Duration) {
        let Ok(entries) = std::fs::read_dir(&self.save_dir) else {
            return;
        };
        let now = SystemTime::now();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("bin") {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            let Ok(modified) = meta.modified() else {
                continue;
            };
            if now
                .duration_since(modified)
                .map(|age| age > max_age)
                .unwrap_or(false)
            {
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    /// Restore this session+model's slot if a snapshot exists. Returns true on success.
    pub async fn restore(&self, base_url: &str, model: &str) -> bool {
        if !self.may_support_slots(base_url) {
            return false;
        }
        let file = self.slot_file(model);
        if !tokio::fs::try_exists(&file).await.unwrap_or(false) {
            return false;
        }
        let filename = self.filename_for(model);
        let client = http_client();
        let resp = client
            .post(Self::slots_url(base_url, self.slot_id))
            .query(&[("action", "restore")])
            .json(&serde_json::json!({ "filename": filename, "model": model }))
            .send()
            .await;
        match resp {
            Ok(r) => {
                let status = r.status();
                let (bytes, _) = read_bytes_capped(r, 16 * 1024).await.unwrap_or_default();
                let body = String::from_utf8_lossy(&bytes);
                if status.is_success() {
                    return true;
                }
                Self::note_result(&Self::root_url(base_url), "restore", status, &body);
                false
            }
            Err(err) => {
                eprintln!(
                    "[llama-studio] slot restore request failed (best-effort, ignoring): {err}"
                );
                false
            }
        }
    }

    /// Save this session+model's slot. Returns true on success.
    pub async fn save(&self, base_url: &str, model: &str) -> bool {
        if !self.may_support_slots(base_url) {
            return false;
        }
        if tokio::fs::create_dir_all(&self.save_dir).await.is_err() {
            eprintln!(
                "[llama-studio] could not create slot save dir {}",
                self.save_dir.display()
            );
            return false;
        }
        let filename = self.filename_for(model);
        let client = http_client();
        let resp = client
            .post(Self::slots_url(base_url, self.slot_id))
            .query(&[("action", "save")])
            .json(&serde_json::json!({ "filename": filename, "model": model }))
            .send()
            .await;
        match resp {
            Ok(r) => {
                let status = r.status();
                let (bytes, _) = read_bytes_capped(r, 16 * 1024).await.unwrap_or_default();
                let body = String::from_utf8_lossy(&bytes);
                if status.is_success() {
                    return true;
                }
                Self::note_result(&Self::root_url(base_url), "save", status, &body);
                false
            }
            Err(err) => {
                eprintln!("[llama-studio] slot save request failed (best-effort, ignoring): {err}");
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filenames_are_bare_valid_and_model_specific() {
        let cache = SlotCache {
            save_dir: PathBuf::from("/tmp/x"),
            session_id: "../bad session/id".into(),
            slot_id: 0,
        };
        let a = cache.filename_for("org/Qwen3-8B-Q4_K_M");
        let b = cache.filename_for("other/model");
        assert!(!a.contains('/') && !a.contains('\\') && !a.contains(".."));
        assert!(a.ends_with(".bin"));
        assert!(a.len() < 200);
        assert_ne!(a, b);
        // Same inputs are deterministic across calls.
        assert_eq!(a, cache.filename_for("org/Qwen3-8B-Q4_K_M"));
        assert_eq!(
            cache.slot_file("m").parent(),
            Some(cache.save_dir.as_path())
        );
    }
}
