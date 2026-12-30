use serde::{Deserialize, Serialize};

use crate::agent::posture::{ShellPosture, WebPosture};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiSettings {
    pub shell_posture: ShellPosture,
    pub web_posture: WebPosture,
    pub server_base_url: String,
    pub model: String,
    /// Enforce workspace confinement for the shell tool (safe default: true).
    pub shell_sandbox: bool,
    /// SearXNG base URL for web_search (e.g. http://127.0.0.1:8080). Env SEARXNG_URL overrides.
    pub searxng_base_url: String,
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            shell_posture: ShellPosture::Ask,
            web_posture: WebPosture::Fetch,
            server_base_url: "http://127.0.0.1:9931/v1".into(),
            model: String::new(),
            shell_sandbox: true,
            searxng_base_url: "http://127.0.0.1:8080".into(),
        }
    }
}
