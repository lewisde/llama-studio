pub mod search;
pub mod shell;
pub mod web;

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::agent::posture::{ShellPosture, WebPosture};
use crate::llm::types::{ToolDefinition, ToolFunction};

/// Future that resolves once `cancel` is set (or never resolves when `None`).
pub(crate) async fn wait_cancel(cancel: Option<&AtomicBool>) {
    let Some(flag) = cancel else {
        std::future::pending::<()>().await;
        return;
    };
    if flag.load(Ordering::Relaxed) {
        return;
    }
    let mut interval = tokio::time::interval(Duration::from_millis(100));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        interval.tick().await;
        if flag.load(Ordering::Relaxed) {
            return;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub ok: bool,
    pub name: String,
    pub summary: String,
    pub content: String,
}

pub fn tool_definitions(shell: ShellPosture, web: WebPosture) -> Vec<ToolDefinition> {
    let _ = shell; // shell tool is always exposed (posture governs approval only)
    let mut tools = Vec::new();
    tools.push(ToolDefinition {
        kind: "function".into(),
        function: ToolFunction {
            name: "shell".into(),
            description: "Run a shell command in the workspace. Returns exit code and captured output (truncated). Prefer read-only commands.".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "cwd": {"type": "string", "description": "Working directory relative to the workspace root. Omit for root."},
                    "timeout_ms": {"type": "integer", "description": "Timeout in milliseconds (capped)."}
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        },
    });
    if web != WebPosture::Off {
        tools.push(ToolDefinition {
            kind: "function".into(),
            function: ToolFunction {
                name: "web_fetch".into(),
                description: "Fetch a specific http/https URL and return readable text (truncated).".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "The http/https URL to fetch."},
                        "max_chars": {"type": "integer", "description": "Maximum characters to return (capped)."}
                    },
                    "required": ["url"],
                    "additionalProperties": false
                }),
            },
        });
        if web == WebPosture::Search {
            tools.push(ToolDefinition {
                kind: "function".into(),
                function: ToolFunction {
                    name: "web_search".into(),
                    description: "Search the web via a SearXNG metasearch instance. Returns result titles, URLs, and snippets. Use web_fetch to read a result in full.".into(),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query."},
                            "category": {"type": "string", "description": "Optional SearXNG category (e.g. general, news, images, science, it)."},
                            "max_results": {"type": "integer", "description": "Maximum number of results (default 5, capped at 10)."}
                        },
                        "required": ["query"],
                        "additionalProperties": false
                    }),
                },
            });
        }
    }
    tools.push(ToolDefinition {
        kind: "function".into(),
        function: ToolFunction {
            name: "restart_server".into(),
            description: "Request a restart of the managed local llama-server/router. This is gated: the user must approve each request. Use only when the server is stuck, misconfigured, or needs reload after config/model changes.".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Short reason for the restart request (shown to the user)."}
                },
                "required": [],
                "additionalProperties": false
            }),
        },
    });
    tools
}
