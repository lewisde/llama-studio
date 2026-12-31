use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::channel::mpsc;

use llama_agent_core::agent::runtime::{AgentConfig, AgentEvent, AgentRuntime, TurnInput};
use llama_agent_core::llm::client::LlmClient;
use llama_agent_core::llm::types::ChatMessage;

#[derive(Debug, Clone)]
pub enum TranscriptItem {
    User(String),
    Assistant(String),
    Reasoning {
        text: String,
        collapsed: bool,
    },
    Tool {
        name: String,
        summary: String,
        output: String,
        ok: bool,
        collapsed: bool,
    },
    Status(String),
    Error(String),
    Approval {
        command: String,
        cwd: Option<String>,
    },
}

pub fn transcript_item_text(item: &TranscriptItem) -> String {
    match item {
        TranscriptItem::User(t) => format!("User:\n{t}"),
        TranscriptItem::Assistant(t) => format!("Assistant:\n{t}"),
        TranscriptItem::Reasoning { text, .. } => format!("Thinking:\n{text}"),
        TranscriptItem::Tool {
            name,
            summary,
            output,
            ok,
            ..
        } => {
            let mut s = format!(
                "Tool {name} ({}): {summary}",
                if *ok { "ok" } else { "error" }
            );
            if !output.is_empty() {
                s.push('\n');
                s.push_str(output);
            }
            s
        }
        TranscriptItem::Status(t) => format!("[status] {t}"),
        TranscriptItem::Error(t) => format!("[error] {t}"),
        TranscriptItem::Approval { command, cwd } => {
            let mut s = format!("[approval required] shell command: {command}");
            if let Some(cwd) = cwd {
                s.push_str(&format!("\ncwd: {cwd}"));
            }
            s
        }
    }
}

pub struct ChatViewState {
    pub items: Vec<TranscriptItem>,
    pub input: String,
    pub running: bool,
    pub status: String,
    pub cancel: Option<Arc<AtomicBool>>,
    pub approval_tx: Option<mpsc::UnboundedSender<(String, bool)>>,
    pub pending_approval_id: Option<String>,
    /// Committed conversation history from completed turns (no system prompt).
    pub history: Vec<ChatMessage>,
    pub workspace_root: PathBuf,
    /// Last step's generation timing, preformatted (e.g. "eval 4.2s @ 38.5 tok/s").
    pub timing_label: Option<String>,
    /// Monotonic turn id used to ignore stale async events.
    pub turn_id: u64,
}

impl Default for ChatViewState {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            input: String::new(),
            running: false,
            status: "Ready".into(),
            cancel: None,
            approval_tx: None,
            pending_approval_id: None,
            history: Vec::new(),
            workspace_root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            timing_label: None,
            turn_id: 0,
        }
    }
}

impl ChatViewState {
    pub fn transcript_text(&self) -> String {
        if self.items.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        for item in &self.items {
            out.push_str(&transcript_item_text(item));
            out.push_str("\n\n");
        }
        out.trim_end().to_string()
    }

    pub fn push_user(&mut self, text: String) {
        self.items.push(TranscriptItem::User(text));
    }

    pub fn begin_assistant(&mut self) {
        self.items.push(TranscriptItem::Assistant(String::new()));
    }

    pub fn append_assistant_delta(&mut self, delta: &str) {
        // Append to the current turn's assistant block (last Assistant after last User).
        // If interleaved blocks (reasoning/tool/status) were inserted after it, append
        // to that assistant block and move it to the end so live updates stay visible
        // at the bottom (and we never create per-delta assistant bubbles).
        let last_user = self
            .items
            .iter()
            .rposition(|i| matches!(i, TranscriptItem::User(_)));
        let start = last_user.map(|i| i + 1).unwrap_or(0);
        if let Some(rel) = self.items[start..]
            .iter()
            .rposition(|i| matches!(i, TranscriptItem::Assistant(_)))
        {
            let idx = start + rel;
            if let Some(TranscriptItem::Assistant(s)) = self.items.get_mut(idx) {
                s.push_str(delta);
            }
            let last = self.items.len() - 1;
            if idx != last {
                let item = self.items.remove(idx);
                self.items.push(item);
            }
            return;
        }
        self.items
            .push(TranscriptItem::Assistant(delta.to_string()));
    }

    pub fn append_reasoning_delta(&mut self, delta: &str) {
        match self.items.last_mut() {
            Some(TranscriptItem::Reasoning { text, .. }) => {
                text.push_str(delta);
                return;
            }
            Some(TranscriptItem::Assistant(s)) if s.is_empty() => {
                // If there's already a reasoning block in this turn, append to it
                // (the empty assistant is just the placeholder after it).
                let last_user = self
                    .items
                    .iter()
                    .rposition(|i| matches!(i, TranscriptItem::User(_)));
                let start = last_user.map(|i| i + 1).unwrap_or(0);
                if let Some(rel) = self.items[start..]
                    .iter()
                    .rposition(|i| matches!(i, TranscriptItem::Reasoning { .. }))
                {
                    let idx = start + rel;
                    if let Some(TranscriptItem::Reasoning { text, .. }) = self.items.get_mut(idx) {
                        text.push_str(delta);
                        return;
                    }
                }
                // First reasoning delta: replace empty assistant placeholder with
                // Reasoning + fresh Assistant placeholder so order becomes:
                // Reasoning, then Assistant(content...).
                self.items.pop();
                self.items.push(TranscriptItem::Reasoning {
                    text: delta.to_string(),
                    collapsed: true,
                });
                self.items.push(TranscriptItem::Assistant(String::new()));
                return;
            }
            Some(TranscriptItem::Assistant(_)) => {
                // Interleaved reasoning/content: coalesce into the latest reasoning block
                // in this turn to avoid per-token reasoning bubbles.
                let last_user = self
                    .items
                    .iter()
                    .rposition(|i| matches!(i, TranscriptItem::User(_)));
                let start = last_user.map(|i| i + 1).unwrap_or(0);
                if let Some(rel) = self.items[start..]
                    .iter()
                    .rposition(|i| matches!(i, TranscriptItem::Reasoning { .. }))
                {
                    let idx = start + rel;
                    if let Some(TranscriptItem::Reasoning { text, .. }) = self.items.get_mut(idx) {
                        text.push_str(delta);
                        return;
                    }
                }
                // No reasoning block yet in this turn; create one.
                self.items.push(TranscriptItem::Reasoning {
                    text: delta.to_string(),
                    collapsed: true,
                });
                return;
            }
            _ => {}
        }
        self.items.push(TranscriptItem::Reasoning {
            text: delta.to_string(),
            collapsed: true,
        });
    }

    pub fn finish_assistant(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        if let Some(TranscriptItem::Assistant(s)) = self
            .items
            .iter_mut()
            .rev()
            .find(|i| matches!(i, TranscriptItem::Assistant(_)))
        {
            *s = text;
        } else {
            self.items.push(TranscriptItem::Assistant(text));
        }
    }

    pub fn request_cancel(&mut self) {
        if let Some(cancel) = &self.cancel {
            cancel.store(true, Ordering::Relaxed);
        }
        self.status = "Cancelling...".into();
    }

    pub fn clear_turn_state(&mut self) {
        self.running = false;
        self.cancel = None;
        self.approval_tx = None;
        self.pending_approval_id = None;
    }

    pub fn resolve_approval(&mut self, approved: bool) {
        let Some(id) = self.pending_approval_id.clone() else {
            return;
        };
        if let Some(tx) = &self.approval_tx {
            let _ = tx.unbounded_send((id, approved));
        }
        self.items.push(TranscriptItem::Status(if approved {
            "Command approved.".into()
        } else {
            "Command rejected.".into()
        }));
        self.pending_approval_id = None;
    }

    pub fn toggle_collapsed(&mut self, index: usize) {
        match self.items.get_mut(index) {
            Some(TranscriptItem::Reasoning { collapsed, .. }) => *collapsed = !*collapsed,
            Some(TranscriptItem::Tool { collapsed, .. }) => *collapsed = !*collapsed,
            _ => {}
        }
    }

    pub fn start_turn(
        &mut self,
        config: Arc<Mutex<AgentConfig>>,
        base_url: String,
        model: String,
    ) -> Option<(u64, mpsc::UnboundedReceiver<AgentEvent>)> {
        let prompt = self.input.trim().to_string();
        if prompt.is_empty() || self.running {
            return None;
        }
        if model.trim().is_empty() {
            self.items.push(TranscriptItem::Error(
                "No model selected. Set a model name/id first.".into(),
            ));
            return None;
        }
        let client = match LlmClient::new(base_url, model) {
            Ok(c) => c,
            Err(e) => {
                self.items
                    .push(TranscriptItem::Error(format!("LLM client error: {e}")));
                return None;
            }
        };

        self.turn_id = self.turn_id.wrapping_add(1);
        let turn_id = self.turn_id;

        self.input.clear();
        self.push_user(prompt.clone());
        self.begin_assistant();
        self.running = true;
        self.status = "Running...".into();
        self.timing_label = None;
        self.pending_approval_id = None;

        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel = Some(cancel.clone());
        let (approval_tx, approval_rx) = mpsc::unbounded::<(String, bool)>();
        self.approval_tx = Some(approval_tx);

        let runtime = AgentRuntime::new(client, config);
        let history_for_turn = self.history.clone();
        let rx = runtime.spawn_turn(
            TurnInput {
                workspace_root: self.workspace_root.clone(),
                history: history_for_turn,
                user_text: prompt,
            },
            cancel,
            approval_rx,
        );
        Some((turn_id, rx))
    }
}
