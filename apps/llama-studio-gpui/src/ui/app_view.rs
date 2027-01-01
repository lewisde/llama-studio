use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use gpui::prelude::FluentBuilder;
use gpui::*;
use gpui_component::Sizable;
use gpui_component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_component::menu::{ContextMenuExt, PopupMenuItem};
use gpui_component::select::{Select, SelectEvent, SelectState};

use llama_agent_core::agent::runtime::{AgentConfig, AgentEvent};
use llama_agent_core::llm::types::ChatMessage;
use llama_agent_core::state::UiSettings;
use llama_agent_core::{ShellPosture, WebPosture};

use super::chat_view::{ChatViewState, TranscriptItem, transcript_item_text};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct PersistedChatState {
    history: Vec<ChatMessage>,
    items: Vec<PersistedTranscriptItem>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PersistedTranscriptItem {
    User {
        text: String,
    },
    Assistant {
        text: String,
    },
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
    Status {
        text: String,
    },
    Error {
        text: String,
    },
    Approval {
        command: String,
        cwd: Option<String>,
    },
}

impl From<&TranscriptItem> for PersistedTranscriptItem {
    fn from(item: &TranscriptItem) -> Self {
        match item {
            TranscriptItem::User(text) => Self::User { text: text.clone() },
            TranscriptItem::Assistant(text) => Self::Assistant { text: text.clone() },
            TranscriptItem::Reasoning { text, collapsed } => Self::Reasoning {
                text: text.clone(),
                collapsed: *collapsed,
            },
            TranscriptItem::Tool {
                name,
                summary,
                output,
                ok,
                collapsed,
            } => Self::Tool {
                name: name.clone(),
                summary: summary.clone(),
                output: output.clone(),
                ok: *ok,
                collapsed: *collapsed,
            },
            TranscriptItem::Status(text) => Self::Status { text: text.clone() },
            TranscriptItem::Error(text) => Self::Error { text: text.clone() },
            TranscriptItem::Approval { command, cwd } => Self::Approval {
                command: command.clone(),
                cwd: cwd.clone(),
            },
        }
    }
}

impl From<PersistedTranscriptItem> for TranscriptItem {
    fn from(item: PersistedTranscriptItem) -> Self {
        match item {
            PersistedTranscriptItem::User { text } => Self::User(text),
            PersistedTranscriptItem::Assistant { text } => Self::Assistant(text),
            PersistedTranscriptItem::Reasoning { text, collapsed } => {
                Self::Reasoning { text, collapsed }
            }
            PersistedTranscriptItem::Tool {
                name,
                summary,
                output,
                ok,
                collapsed,
            } => Self::Tool {
                name,
                summary,
                output,
                ok,
                collapsed,
            },
            PersistedTranscriptItem::Status { text } => Self::Status(text),
            PersistedTranscriptItem::Error { text } => Self::Error(text),
            PersistedTranscriptItem::Approval { command, cwd } => Self::Approval { command, cwd },
        }
    }
}

fn play_chime() {
    std::thread::spawn(|| {
        let candidates: &[(&str, &[&str])] = &[
            ("canberra-gtk-play", &["-i", "message-new-instant"]),
            (
                "paplay",
                &["/usr/share/sounds/freedesktop/stereo/message.oga"],
            ),
            (
                "pw-play",
                &["/usr/share/sounds/freedesktop/stereo/message.oga"],
            ),
            (
                "aplay",
                &["/usr/share/sounds/freedesktop/stereo/message.wav"],
            ),
        ];
        for (cmd, args) in candidates {
            let Ok(status) = std::process::Command::new(cmd)
                .args(*args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
            else {
                continue;
            };
            if status.success() {
                return;
            }
        }
    });
}

pub struct LlamaStudioApp {
    pub settings: UiSettings,
    /// Live agent config shared with running turns; toggles update this in place.
    pub config_handle: Arc<Mutex<AgentConfig>>,
    pub chat: ChatViewState,
    pub input: Entity<TextareaState>,
    pub model_select: Entity<SelectState<Vec<String>>>,
    pub server_input: Entity<InputState>,
    pub models_loading: bool,
    /// Router-mode llama-server owned by this app; killed when the app exits.
    pub server_proc: Option<llama_server::RouterServer>,
    transcript_scroll: ScrollHandle,
    follow_transcript_bottom: bool,
    /// Last turn id seen by the UI event pump.
    active_turn_id: u64,
    /// Restart requested by the agent and approved by the user, deferred until turn end.
    pub pending_server_restart: bool,
    /// Model/session key currently loaded in `chat` (None = legacy/default scratch session).
    pub active_session_key: Option<String>,
}

impl Drop for LlamaStudioApp {
    fn drop(&mut self) {
        // RouterServer's Drop kills the child, guaranteeing shutdown on exit
        // (including window close, which drops the view entity).
        drop(self.server_proc.take());
    }
}

impl LlamaStudioApp {
    fn sessions_dir() -> PathBuf {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".local/share/llama-studio/sessions")
    }

    fn legacy_persistence_path() -> PathBuf {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".local/share/llama-studio/session-default.json")
    }

    fn sanitize_session_key(model: &str) -> String {
        let mut out: String = model
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if out.is_empty() {
            out = "default".to_string();
        }
        // keep filenames reasonably short/stable
        if out.len() > 120 {
            out.truncate(120);
        }
        out
    }

    fn session_path_for_model(model: &str) -> PathBuf {
        Self::sessions_dir().join(format!("{}.json", Self::sanitize_session_key(model)))
    }

    fn load_persisted_state(path: &PathBuf) -> Option<PersistedChatState> {
        let bytes = std::fs::read(path).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    fn save_state_to_path(path: &PathBuf, state: &PersistedChatState) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(state) {
            let _ = std::fs::write(path, bytes);
        }
    }

    fn current_state(&self) -> PersistedChatState {
        PersistedChatState {
            history: self.chat.history.clone(),
            items: self
                .chat
                .items
                .iter()
                .map(PersistedTranscriptItem::from)
                .collect(),
        }
    }

    fn persist_state(&self) {
        let path = if let Some(model) = &self.active_session_key {
            Self::session_path_for_model(model)
        } else {
            // Backward-compat for pre-model-selection state.
            Self::legacy_persistence_path()
        };
        Self::save_state_to_path(&path, &self.current_state());
    }

    fn load_state_for_model(model: &str) -> Option<PersistedChatState> {
        let path = Self::session_path_for_model(model);
        Self::load_persisted_state(&path)
    }

    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let settings = UiSettings::default();
        let input = cx.new(|cx| {
            let mut s = TextareaState::new(window, cx).auto_grow(1, 4);
            s.set_placeholder("Ask the local agent... (Enter to send)", window, cx);
            s
        });
        let model_select = cx.new(|cx| SelectState::new(Vec::<String>::new(), None, window, cx));

        cx.subscribe_in(
            &model_select,
            window,
            |this, _sel, event: &SelectEvent<Vec<String>>, window, cx| {
                if let SelectEvent::Confirm(Some(model)) = event {
                    let model = model.clone();
                    this.switch_model_session(model, window, cx);
                }
            },
        )
        .detach();

        let server_input = cx.new(|cx| {
            let mut s = InputState::new(window, cx);
            s.set_placeholder("server base URL", window, cx);
            s.set_value(settings.server_base_url.clone(), window, cx);
            s
        });

        cx.subscribe_in(
            &input,
            window,
            |this, _input, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    this.send(window, cx);
                }
            },
        )
        .detach();

        let config_handle = Arc::new(Mutex::new(AgentConfig {
            shell_posture: settings.shell_posture,
            web_posture: settings.web_posture,
            max_steps: 16,
            max_tool_output_chars: 12_000,
            shell_sandbox: settings.shell_sandbox,
            searxng_base_url: {
                let url = settings.searxng_base_url.trim();
                if url.is_empty() {
                    None
                } else {
                    Some(url.to_string())
                }
            },
            // Per-model session id is set when a model is selected/loaded.
            slot_cache: Some(llama_agent_core::llm::slots::SlotCache {
                save_dir: llama_agent_core::llm::slots::default_save_dir(),
                session_id: "default".to_string(),
                slot_id: 0,
            }),
        }));

        let mut chat = ChatViewState::default();
        let mut active_session_key = None;
        // Restore previous session. If a model was previously selected, prefer its per-model session.
        let restored = if !settings.model.trim().is_empty() {
            let model = settings.model.trim().to_string();
            active_session_key = Some(model.clone());
            Self::load_state_for_model(&model)
        } else {
            Self::load_persisted_state(&Self::legacy_persistence_path())
        };
        if let Some(saved) = restored {
            chat.history = saved.history;
            chat.items = saved.items.into_iter().map(TranscriptItem::from).collect();
            if !chat.items.is_empty() {
                chat.status = if let Some(m) = &active_session_key {
                    format!("Restored session for {m}.")
                } else {
                    "Restored previous session.".into()
                };
            }
        }
        if let Some(model) = &active_session_key {
            let mut cfg = config_handle.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = &mut cfg.slot_cache {
                slot.session_id = model.clone();
            }
        }

        Self {
            settings,
            config_handle,
            chat,
            input,
            model_select,
            server_input,
            models_loading: false,
            server_proc: None,
            transcript_scroll: ScrollHandle::new(),
            follow_transcript_bottom: true,
            active_turn_id: 0,
            pending_server_restart: false,
            active_session_key,
        }
    }

    fn cycle_shell(&mut self) {
        self.settings.shell_posture = match self.settings.shell_posture {
            ShellPosture::Ask => ShellPosture::Auto,
            ShellPosture::Auto => ShellPosture::Ask,
        };
        self.config_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shell_posture = self.settings.shell_posture;
        self.chat.items.push(TranscriptItem::Status(format!(
            "Shell posture: {}",
            self.settings.shell_posture.label()
        )));
    }

    fn switch_model_session(&mut self, model: String, window: &mut Window, cx: &mut Context<Self>) {
        let model = model.trim().to_string();
        if model.is_empty() {
            return;
        }
        if self.active_session_key.as_deref() == Some(model.as_str()) {
            self.settings.model = model.clone();
            let mut cfg = self.config_handle.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = &mut cfg.slot_cache {
                slot.session_id = model.clone();
            }
            self.model_select.update(cx, |sel, cx| {
                sel.set_selected_value(&model, window, cx);
            });
            return;
        }

        // Don't switch the visible/history context mid-turn; keep the prior model selected.
        if self.chat.running || self.chat.pending_approval_id.is_some() {
            self.chat.items.push(TranscriptItem::Status(format!(
                "Finish or stop the current turn before switching to model '{model}'."
            )));
            if let Some(current) = self.active_session_key.clone() {
                self.model_select.update(cx, |sel, cx| {
                    sel.set_selected_value(&current, window, cx);
                });
            }
            cx.notify();
            return;
        }

        // Persist current session under its current key before switching.
        let previous_was_legacy = self.active_session_key.is_none();
        let previous_state = self.current_state();
        self.persist_state();

        // Load target model session. If migrating from legacy unnamed session and no
        // per-model session exists yet, carry the current context forward to this model.
        let loaded = Self::load_state_for_model(&model);
        let mut chat = ChatViewState::default();
        let mut carried_legacy = false;
        if let Some(saved) = loaded {
            chat.history = saved.history;
            chat.items = saved.items.into_iter().map(TranscriptItem::from).collect();
        } else if previous_was_legacy
            && (!previous_state.history.is_empty() || !previous_state.items.is_empty())
        {
            chat.history = previous_state.history;
            chat.items = previous_state
                .items
                .into_iter()
                .map(TranscriptItem::from)
                .collect();
            carried_legacy = true;
        }
        if chat.items.is_empty() {
            chat.status = format!("New session for {model}.");
        } else if carried_legacy {
            chat.status = format!("Carried existing session into {model}.");
        } else {
            chat.status = format!("Loaded session for {model}.");
        }
        chat.workspace_root = self.chat.workspace_root.clone();

        self.chat = chat;
        self.active_session_key = Some(model.clone());
        self.settings.model = model.clone();
        self.model_select.update(cx, |sel, cx| {
            sel.set_selected_value(&model, window, cx);
        });

        let mut cfg = self.config_handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = &mut cfg.slot_cache {
            slot.session_id = model.clone();
        }
        drop(cfg);

        // Persist immediately so the per-model file exists after first switch.
        self.persist_state();
        self.follow_transcript_bottom = true;
        self.scroll_transcript_to_bottom();
        cx.notify();
    }

    fn toggle_sandbox(&mut self) {
        self.settings.shell_sandbox = !self.settings.shell_sandbox;
        self.config_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shell_sandbox = self.settings.shell_sandbox;
        let state = if self.settings.shell_sandbox {
            "enforced"
        } else {
            "disabled"
        };
        self.chat
            .items
            .push(TranscriptItem::Status(format!("Shell sandbox: {state}")));
    }

    fn cycle_web(&mut self) {
        self.settings.web_posture = match self.settings.web_posture {
            WebPosture::Off => WebPosture::Fetch,
            WebPosture::Fetch => WebPosture::Search,
            WebPosture::Search => WebPosture::Off,
        };
        self.config_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .web_posture = self.settings.web_posture;
        self.chat.items.push(TranscriptItem::Status(format!(
            "Web posture: {}{}",
            self.settings.web_posture.label(),
            if self.settings.web_posture == WebPosture::Search
                && self.settings.searxng_base_url.trim().is_empty()
            {
                " (set SearXNG URL)"
            } else {
                ""
            }
        )));
    }

    /// Start a router-mode llama-server unless something is already listening on the
    /// configured port. Then poll `/health` and refresh models.
    pub fn start_managed_server(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let cfg = llama_server::RouterConfig::default();
        self.start_or_attach_server(window, cx, cfg, false);
    }

    fn start_or_attach_server(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        cfg: llama_server::RouterConfig,
        force_restart: bool,
    ) {
        if force_restart {
            if let Some(mut proc) = self.server_proc.take() {
                self.chat.items.push(TranscriptItem::Status(format!(
                    "Stopping managed llama-server (pid {})...",
                    proc.pid()
                )));
                proc.kill();
            }
        } else if llama_server::port_in_use(&cfg.host, cfg.port) {
            let msg = if llama_server::is_healthy(&cfg.host, cfg.port) {
                format!("Using existing llama-server at {}:{}.", cfg.host, cfg.port)
            } else {
                format!(
                    "Port {}:{} is already in use; using it (not a healthy llama-server /health response).",
                    cfg.host, cfg.port
                )
            };
            eprintln!("[llama-studio] {msg}");
            self.chat.items.push(TranscriptItem::Status(msg));
            let url = format!("http://{}:{}/v1", cfg.host, cfg.port);
            self.server_input
                .update(cx, |input, cx| input.set_value(url, window, cx));
            cx.notify();
            self.refresh_models(window, cx);
            return;
        }

        if cfg.preset.is_none() {
            let msg = "No router preset (~/.config/llama.cpp/models.ini) found; not auto-starting llama-server. Point the URL at a running llama-server or create a preset.";
            eprintln!("[llama-studio] {msg}");
            self.chat.items.push(TranscriptItem::Status(msg.into()));
            cx.notify();
            return;
        }

        match llama_server::RouterServer::spawn(&cfg) {
            Ok(proc) => {
                eprintln!("[llama-studio] router server started (pid {})", proc.pid());
                let url = proc.base_url();
                self.server_input
                    .update(cx, |input, cx| input.set_value(url.clone(), window, cx));
                self.chat.items.push(TranscriptItem::Status(format!(
                    "Router server starting (pid {}) at {url} ...",
                    proc.pid()
                )));
                self.server_proc = Some(proc);
                cx.notify();
                self.wait_for_server_and_refresh(window, cx, cfg.host.clone(), cfg.port);
            }
            Err(e) => {
                eprintln!("[llama-studio] failed to start router server: {e}");
                self.chat.items.push(TranscriptItem::Error(format!(
                    "Failed to start router server: {e}"
                )));
                cx.notify();
            }
        }
    }

    fn restart_managed_server(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let cfg = llama_server::RouterConfig::default();
        self.start_or_attach_server(window, cx, cfg, true);
    }

    fn wait_for_server_and_refresh(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        host: String,
        port: u16,
    ) {
        self.chat.status = "Waiting for llama-server...".into();
        cx.notify();
        cx.spawn_in(window, async move |this, cx| {
            let healthy = llama_agent_core::shared_tokio_runtime()
                .spawn(async move {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
                    while std::time::Instant::now() < deadline {
                        if llama_server::is_healthy(&host, port) {
                            return true;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    }
                    false
                })
                .await
                .unwrap_or(false);

            _ = this.update_in(cx, |app, window, cx| {
                if healthy {
                    app.chat
                        .items
                        .push(TranscriptItem::Status("Router server is ready.".into()));
                    app.chat.status = "Ready".into();
                    app.refresh_models(window, cx);
                } else {
                    app.chat.status = "Server unavailable".into();
                    app.chat.items.push(TranscriptItem::Error(
                        "llama-server did not become healthy within 60s. Check the terminal logs."
                            .into(),
                    ));
                    cx.notify();
                }
            });
        })
        .detach();
    }

    pub fn refresh_models(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.models_loading {
            return;
        }
        let base_url = self.server_input.read(cx).value().trim().to_string();
        if base_url.is_empty() {
            self.chat
                .items
                .push(TranscriptItem::Error("Server base URL is empty.".into()));
            cx.notify();
            return;
        }
        self.models_loading = true;
        self.chat.status = "Loading models...".into();
        cx.notify();
        cx.spawn_in(window, async move |this, cx| {
            let result = llama_agent_core::shared_tokio_runtime()
                .spawn(async move {
                    let client = llama_agent_core::llm::client::LlmClient::new(base_url, "unused".to_string())?;
                    client.list_models().await
                })
                .await;
            _ = this.update_in(cx, |app, window, cx| {
                app.models_loading = false;
                match result {
                    Ok(Ok(models)) => {
                        // Hide auto-discovered drafter/cache entries (e.g. DFlash2) that
                        // are not meant to be loaded as standalone models.
                        let models: Vec<String> = models
                            .into_iter()
                            .filter(|m| {
                                let lower = m.to_ascii_lowercase();
                                !lower.contains("dflash")
                            })
                            .collect();
                        app.chat.status = format!("Loaded {} model(s)", models.len());
                        let previous = app.model_select.read(cx).selected_value().cloned();
                        let active = app.active_session_key.clone();
                        app.model_select.update(cx, |sel, cx| {
                            sel.set_items(models.clone(), window, cx);
                        });
                        let next = previous
                            .filter(|p| models.iter().any(|m| m == p))
                            .or(active.filter(|p| models.iter().any(|m| m == p)))
                            .or_else(|| models.first().cloned());
                        if let Some(next) = next {
                            app.model_select.update(cx, |sel, cx| {
                                sel.set_selected_value(&next, window, cx);
                            });
                            app.switch_model_session(next, window, cx);
                        } else {
                            app.settings.model.clear();
                        }
                        if models.is_empty() {
                            app.chat.items.push(TranscriptItem::Status(
                                "No models reported by the server yet. Load a model in llama-server/router.".into(),
                            ));
                        }
                    }
                    Ok(Err(e)) => {
                        app.chat.status = "Model load failed".into();
                        app.chat
                            .items
                            .push(TranscriptItem::Error(format!("Could not list models: {e}")));
                    }
                    Err(e) => {
                        app.chat.status = "Model load failed".into();
                        app.chat
                            .items
                            .push(TranscriptItem::Error(format!("Could not list models: {e}")));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn request_server_restart(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.chat.running {
            self.chat.items.push(TranscriptItem::Error(
                "Refused to restart llama-server while a turn is actively running. Stop the turn first.".into(),
            ));
            cx.notify();
            return;
        }
        self.chat.items.push(TranscriptItem::Status(
            "Restarting llama-server (manual request)...".into(),
        ));
        self.restart_managed_server(window, cx);
        cx.notify();
    }

    fn send(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.chat.running {
            return;
        }
        if self.pending_server_restart {
            self.chat.items.push(TranscriptItem::Status(
                "A server restart is pending; wait for restart to complete before starting a new turn.".into(),
            ));
            cx.notify();
            return;
        }
        let Some(model) = self.model_select.read(cx).selected_value().cloned() else {
            self.chat.items.push(TranscriptItem::Error(
                "No model selected — load models from the server and pick one.".into(),
            ));
            cx.notify();
            return;
        };
        let prompt = self.input.read(cx).value().to_string();
        let base_url = self.server_input.read(cx).value().trim().to_string();
        self.chat.input = prompt;
        self.settings.model = model.clone();
        self.settings.server_base_url = base_url.clone();

        let Some((turn_id, mut rx)) =
            self.chat
                .start_turn(self.config_handle.clone(), base_url, model)
        else {
            cx.notify();
            return;
        };
        self.active_turn_id = turn_id;
        self.persist_state();

        self.input
            .update(cx, |input, cx| input.set_value("", window, cx));
        cx.notify();

        self.follow_transcript_bottom = true;
        self.scroll_transcript_to_bottom();
        cx.spawn_in(window, async move |this, cx| {
            while let Some(event) = rx.next().await {
                let should_chime =
                    matches!(&event, AgentEvent::AssistantMessage(t) if !t.trim().is_empty());
                let _ = this.update_in(cx, |app, window, cx| {
                    if app.active_turn_id != turn_id {
                        return;
                    }
                    if should_chime && !window.is_window_active() {
                        play_chime();
                    }
                    app.apply_agent_event(event);
                    if app.follow_transcript_bottom {
                        app.scroll_transcript_to_bottom();
                    }
                    cx.notify();
                });
            }
            _ = this.update_in(cx, |app, window, cx| {
                if app.active_turn_id != turn_id {
                    return;
                }
                if app.chat.running {
                    // stream ended unexpectedly without Done
                    app.chat.clear_turn_state();
                    app.chat.status = "Disconnected".into();
                    app.chat.items.push(TranscriptItem::Error(
                        "Agent stream ended unexpectedly.".into(),
                    ));
                    if app.follow_transcript_bottom {
                        app.scroll_transcript_to_bottom();
                    }
                }
                if app.pending_server_restart && !app.chat.running {
                    app.pending_server_restart = false;
                    app.chat.items.push(TranscriptItem::Status(
                        "Restarting llama-server (approved earlier)...".into(),
                    ));
                    app.restart_managed_server(window, cx);
                } else {
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn stop(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        if !self.chat.running {
            return;
        }
        self.chat.request_cancel();
        self.chat
            .items
            .push(TranscriptItem::Status("Stop requested.".into()));
        cx.notify();
    }

    fn approve(&mut self, approved: bool, window: &mut Window, cx: &mut Context<Self>) {
        let pending = self.chat.pending_approval_id.clone();
        let is_restart = pending
            .as_deref()
            .is_some_and(|id| id.starts_with("restart_server:"));
        self.chat.resolve_approval(approved);
        if approved && is_restart {
            if self.chat.running {
                self.pending_server_restart = true;
                self.chat.items.push(TranscriptItem::Status(
                    "llama-server restart approved; will restart after this turn finishes.".into(),
                ));
            } else {
                self.chat.items.push(TranscriptItem::Status(
                    "Restarting llama-server (user approved)...".into(),
                ));
                self.restart_managed_server(window, cx);
            }
        } else if !approved && is_restart {
            self.chat.items.push(TranscriptItem::Status(
                "llama-server restart denied.".into(),
            ));
        }
        cx.notify();
    }

    fn scroll_transcript_to_bottom(&self) {
        self.transcript_scroll.scroll_to_bottom();
    }

    fn copy_transcript_item(&mut self, idx: usize, cx: &mut Context<Self>) {
        let Some(item) = self.chat.items.get(idx) else {
            return;
        };
        let text = transcript_item_text(item);
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
        self.chat.status = "Copied message.".into();
        cx.notify();
    }

    fn copy_transcript(&mut self, cx: &mut Context<Self>) {
        let text = self.chat.transcript_text();
        if text.is_empty() {
            self.chat.status = "Nothing to copy.".into();
            cx.notify();
            return;
        }
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
        self.chat.status = "Copied transcript.".into();
        cx.notify();
    }

    fn delete_saved_session(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(model) = self.active_session_key.clone() else {
            self.chat.items.push(TranscriptItem::Status(
                "No active model session to delete.".into(),
            ));
            cx.notify();
            return;
        };
        if self.chat.running || self.chat.pending_approval_id.is_some() {
            self.chat.items.push(TranscriptItem::Status(
                "Finish or stop the current turn before deleting this model session.".into(),
            ));
            cx.notify();
            return;
        }
        let path = Self::session_path_for_model(&model);
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                self.chat.items.push(TranscriptItem::Error(format!(
                    "Failed to delete saved session for {model}: {e}"
                )));
                cx.notify();
                return;
            }
        }
        self.active_turn_id = self.active_turn_id.wrapping_add(1);
        self.chat.clear_turn_state();
        self.chat.items.clear();
        self.chat.history.clear();
        self.chat.timing_label = None;
        self.chat.status = format!("Deleted saved session for {model}.");
        self.follow_transcript_bottom = true;
        self.persist_state(); // recreate empty per-model session file
        cx.notify();
    }

    fn reload_saved_session(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(model) = self.active_session_key.clone() else {
            self.chat.items.push(TranscriptItem::Status(
                "No active model session to reload.".into(),
            ));
            cx.notify();
            return;
        };
        if self.chat.running || self.chat.pending_approval_id.is_some() {
            self.chat.items.push(TranscriptItem::Status(
                "Finish or stop the current turn before reloading this model session.".into(),
            ));
            cx.notify();
            return;
        }
        let mut chat = ChatViewState::default();
        if let Some(saved) = Self::load_state_for_model(&model) {
            chat.history = saved.history;
            chat.items = saved.items.into_iter().map(TranscriptItem::from).collect();
            chat.status = if chat.items.is_empty() {
                format!("Reloaded empty session for {model}.")
            } else {
                format!("Reloaded saved session for {model}.")
            };
        } else {
            chat.status = format!("No saved session file for {model}.");
        }
        chat.workspace_root = self.chat.workspace_root.clone();
        self.chat = chat;
        self.follow_transcript_bottom = true;
        self.scroll_transcript_to_bottom();
        cx.notify();
    }

    fn new_chat(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        if self.chat.running {
            self.chat.request_cancel();
        }
        if self.pending_server_restart {
            self.pending_server_restart = false;
            self.chat.items.push(TranscriptItem::Status(
                "Pending llama-server restart cleared with new session.".into(),
            ));
        }
        // Ignore any late events from the previous turn.
        self.active_turn_id = self.active_turn_id.wrapping_add(1);
        self.chat.clear_turn_state();
        self.chat.items.clear();
        self.chat.history.clear();
        self.chat.timing_label = None;
        self.chat.status = if let Some(model) = &self.active_session_key {
            format!("New session for {model}.")
        } else {
            "New session".into()
        };
        self.follow_transcript_bottom = true;
        self.persist_state();
        cx.notify();
    }

    fn apply_agent_event(&mut self, event: AgentEvent) {
        // Keep pinned to bottom during active streaming. (A real scroll event hook
        // would be needed to reliably pause/resume follow on manual scroll.)
        self.follow_transcript_bottom = true;

        match event {
            AgentEvent::AssistantDelta(delta) => {
                self.chat.append_assistant_delta(&delta);
            }
            AgentEvent::ReasoningDelta(delta) => {
                self.chat.append_reasoning_delta(&delta);
            }
            AgentEvent::AssistantMessage(text) => {
                self.chat.finish_assistant(text);
            }
            AgentEvent::ToolStarted {
                id: _,
                name,
                arguments,
            } => {
                let args_preview = arguments.chars().take(500).collect::<String>();
                self.chat.items.push(TranscriptItem::Tool {
                    name,
                    summary: "running...".into(),
                    output: args_preview,
                    ok: true,
                    collapsed: true,
                });
            }
            AgentEvent::ToolFinished {
                name,
                ok,
                summary,
                output,
                ..
            } => {
                // Update the last matching tool entry if it's still the placeholder.
                if let Some(TranscriptItem::Tool {
                    name: n,
                    summary: s,
                    output: o,
                    ok: k,
                    ..
                }) = self.chat.items.iter_mut().rev().find(|i| matches!(i, TranscriptItem::Tool { name: tn, summary, .. } if tn == &name && summary == "running..."))
                {
                    *n = name;
                    *s = summary;
                    *o = output;
                    *k = ok;
                } else {
                    self.chat.items.push(TranscriptItem::Tool {
                        name,
                        summary,
                        output,
                        ok,
                        collapsed: true,
                    });
                }
            }
            AgentEvent::ApprovalRequested { id, command, cwd } => {
                self.chat.pending_approval_id = Some(id);
                self.chat.status = "Waiting for shell approval...".into();
                self.chat
                    .items
                    .push(TranscriptItem::Approval { command, cwd });
            }
            AgentEvent::History(history) => {
                self.chat.history = history;
                self.persist_state();
            }
            AgentEvent::Done => {
                let was_cancelled = self
                    .chat
                    .cancel
                    .as_ref()
                    .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed));
                self.chat.clear_turn_state();
                self.chat.status = if was_cancelled {
                    "Cancelled".into()
                } else {
                    "Ready".into()
                };
                self.persist_state();
            }
            AgentEvent::StepTiming {
                eval_ms,
                tokens_per_sec,
                completion_tokens,
                ..
            } => {
                let secs = eval_ms as f64 / 1000.0;
                let mut label = match tokens_per_sec {
                    Some(tps) => format!("eval {secs:.1}s @ {tps:.1} tok/s"),
                    None => format!("eval {secs:.1}s"),
                };
                if let Some(n) = completion_tokens {
                    label.push_str(&format!(" ({n} tok)"));
                }
                self.chat.timing_label = Some(label);
            }
            AgentEvent::Error(err) => {
                self.chat.items.push(TranscriptItem::Error(err));
                // Mark as error but do not clear running here; Done/History will follow.
                self.chat.status = "Error".into();
            }
        }
    }
}

impl LlamaStudioApp {
    fn render_transcript_item(
        &self,
        idx: usize,
        item: &TranscriptItem,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = match item {
            TranscriptItem::Reasoning { collapsed, .. }
            | TranscriptItem::Tool { collapsed, .. } => Some(*collapsed),
            _ => None,
        };

        let header: Option<(String, gpui::Rgba)> = match item {
            TranscriptItem::Reasoning { collapsed, text } => {
                let preview: String = text.chars().take(80).collect::<String>().replace('\n', " ");
                let label = if *collapsed {
                    format!("▶ Thinking ({} chars)  {}", text.chars().count(), preview)
                } else {
                    format!("▼ Thinking ({} chars)", text.chars().count())
                };
                Some((label, rgb(0xa0a0a0)))
            }
            TranscriptItem::Tool {
                name,
                summary,
                ok,
                collapsed,
                ..
            } => {
                let icon = if *collapsed { "▶" } else { "▼" };
                let status = if *ok { "ok" } else { "error" };
                Some((
                    format!("{icon} Tool {name} ({status}): {summary}"),
                    if *ok { rgb(0x7fbf7f) } else { rgb(0xff8a80) },
                ))
            }
            _ => None,
        };

        let body = match item {
            TranscriptItem::User(t) => div()
                .flex()
                .justify_end()
                .child(
                    div()
                        .max_w(px(720.))
                        .px(px(12.))
                        .py(px(8.))
                        .rounded_md()
                        .border_1()
                        .border_color(rgb(0x3a4a5a))
                        .bg(rgb(0x243447))
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(div().whitespace_normal().child(t.clone()))
                        .child(
                            div()
                                .id(("copy-user", idx))
                                .text_xs()
                                .text_color(rgb(0x9bb0c6))
                                .cursor_pointer()
                                .on_click(cx.listener(move |this, _, _w, cx| {
                                    this.copy_transcript_item(idx, cx)
                                }))
                                .child("Copy"),
                        ),
                )
                .into_any_element(),
            TranscriptItem::Assistant(t) => div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(div().whitespace_normal().child(if t.is_empty() {
                    "…".to_string()
                } else {
                    t.clone()
                }))
                .child(
                    div()
                        .id(("copy-assistant", idx))
                        .text_xs()
                        .text_color(rgb(0x888888))
                        .cursor_pointer()
                        .on_click(
                            cx.listener(move |this, _, _w, cx| this.copy_transcript_item(idx, cx)),
                        )
                        .child("Copy"),
                )
                .into_any_element(),
            TranscriptItem::Status(t) => div()
                .flex()
                .items_start()
                .gap(px(8.))
                .child(
                    div()
                        .flex_1()
                        .text_xs()
                        .text_color(rgb(0x888888))
                        .child(format!("[status] {t}")),
                )
                .child(
                    div()
                        .id(("copy-status", idx))
                        .text_xs()
                        .text_color(rgb(0x777777))
                        .cursor_pointer()
                        .on_click(
                            cx.listener(move |this, _, _w, cx| this.copy_transcript_item(idx, cx)),
                        )
                        .child("Copy"),
                )
                .into_any_element(),
            TranscriptItem::Error(t) => div()
                .flex()
                .items_start()
                .gap(px(8.))
                .child(
                    div()
                        .flex_1()
                        .text_xs()
                        .text_color(rgb(0xff8a80))
                        .child(format!("[error] {t}")),
                )
                .child(
                    div()
                        .id(("copy-error", idx))
                        .text_xs()
                        .text_color(rgb(0xaa7777))
                        .cursor_pointer()
                        .on_click(
                            cx.listener(move |this, _, _w, cx| this.copy_transcript_item(idx, cx)),
                        )
                        .child("Copy"),
                )
                .into_any_element(),
            TranscriptItem::Approval { command, cwd } => {
                let mut d = div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xffcc66))
                            .child("[approval required] shell command"),
                    )
                    .child(div().text_xs().child(command.clone()));
                if let Some(cwd) = cwd {
                    d = d.child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xaaaaaa))
                            .child(format!("cwd: {cwd}")),
                    );
                }
                d = d.child(
                    div()
                        .id(("copy-approval", idx))
                        .text_xs()
                        .text_color(rgb(0xaa9966))
                        .cursor_pointer()
                        .on_click(
                            cx.listener(move |this, _, _w, cx| this.copy_transcript_item(idx, cx)),
                        )
                        .child("Copy"),
                );
                d.into_any_element()
            }
            TranscriptItem::Reasoning { text, collapsed } => {
                let (label, color) = header.clone().unwrap();
                let row = div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id(("reasoning-toggle", idx))
                            .flex_1()
                            .text_xs()
                            .text_color(color)
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.chat.toggle_collapsed(idx);
                                cx.notify();
                            }))
                            .child(label),
                    )
                    .child(
                        div()
                            .id(("copy-reasoning", idx))
                            .text_xs()
                            .text_color(rgb(0x888888))
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _w, cx| {
                                this.copy_transcript_item(idx, cx)
                            }))
                            .child("Copy"),
                    );
                let mut block = div().flex().flex_col().gap(px(4.)).child(row);
                if !*collapsed {
                    block = block.child(
                        div()
                            .pl(px(10.))
                            .text_xs()
                            .text_color(rgb(0xb0b0b0))
                            .whitespace_normal()
                            .child(text.clone()),
                    );
                }
                block.into_any_element()
            }
            TranscriptItem::Tool {
                name: _,
                summary: _,
                output,
                ok: _,
                collapsed,
            } => {
                let (label, color) = header.clone().unwrap();
                let row = div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id(("tool-toggle", idx))
                            .flex_1()
                            .text_xs()
                            .text_color(color)
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.chat.toggle_collapsed(idx);
                                cx.notify();
                            }))
                            .child(label),
                    )
                    .child(
                        div()
                            .id(("copy-tool", idx))
                            .text_xs()
                            .text_color(rgb(0x888888))
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _w, cx| {
                                this.copy_transcript_item(idx, cx)
                            }))
                            .child("Copy"),
                    );
                let mut block = div().flex().flex_col().gap(px(4.)).child(row);
                if !*collapsed {
                    let mut out = output.clone();
                    if out.chars().count() > 4000 {
                        out = out.chars().take(4000).collect::<String>() + "\n[truncated]";
                    }
                    block = block.child(
                        div()
                            .pl(px(10.))
                            .text_xs()
                            .text_color(rgb(0xc8c8c8))
                            .whitespace_normal()
                            .child(out),
                    );
                }
                block.into_any_element()
            }
        };

        let _ = collapsed;
        body
    }
}

impl Render for LlamaStudioApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let shell_label = format!("Shell: {}", self.settings.shell_posture.label());
        let web_label = format!("Web: {}", self.settings.web_posture.label());
        let sandbox_on = self.settings.shell_sandbox;
        let sandbox_label = format!("Sandbox: {}", if sandbox_on { "On" } else { "Off" });
        let status = self.chat.status.clone();
        let running = self.chat.running;
        let pending_approval = self.chat.pending_approval_id.is_some();
        let models_loading = self.models_loading;
        let timing_label = self.chat.timing_label.clone();

        let view = cx.entity().downgrade();
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x1e1e1e))
            .text_color(rgb(0xd4d4d4))
            .context_menu({
                let view = view.clone();
                move |menu, _window, _cx| {
                    let model = {
                        // menu is built fresh; we can't read live state here except via captured clones.
                        // Use static labels; actions operate on current live state.
                        "current model".to_string()
                    };
                    let _ = model;
                    menu.item(PopupMenuItem::label("Model"))
                        .item(PopupMenuItem::new("Shell posture: toggle Ask/Auto").on_click({
                            let view = view.clone();
                            move |_, _window, cx| {
                                _ = view.update(cx, |this, cx| {
                                    this.cycle_shell();
                                    cx.notify();
                                });
                            }
                        }))
                        .item(PopupMenuItem::new("Web posture: toggle Off/Fetch/Search").on_click({
                            let view = view.clone();
                            move |_, _window, cx| {
                                _ = view.update(cx, |this, cx| {
                                    this.cycle_web();
                                    cx.notify();
                                });
                            }
                        }))
                        .item(PopupMenuItem::new("Sandbox: toggle On/Off").on_click({
                            let view = view.clone();
                            move |_, _window, cx| {
                                _ = view.update(cx, |this, cx| {
                                    this.toggle_sandbox();
                                    cx.notify();
                                });
                            }
                        }))
                        .item(PopupMenuItem::new("Workspace... (not implemented)").on_click({
                            let view = view.clone();
                            move |_, _window, cx| {
                                _ = view.update(cx, |this, cx| {
                                    this.chat.items.push(TranscriptItem::Status(
                                        "Workspace picker not implemented yet.".into(),
                                    ));
                                    cx.notify();
                                });
                            }
                        }))
                        .separator()
                        .item(PopupMenuItem::label("Session (current model)"))
                        .item(PopupMenuItem::new("New chat").on_click({
                            let view = view.clone();
                            move |_, window, cx| {
                                _ = view.update(cx, |this, cx| this.new_chat(window, cx));
                            }
                        }))
                        .item(PopupMenuItem::new("Copy transcript").on_click({
                            let view = view.clone();
                            move |_, _window, cx| {
                                _ = view.update(cx, |this, cx| this.copy_transcript(cx));
                            }
                        }))
                        .item(PopupMenuItem::new("Reload saved session").on_click({
                            let view = view.clone();
                            move |_, window, cx| {
                                _ = view.update(cx, |this, cx| this.reload_saved_session(window, cx));
                            }
                        }))
                        .item(PopupMenuItem::new("Delete saved session").on_click({
                            let view = view.clone();
                            move |_, window, cx| {
                                _ = view.update(cx, |this, cx| this.delete_saved_session(window, cx));
                            }
                        }))
                        .separator()
                        .item(PopupMenuItem::label("Server / Settings"))
                        .item(PopupMenuItem::new("Sync models").on_click({
                            let view = view.clone();
                            move |_, window, cx| {
                                _ = view.update(cx, |this, cx| this.refresh_models(window, cx));
                            }
                        }))
                        .item(PopupMenuItem::new("Server endpoint... (use top bar)").on_click({
                            let view = view.clone();
                            move |_, _window, cx| {
                                _ = view.update(cx, |this, cx| {
                                    this.chat.items.push(TranscriptItem::Status(
                                        "Server endpoint is editable in the top bar.".into(),
                                    ));
                                    cx.notify();
                                });
                            }
                        }))
                        .item(PopupMenuItem::new("Restart server (gated)").on_click({
                            let view = view.clone();
                            move |_, window, cx| {
                                _ = view.update(cx, |this, cx| this.request_server_restart(window, cx));
                            }
                        }))
                        .item(PopupMenuItem::new("Edit model config... (not implemented)").on_click({
                            let view = view.clone();
                            move |_, _window, cx| {
                                _ = view.update(cx, |this, cx| {
                                    this.chat.items.push(TranscriptItem::Status(
                                        "Model config editor not implemented yet (edit router/models preset manually).".into(),
                                    ));
                                    cx.notify();
                                });
                            }
                        }))
                }
            })
            .child(
                div()
                    .h(px(44.))
                    .px(px(12.))
                    .flex()
                    .items_center()
                    .gap(px(12.))
                    .border_b_1()
                    .border_color(rgb(0x333333))
                    .child(div().text_sm().font_weight(FontWeight::MEDIUM).child("Llama Studio"))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x888888))
                            .child("chat-central local agent"),
                    )
                    .child(
                        div()
                            .id("copy-transcript")
                            .px(px(8.))
                            .py(px(4.))
                            .rounded_sm()
                            .bg(rgb(0x3a3a3a))
                            .text_xs()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _w, cx| this.copy_transcript(cx)))
                            .child("Copy chat"),
                    )
                    .child(div().flex_1())
                    .child(div().w(px(280.)).min_w(px(120.)).child(Input::new(&self.server_input).xsmall()))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(div().w(px(260.)).min_w(px(120.)).child(
                                Select::new(&self.model_select)
                                    .placeholder("Select model...")
                                    .with_size(gpui_component::Size::Small),
                            ))
                            .child(
                                div()
                                    .id("refresh-models")
                                    .px(px(8.))
                                    .py(px(4.))
                                    .rounded_sm()
                                    .bg(rgb(0x3a3a3a))
                                    .text_xs()
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, window, cx| this.refresh_models(window, cx)))
                                    .child(if models_loading { "Syncing..." } else { "Sync" }),
                            )
                            .child(
                                div()
                                    .id("new-chat")
                                    .px(px(8.))
                                    .py(px(4.))
                                    .rounded_sm()
                                    .bg(rgb(0x3a3a3a))
                                    .text_xs()
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, window, cx| this.new_chat(window, cx)))
                                    .child("New chat"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .p(px(12.))
                    .gap(px(8.))
                    .child({
                        let mut col = div()
                            .id("transcript")
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scroll()
                            .track_scroll(&self.transcript_scroll)
                            .border_1()
                            .border_color(rgb(0x333333))
                            .rounded_md()
                            .p(px(12.))
                            .text_sm()
                            .flex()
                            .flex_col()
                            .gap(px(8.));
                        if self.chat.items.is_empty() {
                            col = col.child(
                                div().text_color(rgb(0x888888)).child(
                                    "Chat is the central panel. Streaming replies and tool activity will appear here.

Set a model/server, pick a workspace, then ask something. Use the bottom toggles for Shell/Web posture."
                                )
                            );
                        } else {
                            for idx in 0..self.chat.items.len() {
                                let item = self.chat.items[idx].clone();
                                col = col.child(self.render_transcript_item(idx, &item, cx));
                            }
                        }
                        col
                    })
                    .when(pending_approval, |this| {
                        this.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .p(px(8.))
                                .rounded_md()
                                .bg(rgb(0x3a2d00))
                                .border_1()
                                .border_color(rgb(0x6a5300))
                                .child(
                                    div()
                                        .text_xs()
                                        .flex_1()
                                        .child("Shell command needs approval (Shell posture: Ask)."),
                                )
                                .child(
                                    div()
                                        .id("approve-cmd")
                                        .px(px(10.))
                                        .py(px(4.))
                                        .rounded_sm()
                                        .bg(rgb(0x2e7d32))
                                        .text_xs()
                                        .cursor_pointer()
                                        .on_click(cx.listener(|this, _, window, cx| this.approve(true, window, cx)))
                                        .child("Approve"),
                                )
                                .child(
                                    div()
                                        .id("reject-cmd")
                                        .px(px(10.))
                                        .py(px(4.))
                                        .rounded_sm()
                                        .bg(rgb(0x8b2c2c))
                                        .text_xs()
                                        .cursor_pointer()
                                        .on_click(cx.listener(|this, _, window, cx| this.approve(false, window, cx)))
                                        .child("Reject"),
                                ),
                        )
                    })
                    .child(
                        div()
                            .border_1()
                            .border_color(rgb(0x444444))
                            .rounded_md()
                            .bg(rgb(0x252526))
                            .child(div().p(px(8.)).child(Textarea::new(&self.input).small()))
                            .child(
                                div()
                                    .h(px(36.))
                                    .px(px(10.))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .border_t_1()
                                    .border_color(rgb(0x333333))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(8.))
                                            .child(
                                                div()
                                                    .id("shell-posture")
                                                    .px(px(8.))
                                                    .py(px(4.))
                                                    .rounded_sm()
                                                    .bg(rgb(0x3a3a3a))
                                                    .text_xs()
                                                    .cursor_pointer()
                                                    .on_click(cx.listener(|this, _, _window, cx| {
                                                        this.cycle_shell();
                                                        cx.notify();
                                                    }))
                                                    .child(shell_label),
                                            )
                                            .child(
                                                div()
                                                    .id("web-posture")
                                                    .px(px(8.))
                                                    .py(px(4.))
                                                    .rounded_sm()
                                                    .bg(rgb(0x3a3a3a))
                                                    .text_xs()
                                                    .cursor_pointer()
                                                    .on_click(cx.listener(|this, _, _window, cx| {
                                                        this.cycle_web();
                                                        cx.notify();
                                                    }))
                                                    .child(web_label),
                                            )
                                            .child(
                                                div()
                                                    .id("shell-sandbox")
                                                    .px(px(8.))
                                                    .py(px(4.))
                                                    .rounded_sm()
                                                    .bg(if sandbox_on { rgb(0x3a3a3a) } else { rgb(0x6a1f1f) })
                                                    .text_xs()
                                                    .cursor_pointer()
                                                    .on_click(cx.listener(|this, _, _window, cx| {
                                                        this.toggle_sandbox();
                                                        cx.notify();
                                                    }))
                                                    .child(sandbox_label),
                                            )
                                            .child(div().text_xs().text_color(rgb(0x888888)).child(status)),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(8.))
                                            .when_some(timing_label, |this, label| {
                                                this.child(div().text_xs().text_color(rgb(0x6a9955)).child(label))
                                            })
                                            .child(
                                                div()
                                                    .id("stop-btn")
                                                    .px(px(10.))
                                                    .py(px(4.))
                                                    .rounded_sm()
                                                    .bg(if running { rgb(0x8b2c2c) } else { rgb(0x444444) })
                                                    .text_xs()
                                                    .cursor_pointer()
                                                    .on_click(cx.listener(|this, _, window, cx| this.stop(window, cx)))
                                                    .child("Stop"),
                                            )
                                            .child(
                                                div()
                                                    .id("send-btn")
                                                    .px(px(10.))
                                                    .py(px(4.))
                                                    .rounded_sm()
                                                    .bg(rgb(0x0e639c))
                                                    .text_xs()
                                                    .text_color(rgb(0xffffff))
                                                    .cursor_pointer()
                                                    .on_click(cx.listener(|this, _, window, cx| this.send(window, cx)))
                                                    .child(if running { "Running..." } else { "Send" }),
                                            ),
                                    ),
                            ),
                    ),
            )
    }
}
