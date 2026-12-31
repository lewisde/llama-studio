use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::channel::mpsc;
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};

use crate::agent::posture::{ShellPosture, WebPosture};
use crate::agent::prompt::system_prompt;
use crate::agent::tools;
use crate::llm::client::LlmClient;
use crate::llm::slots::SlotCache;
use crate::llm::stream::{AccumulatedToolCall, SseEvent, StreamTimings, Usage};
use crate::llm::types::{ChatMessage, FunctionCall, ToolCall};

static TURN_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    pub shell_posture: ShellPosture,
    pub web_posture: WebPosture,
    pub max_steps: usize,
    pub max_tool_output_chars: usize,
    /// Confine shell cwd to the workspace root. `true` (default) enforces the sandbox.
    pub shell_sandbox: bool,
    /// Optional per-session KV cache persistence (needs server `--slot-save-path`).
    pub slot_cache: Option<SlotCache>,
    /// SearXNG base URL for web_search (env SEARXNG_URL overrides this when set).
    pub searxng_base_url: Option<String>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            shell_posture: ShellPosture::Ask,
            web_posture: WebPosture::Fetch,
            max_steps: 16,
            max_tool_output_chars: tools::shell::MAX_OUTPUT_CHARS,
            shell_sandbox: true,
            slot_cache: None,
            searxng_base_url: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TurnInput {
    pub workspace_root: PathBuf,
    pub history: Vec<ChatMessage>, // user/assistant history (no system, no current user)
    pub user_text: String,
}

#[derive(Debug, Clone)]
pub enum AgentEvent {
    AssistantDelta(String),
    ReasoningDelta(String),
    AssistantMessage(String),
    ToolStarted {
        id: String,
        name: String,
        arguments: String,
    },
    ToolFinished {
        id: String,
        name: String,
        ok: bool,
        summary: String,
        output: String,
    },
    ApprovalRequested {
        id: String,
        command: String,
        cwd: Option<String>,
    },
    /// Generation timing for one streamed step (server timings preferred).
    StepTiming {
        eval_ms: u64,
        tokens_per_sec: Option<f64>,
        completion_tokens: Option<u32>,
        prompt_tokens: Option<u32>,
    },
    /// Canonical conversation history to persist for the next turn.
    /// Emitted on successful completion (and may be emitted on error/cancel with a
    /// rolled-back history so the next turn doesn't send a dangling user message).
    History(Vec<ChatMessage>),
    Done,
    Error(String),
}

#[derive(Clone)]
pub struct AgentRuntime {
    llm: LlmClient,
    /// Shared so UI toggles (posture/sandbox) apply to running turns.
    config: Arc<Mutex<AgentConfig>>,
}

fn snapshot(config: &Arc<Mutex<AgentConfig>>) -> AgentConfig {
    config.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

impl AgentRuntime {
    pub fn new(llm: LlmClient, config: Arc<Mutex<AgentConfig>>) -> Self {
        Self { llm, config }
    }

    pub fn config_snapshot(&self) -> AgentConfig {
        snapshot(&self.config)
    }

    pub fn spawn_turn(
        &self,
        input: TurnInput,
        cancel: Arc<AtomicBool>,
        approvals: mpsc::UnboundedReceiver<(String, bool)>,
    ) -> mpsc::UnboundedReceiver<AgentEvent> {
        let (mut tx, rx) = mpsc::unbounded::<AgentEvent>();
        let llm = self.llm.clone();
        let config = self.config.clone();
        let turn_id = TURN_COUNTER.fetch_add(1, Ordering::Relaxed);
        crate::shared_tokio_runtime().spawn(async move {
            let slot_cache = snapshot(&config).slot_cache;
            let base_url = llm.base_url.clone();
            let model = llm.model.clone();

            if let Some(cache) = &slot_cache {
                let cleanup_cache = cache.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    cleanup_cache.cleanup(Duration::from_secs(7 * 24 * 3600));
                })
                .await;
                // Best-effort restore (no-op when the server reports slots unsupported).
                let _ = cache.restore(&base_url, &model).await;
            }

            let result = run_turn(
                llm.clone(),
                config,
                input,
                turn_id,
                cancel.clone(),
                approvals,
                &mut tx,
            )
            .await;

            match result {
                Ok(TurnOutcome {
                    history,
                    cancelled: false,
                }) => {
                    let _ = tx.send(AgentEvent::History(history)).await;
                    let _ = tx.send(AgentEvent::Done).await;
                    // Save after Done so the UI never waits on slot persistence.
                    if !cancel.load(Ordering::Relaxed)
                        && let Some(cache) = &slot_cache
                    {
                        let cache = cache.clone();
                        let base_url = base_url.clone();
                        let model = model.clone();
                        tokio::spawn(async move {
                            let _ = cache.save(&base_url, &model).await;
                        });
                    }
                }
                Ok(TurnOutcome {
                    history,
                    cancelled: true,
                }) => {
                    let _ = tx.send(AgentEvent::History(history)).await;
                    let _ = tx.send(AgentEvent::Done).await;
                }
                Err(err) => {
                    // Roll back to pre-turn history so the next request doesn't carry a
                    // dangling/unanswered user message or partial tool exchange.
                    let _ = tx.send(AgentEvent::History(err.history)).await;
                    let _ = tx.send(AgentEvent::Error(err.message)).await;
                    let _ = tx.send(AgentEvent::Done).await;
                }
            }
        });
        rx
    }
}

struct TurnOutcome {
    history: Vec<ChatMessage>,
    cancelled: bool,
}

struct TurnError {
    message: String,
    history: Vec<ChatMessage>,
}

impl TurnError {
    fn new(message: impl Into<String>, history: Vec<ChatMessage>) -> Self {
        Self {
            message: message.into(),
            history,
        }
    }
}

async fn run_turn(
    llm: LlmClient,
    live: Arc<Mutex<AgentConfig>>,
    input: TurnInput,
    turn_id: u64,
    cancel: Arc<AtomicBool>,
    mut approvals: mpsc::UnboundedReceiver<(String, bool)>,
    tx: &mut mpsc::UnboundedSender<AgentEvent>,
) -> Result<TurnOutcome, TurnError> {
    let original_history = input.history.clone();
    let mut config = snapshot(&live);
    let mut messages = Vec::new();
    messages.push(ChatMessage::system(system_prompt(
        &input.workspace_root,
        config.shell_posture,
        config.web_posture,
        searxng_base_url(&config).as_deref(),
    )));
    messages.extend(input.history);
    messages.push(ChatMessage::user(input.user_text.clone()));
    let mut tool_exchange_started = false;

    for step in 0..config.max_steps.max(1) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(TurnOutcome {
                history: original_history,
                cancelled: true,
            });
        }
        config = snapshot(&live);
        let tool_defs = tools::tool_definitions(config.shell_posture, config.web_posture);

        let (mut deltas, handle) = llm.chat_completions_stream(messages.clone(), tool_defs, None);
        let mut acc = crate::llm::stream::StreamAccumulator::default();
        let mut saw_any = false;
        let mut saw_done = false;
        let mut stream_error: Option<String> = None;
        let stream_start = Instant::now();
        let mut first_activity_at: Option<Instant> = None;
        let mut usage: Option<Usage> = None;
        let mut timings: Option<StreamTimings> = None;

        loop {
            if cancel.load(Ordering::Relaxed) {
                handle.abort();
                return Ok(TurnOutcome {
                    history: original_history,
                    cancelled: true,
                });
            }
            let next = tokio::select! {
                biased;
                _ = wait_cancel_flag(&cancel) => {
                    handle.abort();
                    let history = if tool_exchange_started {
                        let mut repaired = messages.clone();
                        repair_dangling_tool_calls(&mut repaired);
                        committed_history(&repaired)
                    } else {
                        original_history.clone()
                    };
                    return Ok(TurnOutcome { history, cancelled: true });
                }
                ev = deltas.next() => ev,
            };
            let Some(ev) = next else { break };
            match ev {
                SseEvent::Chunk(chunk) => {
                    saw_any = true;
                    usage = chunk.usage.or(usage);
                    timings = chunk.timings.or(timings);
                    for choice in &chunk.choices {
                        if let Some(reasoning) = &choice.delta.reasoning_content
                            && !reasoning.is_empty()
                        {
                            first_activity_at.get_or_insert_with(Instant::now);
                            let _ = tx.send(AgentEvent::ReasoningDelta(reasoning.clone())).await;
                        }
                        if let Some(content) = &choice.delta.content
                            && !content.is_empty()
                        {
                            first_activity_at.get_or_insert_with(Instant::now);
                            let _ = tx.send(AgentEvent::AssistantDelta(content.clone())).await;
                        }
                        if choice.delta.tool_calls.is_some() {
                            first_activity_at.get_or_insert_with(Instant::now);
                        }
                    }
                    acc.apply(&chunk);
                }
                SseEvent::Done => {
                    saw_done = true;
                    break;
                }
                SseEvent::Malformed(line) => {
                    eprintln!(
                        "[llama-studio] ignoring malformed SSE line: {}",
                        line.chars().take(200).collect::<String>()
                    );
                }
                SseEvent::Error(msg) => {
                    stream_error = Some(msg);
                    break;
                }
            }
        }

        if cancel.load(Ordering::Relaxed) {
            handle.abort();
            let history = if tool_exchange_started {
                let mut repaired = messages.clone();
                repair_dangling_tool_calls(&mut repaired);
                committed_history(&repaired)
            } else {
                original_history.clone()
            };
            return Ok(TurnOutcome {
                history,
                cancelled: true,
            });
        }
        if let Some(msg) = stream_error {
            let history = rollback_or_preserve(&original_history, &messages, tool_exchange_started);
            return Err(TurnError::new(
                format!(
                    "{msg}\n\n(context preserved: your message was kept; retry when the server/model is ready)"
                ),
                history,
            ));
        }
        if !saw_any && acc.text.is_empty() && acc.reasoning.is_empty() && acc.tool_calls.is_empty()
        {
            let history = rollback_or_preserve(&original_history, &messages, tool_exchange_started);
            return Err(TurnError::new("model returned no output\n\n(context preserved: your message was kept; retry when the server/model is ready)".to_string(), history));
        }
        // A stream that ended without [DONE]/finish_reason is treated as an error by
        // the client now, but keep a defensive check here too.
        if !saw_done
            && acc.finish_reason.is_none()
            && saw_any
            && acc.tool_calls.is_empty()
            && acc.text.is_empty()
        {
            let history = rollback_or_preserve(&original_history, &messages, tool_exchange_started);
            return Err(TurnError::new("model stream ended unexpectedly before producing output\n\n(context preserved: your message was kept; retry when the server/model is ready)".to_string(), history));
        }

        if saw_any {
            let (eval_ms, tokens_per_sec, completion_tokens, prompt_tokens) =
                timing_from(timings, usage, stream_start, first_activity_at);
            let _ = tx
                .send(AgentEvent::StepTiming {
                    eval_ms,
                    tokens_per_sec,
                    completion_tokens,
                    prompt_tokens,
                })
                .await;
        }

        let tool_calls = normalized_tool_calls(&acc, turn_id, step);
        if !tool_calls.is_empty() {
            let assistant_content = if acc.text.is_empty() {
                None
            } else {
                Some(acc.text.clone())
            };
            messages.push(ChatMessage {
                role: "assistant".into(),
                content: assistant_content,
                tool_calls: Some(tool_calls.clone()),
                tool_call_id: None,
            });
            tool_exchange_started = true;

            for call in &tool_calls {
                if cancel.load(Ordering::Relaxed) {
                    let mut repaired = messages.clone();
                    repair_dangling_tool_calls(&mut repaired);
                    return Ok(TurnOutcome {
                        history: committed_history(&repaired),
                        cancelled: true,
                    });
                }
                let id = call.id.clone();
                let name = call.function.name.clone();
                let arguments = call.function.arguments.clone();
                let _ = tx
                    .send(AgentEvent::ToolStarted {
                        id: id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                    })
                    .await;

                let result = execute_tool_call(
                    &config,
                    &input.workspace_root,
                    &id,
                    &name,
                    &arguments,
                    &mut approvals,
                    tx,
                    &cancel,
                )
                .await;

                match result {
                    Ok(r) => {
                        let _ = tx
                            .send(AgentEvent::ToolFinished {
                                id: id.clone(),
                                name: name.clone(),
                                ok: r.ok,
                                summary: r.summary.clone(),
                                output: r.content.clone(),
                            })
                            .await;
                        messages.push(ChatMessage::tool_result(
                            id,
                            truncate_for_model(&r.content, config.max_tool_output_chars),
                        ));
                    }
                    Err(ToolExecError::Cancelled) => {
                        let mut repaired = messages.clone();
                        repair_dangling_tool_calls(&mut repaired);
                        return Ok(TurnOutcome {
                            history: committed_history(&repaired),
                            cancelled: true,
                        });
                    }
                    Err(ToolExecError::Fatal(msg)) => {
                        // Preserve completed tool exchange; append an error result for this tool so history stays well-formed.
                        messages.push(ChatMessage::tool_result(
                            id.clone(),
                            truncate_for_model(
                                &format!("error: {msg}"),
                                config.max_tool_output_chars,
                            ),
                        ));
                        return Err(TurnError::new(msg, committed_history(&messages)));
                    }
                }
            }
            // Continue loop so the model can respond to tool results.
            continue;
        }

        // No native tool calls: prompted-tool fallback (JSON emitted as text).
        let text = acc.text;
        if let Some(call) = parse_prompted_tool_call(&text) {
            let id = format!("prompted-{turn_id}-{step}-{}", sanitize_id_part(&call.name));
            let name = call.name.clone();
            let arguments = call.arguments.clone();
            // Record a proper assistant tool_call message (NOT the raw JSON blob as
            // plain assistant content) so the following role:"tool" message is valid.
            messages.push(ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: id.clone(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: name.clone(),
                        arguments: arguments.clone(),
                    },
                }]),
                tool_call_id: None,
            });
            tool_exchange_started = true;
            let _ = tx
                .send(AgentEvent::ToolStarted {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: arguments.clone(),
                })
                .await;
            let result = execute_tool_call(
                &config,
                &input.workspace_root,
                &id,
                &name,
                &arguments,
                &mut approvals,
                tx,
                &cancel,
            )
            .await;
            match result {
                Ok(r) => {
                    let _ = tx
                        .send(AgentEvent::ToolFinished {
                            id: id.clone(),
                            name: name.clone(),
                            ok: r.ok,
                            summary: r.summary,
                            output: r.content.clone(),
                        })
                        .await;
                    messages.push(ChatMessage::tool_result(
                        id,
                        truncate_for_model(&r.content, config.max_tool_output_chars),
                    ));
                }
                Err(ToolExecError::Cancelled) => {
                    return Ok(TurnOutcome {
                        history: committed_history(&messages),
                        cancelled: true,
                    });
                }
                Err(ToolExecError::Fatal(msg)) => {
                    messages.push(ChatMessage::tool_result(
                        id.clone(),
                        truncate_for_model(&format!("error: {msg}"), config.max_tool_output_chars),
                    ));
                    return Err(TurnError::new(msg, committed_history(&messages)));
                }
            }
            continue;
        }

        // Final assistant answer.
        if !text.trim().is_empty() {
            let _ = tx.send(AgentEvent::AssistantMessage(text.clone())).await;
        } else if !acc.reasoning.trim().is_empty() {
            // Thinking-only response with no visible content.
            let fallback = "(model produced reasoning but no final answer)".to_string();
            let _ = tx
                .send(AgentEvent::AssistantMessage(fallback.clone()))
                .await;
            messages.push(ChatMessage::assistant(fallback));
            // Commit history including the synthetic assistant message.
            let committed = committed_history(&messages);
            return Ok(TurnOutcome {
                history: committed,
                cancelled: false,
            });
        } else {
            let history = rollback_or_preserve(&original_history, &messages, tool_exchange_started);
            return Err(TurnError::new(
                "model returned no final answer".to_string(),
                history,
            ));
        }
        messages.push(ChatMessage::assistant(text));
        let committed = committed_history(&messages);
        return Ok(TurnOutcome {
            history: committed,
            cancelled: false,
        });
    }

    Err(TurnError::new(
        "agent reached max steps without a final answer".to_string(),
        rollback_or_preserve(&original_history, &messages, tool_exchange_started),
    ))
}

fn committed_history(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    // Drop the leading system prompt; keep user/assistant/tool messages.
    messages
        .iter()
        .filter(|m| m.role != "system")
        .cloned()
        .collect()
}

/// Preserve progress whenever history is well-formed. If a tool exchange was interrupted
/// mid-batch, synthesize error results for missing tool calls so context is retained.
fn rollback_or_preserve(
    original_history: &[ChatMessage],
    messages: &[ChatMessage],
    tool_exchange_started: bool,
) -> Vec<ChatMessage> {
    if !tool_exchange_started {
        return committed_history(messages);
    }
    let mut repaired = messages.to_vec();
    repair_dangling_tool_calls(&mut repaired);
    let committed = committed_history(&repaired);
    // If repair somehow failed to produce a sane history, fall back.
    if committed.is_empty() && !original_history.is_empty() {
        original_history.to_vec()
    } else {
        committed
    }
}

fn repair_dangling_tool_calls(messages: &mut Vec<ChatMessage>) {
    // Find the last assistant message that contains tool_calls and ensure every id has a tool result.
    let Some((assistant_idx, tool_ids)) = messages.iter().enumerate().rev().find_map(|(i, m)| {
        if m.role == "assistant"
            && let Some(calls) = &m.tool_calls
        {
            let ids: Vec<String> = calls.iter().map(|c| c.id.clone()).collect();
            if !ids.is_empty() {
                return Some((i, ids));
            }
        }
        None
    }) else {
        return;
    };
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for m in messages.iter().skip(assistant_idx + 1) {
        if m.role == "tool"
            && let Some(id) = &m.tool_call_id
        {
            seen.insert(id.clone());
        }
    }
    for id in tool_ids {
        if !seen.contains(&id) {
            messages.push(ChatMessage::tool_result(
                id,
                "error: tool execution interrupted before result was produced".to_string(),
            ));
        }
    }
}

fn timing_from(
    timings: Option<StreamTimings>,
    usage: Option<Usage>,
    stream_start: Instant,
    first_activity_at: Option<Instant>,
) -> (u64, Option<f64>, Option<u32>, Option<u32>) {
    if let Some(t) = timings {
        let eval_ms = if t.predicted_ms > 0.0 {
            t.predicted_ms.round() as u64
        } else {
            0
        };
        let tps = if t.predicted_per_second > 0.0 {
            Some(t.predicted_per_second)
        } else if t.predicted_n > 0 && t.predicted_ms > 0.0 {
            Some((t.predicted_n as f64) / (t.predicted_ms / 1000.0))
        } else {
            None
        };
        let completion = if t.predicted_n > 0 {
            Some(t.predicted_n)
        } else {
            usage.map(|u| u.completion_tokens)
        };
        let prompt = if t.prompt_n > 0 {
            Some(t.prompt_n)
        } else {
            usage.map(|u| u.prompt_tokens)
        };
        return (eval_ms, tps, completion, prompt);
    }
    let eval_start = first_activity_at.unwrap_or(stream_start);
    let eval_ms = Instant::now()
        .saturating_duration_since(eval_start)
        .as_millis() as u64;
    let completion_tokens = usage.map(|u| u.completion_tokens);
    let prompt_tokens = usage.map(|u| u.prompt_tokens);
    let tokens_per_sec = usage
        .filter(|u| u.completion_tokens > 0 && eval_ms > 0)
        .map(|u| u.completion_tokens as f64 / (eval_ms as f64 / 1000.0));
    (eval_ms, tokens_per_sec, completion_tokens, prompt_tokens)
}

fn normalized_tool_calls(
    acc: &crate::llm::stream::StreamAccumulator,
    turn_id: u64,
    step: usize,
) -> Vec<ToolCall> {
    let mut out = Vec::new();
    let mut seen_ids = std::collections::HashSet::new();
    for (i, c) in acc.tool_calls.iter().enumerate() {
        let name = c.name.trim();
        if name.is_empty() {
            continue;
        }
        let mut id = if c.id.trim().is_empty() {
            format!("call-{turn_id}-{step}-{i}-{}", sanitize_id_part(name))
        } else {
            c.id.clone()
        };
        if !seen_ids.insert(id.clone()) {
            let mut n = 2usize;
            loop {
                let candidate = format!("{id}-{n}");
                if seen_ids.insert(candidate.clone()) {
                    id = candidate;
                    break;
                }
                n += 1;
            }
        }
        out.push(ToolCall {
            id,
            kind: "function".into(),
            function: FunctionCall {
                name: name.to_string(),
                arguments: c.arguments.clone(),
            },
        });
    }
    out
}

fn sanitize_id_part(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    if out.is_empty() {
        out.push_str("tool");
    }
    out
}

#[derive(Debug)]
enum ToolExecError {
    Cancelled,
    Fatal(String),
}

#[allow(clippy::too_many_arguments)]
async fn execute_tool_call(
    config: &AgentConfig,
    workspace_root: &Path,
    id: &str,
    name: &str,
    arguments: &str,
    approvals: &mut mpsc::UnboundedReceiver<(String, bool)>,
    tx: &mut mpsc::UnboundedSender<AgentEvent>,
    cancel: &Arc<AtomicBool>,
) -> Result<tools::ToolResult, ToolExecError> {
    match name {
        "shell" => {
            let (command, cwd) = parse_shell_command(arguments);
            if config.shell_posture == ShellPosture::Ask {
                let _ = tx
                    .send(AgentEvent::ApprovalRequested {
                        id: id.to_string(),
                        command: command.clone(),
                        cwd: cwd.clone(),
                    })
                    .await;
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(ToolExecError::Cancelled);
                    }
                    let msg = tokio::select! {
                        biased;
                        _ = wait_cancel_flag(cancel) => None,
                        m = approvals.next() => m,
                    };
                    match msg {
                        Some((approved_id, approved)) if approved_id == id => {
                            if !approved {
                                return Ok(tools::ToolResult {
                                    ok: false,
                                    name: name.into(),
                                    summary: "shell: rejected by user".into(),
                                    content: "error: user rejected this command".into(),
                                });
                            }
                            break;
                        }
                        Some(_) => continue, // stale/other id
                        None => {
                            // Channel closed (UI dropped sender). Treat as cancel when the
                            // turn was cancelled; otherwise fail the turn rather than
                            // spinning through max_steps.
                            if cancel.load(Ordering::Relaxed) {
                                return Err(ToolExecError::Cancelled);
                            }
                            return Err(ToolExecError::Fatal(
                                "approval channel closed before a decision was received".into(),
                            ));
                        }
                    }
                }
            }
            Ok(tools::shell::run_with_cancel(
                arguments,
                workspace_root,
                config.shell_sandbox,
                Some(cancel.as_ref()),
            )
            .await)
        }
        "web_search" => {
            if config.web_posture != WebPosture::Search {
                return Ok(tools::ToolResult {
                    ok: false,
                    name: name.into(),
                    summary: "web_search: disabled".into(),
                    content: "error: web_search tool is disabled by posture".into(),
                });
            }
            Ok(tools::search::search(arguments, searxng_base_url(config).as_deref()).await)
        }
        "web_fetch" => {
            if config.web_posture == WebPosture::Off {
                return Ok(tools::ToolResult {
                    ok: false,
                    name: name.into(),
                    summary: "web_fetch: disabled".into(),
                    content: "error: web_fetch tool is disabled by posture".into(),
                });
            }
            Ok(tools::web::fetch(arguments).await)
        }
        "restart_server" => {
            let reason = parse_restart_reason(arguments);
            let command = if reason.is_empty() {
                "Restart managed llama-server/router".to_string()
            } else {
                format!("Restart managed llama-server/router ({reason})")
            };
            // Always gated: ask for permission each time (no bypass lock/posture).
            let approval_id = format!("restart_server:{id}");
            let _ = tx
                .send(AgentEvent::ApprovalRequested {
                    id: approval_id.clone(),
                    command,
                    cwd: None,
                })
                .await;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err(ToolExecError::Cancelled);
                }
                let msg = tokio::select! {
                    biased;
                    _ = wait_cancel_flag(cancel) => None,
                    m = approvals.next() => m,
                };
                match msg {
                    Some((approved_id, approved)) if approved_id == approval_id => {
                        if !approved {
                            return Ok(tools::ToolResult {
                                ok: false,
                                name: name.into(),
                                summary: "restart_server: rejected by user".into(),
                                content: "error: user rejected llama-server restart".into(),
                            });
                        }
                        return Ok(tools::ToolResult {
                            ok: true,
                            name: name.into(),
                            summary: "restart_server: approved".into(),
                            content: "llama-server restart approved by user. The app will restart the managed server.".into(),
                        });
                    }
                    Some(_) => continue,
                    None => {
                        if cancel.load(Ordering::Relaxed) {
                            return Err(ToolExecError::Cancelled);
                        }
                        return Err(ToolExecError::Fatal(
                            "approval channel closed before a decision was received".into(),
                        ));
                    }
                }
            }
        }
        other => Ok(tools::ToolResult {
            ok: false,
            name: other.into(),
            summary: format!("{other}: unknown tool"),
            content: format!("error: unknown tool '{other}'"),
        }),
    }
}

async fn wait_cancel_flag(cancel: &AtomicBool) {
    if cancel.load(Ordering::Relaxed) {
        return;
    }
    let mut interval = tokio::time::interval(Duration::from_millis(100));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        interval.tick().await;
        if cancel.load(Ordering::Relaxed) {
            return;
        }
    }
}

fn parse_shell_command(arguments: &str) -> (String, Option<String>) {
    let v: serde_json::Value = serde_json::from_str(arguments).unwrap_or_default();
    let command = v
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let cwd = v.get("cwd").and_then(|v| v.as_str()).map(|s| s.to_string());
    (command, cwd)
}

fn parse_restart_reason(arguments: &str) -> String {
    let v: serde_json::Value = serde_json::from_str(arguments).unwrap_or_default();
    v.get("reason")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string()
}

fn truncate_for_model(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push_str("\n[truncated]");
    out
}

#[derive(Debug, Deserialize)]
struct PromptedToolCall {
    tool_call: PromptedCall,
}

#[derive(Debug, Deserialize)]
struct PromptedCall {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

fn parse_prompted_tool_call(text: &str) -> Option<AccumulatedToolCall> {
    let trimmed = text.trim();
    let candidate = strip_code_fence(trimmed);
    let value: serde_json::Value = serde_json::from_str(candidate.as_ref()).ok()?;
    let parsed: PromptedToolCall = serde_json::from_value(value).ok()?;
    Some(AccumulatedToolCall {
        id: String::new(),
        name: parsed.tool_call.name,
        arguments: parsed.tool_call.arguments.to_string(),
    })
}

fn strip_code_fence(text: &str) -> std::borrow::Cow<'_, str> {
    let trimmed = text.trim();
    let Some(rest) = trimmed.strip_prefix("```") else {
        return std::borrow::Cow::Borrowed(trimmed);
    };
    let Some((_info, rest)) = rest.split_once('\n') else {
        return std::borrow::Cow::Borrowed(trimmed);
    };
    let rest = rest.trim_end();
    let Some(inner) = rest.strip_suffix("```") else {
        return std::borrow::Cow::Borrowed(trimmed);
    };
    std::borrow::Cow::Owned(inner.trim_end_matches(['\r', '\n']).to_string())
}

/// Resolve the SearXNG base URL: SEARXNG_URL env wins over config.
pub(crate) fn searxng_base_url(config: &AgentConfig) -> Option<String> {
    if let Ok(v) = std::env::var("SEARXNG_URL") {
        let v = v.trim();
        if !v.is_empty() {
            return Some(v.to_string());
        }
    }
    config
        .searxng_base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}
