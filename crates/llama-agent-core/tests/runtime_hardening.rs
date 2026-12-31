use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use llama_agent_core::agent::runtime::{AgentConfig, AgentEvent, AgentRuntime, TurnInput};
use llama_agent_core::agent::tools::{search, web};
use llama_agent_core::llm::client::LlmClient;
use llama_agent_core::llm::slots::SlotCache;
use llama_agent_core::{ShellPosture, WebPosture};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

type Handler = Arc<dyn Fn(usize, &str, String) -> (u16, String, String) + Send + Sync>;

async fn mock_server(handler: Handler) -> (String, Arc<Mutex<Vec<(String, String)>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let seen2 = seen.clone();
    let counter = Arc::new(AtomicUsize::new(0));
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let handler = handler.clone();
            let seen = seen2.clone();
            let counter = counter.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    let n = match sock.read(&mut tmp).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => n,
                    };
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(hdr_end) = find_subslice(&buf, b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&buf[..hdr_end]).to_string();
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let (k, v) = line.split_once(':')?;
                                if k.eq_ignore_ascii_case("content-length") {
                                    v.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        let total = hdr_end + 4 + content_len;
                        if buf.len() < total {
                            continue;
                        }
                        let body = String::from_utf8_lossy(&buf[hdr_end + 4..total]).to_string();
                        let first_line = headers.lines().next().unwrap_or("").to_string();
                        seen.lock()
                            .unwrap()
                            .push((first_line.clone(), body.clone()));
                        let path = first_line
                            .split_whitespace()
                            .nth(1)
                            .unwrap_or("")
                            .to_string();
                        let idx = counter.fetch_add(1, Ordering::SeqCst);
                        let (status, content_type, resp_body) = handler(idx, &path, body);
                        let head = format!(
                            "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            resp_body.len()
                        );
                        let _ = sock.write_all(head.as_bytes()).await;
                        let _ = sock.write_all(resp_body.as_bytes()).await;
                        return;
                    }
                }
            });
        }
    });
    (format!("http://127.0.0.1:{port}"), seen)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn sse_body(lines: &[&str]) -> String {
    let mut out = String::new();
    for line in lines {
        out.push_str("data: ");
        out.push_str(line);
        out.push_str("\n\n");
    }
    out.push_str("data: [DONE]\n\n");
    out
}

async fn collect_events(
    mut rx: futures::channel::mpsc::UnboundedReceiver<AgentEvent>,
    timeout: Duration,
) -> Vec<AgentEvent> {
    let mut events = Vec::new();
    let _ = tokio::time::timeout(timeout, async {
        while let Some(ev) = rx.next().await {
            let done = matches!(ev, AgentEvent::Done);
            events.push(ev);
            if done {
                break;
            }
        }
    })
    .await;
    events
}

fn test_runtime(base_url: &str, cfg: AgentConfig) -> AgentRuntime {
    let client = LlmClient::new(format!("{base_url}/v1"), "test-model").unwrap();
    AgentRuntime::new(client, Arc::new(Mutex::new(cfg)))
}

#[tokio::test]
async fn http_error_is_reported_not_swallowed() {
    let (url, _seen) = mock_server(Arc::new(|_, _, _| {
        (
            400,
            "application/json".into(),
            serde_json::json!({"error":{"message":"bad request: tool schema mismatch"}})
                .to_string(),
        )
    }))
    .await;

    let rt = test_runtime(&url, AgentConfig::default());
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![
                llama_agent_core::llm::types::ChatMessage::user("previous question".to_string()),
                llama_agent_core::llm::types::ChatMessage::assistant("previous answer".to_string()),
            ],
            user_text: "hello".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let events = collect_events(rx, Duration::from_secs(5)).await;
    let errors: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Error(s) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert!(
        errors.iter().any(|e| e.contains("HTTP 400")),
        "errors={errors:?}"
    );
    assert!(
        errors.iter().any(|e| e.contains("tool schema mismatch")),
        "errors={errors:?}"
    );
    assert!(
        !errors.iter().any(|e| e == "model returned no output"),
        "errors={errors:?}"
    );
    let history = events
        .iter()
        .rev()
        .find_map(|e| match e {
            AgentEvent::History(h) => Some(h.clone()),
            _ => None,
        })
        .expect("history event");
    assert_eq!(
        history.len(),
        3,
        "pre-turn history + current user message should be preserved on pre-tool-exchange error"
    );
    assert_eq!(history[2].role, "user");
    assert_eq!(history[2].content.as_deref(), Some("hello"));
    assert!(matches!(events.last(), Some(AgentEvent::Done)));
}

#[tokio::test]
async fn tool_call_ids_are_stable_across_assistant_and_tool_messages() {
    let (url, seen) = mock_server(Arc::new(|idx, _, _| {
        if idx == 0 {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"shell","arguments":"{\"command\":\"echo hi\"}"}},{"index":1,"function":{"name":"shell","arguments":"{\"command\":\"echo bye\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
            )
        } else {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}"#]),
            )
        }
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Auto,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "run two".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let _events = collect_events(rx, Duration::from_secs(5)).await;

    let seen = seen.lock().unwrap();
    assert!(
        seen.len() >= 2,
        "expected at least 2 requests, got {}",
        seen.len()
    );
    let req2: serde_json::Value = serde_json::from_str(&seen[1].1).unwrap();
    let messages = req2["messages"].as_array().unwrap();

    let assistant = messages
        .iter()
        .find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .expect("assistant tool_call message missing");
    let tool_calls = assistant["tool_calls"].as_array().unwrap();
    assert_eq!(tool_calls.len(), 2);
    let id0 = tool_calls[0]["id"].as_str().unwrap().to_string();
    let id1 = tool_calls[1]["id"].as_str().unwrap().to_string();
    assert_ne!(id0, id1, "tool call IDs must be unique");
    assert!(!id0.is_empty());
    assert!(!id1.is_empty());

    let tool_ids: Vec<String> = messages
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["tool_call_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        tool_ids,
        vec![id0, id1],
        "tool results must reference assistant tool_call IDs"
    );
}

#[tokio::test]
async fn prompted_tool_fallback_uses_valid_tool_message_sequence() {
    let (url, seen) = mock_server(Arc::new(|idx, _, _| {
        if idx == 0 {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"{\"tool_call\":{\"name\":\"shell\",\"arguments\":{\"command\":\"echo hi\"}}}"},"finish_reason":"stop"}]}"#]),
            )
        } else {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"final answer"},"finish_reason":"stop"}]}"#]),
            )
        }
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Auto,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "use shell".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let _events = collect_events(rx, Duration::from_secs(5)).await;

    let seen = seen.lock().unwrap();
    assert!(seen.len() >= 2);
    let req2: serde_json::Value = serde_json::from_str(&seen[1].1).unwrap();
    let messages = req2["messages"].as_array().unwrap();

    let assistant_idx = messages
        .iter()
        .position(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .expect("missing assistant tool_calls message");
    let tool_idx = messages
        .iter()
        .position(|m| m["role"] == "tool")
        .expect("missing tool result message");
    assert!(
        assistant_idx < tool_idx,
        "tool result must follow assistant tool_calls"
    );
    let tool_call_id = messages[assistant_idx]["tool_calls"][0]["id"]
        .as_str()
        .unwrap();
    assert_eq!(
        messages[tool_idx]["tool_call_id"].as_str().unwrap(),
        tool_call_id
    );
}

#[tokio::test]
async fn cancelled_approval_does_not_spin_tool_loop() {
    let (url, seen) = mock_server(Arc::new(|idx, _, _| {
        if idx == 0 {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"shell","arguments":"{\"command\":\"echo hi\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
            )
        } else {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"should not happen"},"finish_reason":"stop"}]}"#]),
            )
        }
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Ask,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (approval_tx, rx_approval) = futures::channel::mpsc::unbounded();
    drop(approval_tx); // UI disappears/cancels approval channel
    let cancel = Arc::new(AtomicBool::new(true));

    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "run".into(),
        },
        cancel,
        rx_approval,
    );
    let events = collect_events(rx, Duration::from_secs(3)).await;

    assert!(matches!(events.last(), Some(AgentEvent::Done)));
    let tool_started = events
        .iter()
        .any(|e| matches!(e, AgentEvent::ToolStarted { .. }));
    let tool_finished = events
        .iter()
        .any(|e| matches!(e, AgentEvent::ToolFinished { .. }));
    assert!(
        !tool_started,
        "cancelled approval must not start tool execution"
    );
    assert!(
        !tool_finished,
        "cancelled approval must not finish tool execution"
    );

    let seen = seen.lock().unwrap();
    assert!(
        seen.len() <= 1,
        "must not make follow-up model requests after cancelled approval (saw {})",
        seen.len()
    );
}

#[tokio::test]
async fn closed_approval_without_cancel_fails_turn_not_storm() {
    let (url, seen) = mock_server(Arc::new(|_, _, _| {
        (
            200,
            "text/event-stream".into(),
            sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"shell","arguments":"{\"command\":\"echo hi\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
        )
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Ask,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (approval_tx, rx_approval) = futures::channel::mpsc::unbounded();
    drop(approval_tx); // closed, but not cancelled

    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "run".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let events = collect_events(rx, Duration::from_secs(3)).await;

    let errors: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Error(s) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert!(
        errors.iter().any(|e| e.contains("approval channel closed")),
        "errors={errors:?}"
    );
    assert!(matches!(events.last(), Some(AgentEvent::Done)));

    let seen = seen.lock().unwrap();
    assert_eq!(
        seen.len(),
        1,
        "approval channel closure must not cause request storm"
    );
}

#[tokio::test]
async fn max_steps_is_bounded() {
    let (url, seen) = mock_server(Arc::new(|_idx, _, _| {
        (
            200,
            "text/event-stream".into(),
            sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_loop","function":{"name":"web_fetch","arguments":"{\"url\":\"https://example.com\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
        )
    }))
    .await;

    let cfg = AgentConfig {
        web_posture: WebPosture::Fetch,
        max_steps: 2,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "loop".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let events = collect_events(rx, Duration::from_secs(5)).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::Error(s) if s.contains("max steps")))
    );
    let seen = seen.lock().unwrap();
    assert!(
        seen.len() <= 3,
        "max_steps should cap model requests, saw {}",
        seen.len()
    );
}

#[tokio::test]
async fn web_search_joins_subpath_base_url() {
    let (url, seen) = mock_server(Arc::new(|_, path, _| {
        if path.starts_with("/searxng/search") && path.contains("q=hello") {
            (
                200,
                "application/json".into(),
                r#"{"results":[{"url":"https://example.com","title":"Example","content":"hi"}]}"#
                    .into(),
            )
        } else {
            (
                404,
                "application/json".into(),
                r#"{"error":"not found"}"#.into(),
            )
        }
    }))
    .await;

    let out = search::search(
        &serde_json::json!({"query":"hello"}).to_string(),
        Some(&format!("{url}/searxng")),
    )
    .await;
    assert!(out.ok, "{}", out.content);
    let seen = seen.lock().unwrap();
    let first = &seen[0].0;
    assert!(
        first.starts_with("GET /searxng/search?"),
        "unexpected request line: {first}"
    );
}

#[tokio::test]
async fn web_fetch_blocks_localhost() {
    let (url, _seen) = mock_server(Arc::new(|_, _, _| {
        (200, "text/plain".into(), "secret".into())
    }))
    .await;
    let out = web::fetch(&serde_json::json!({"url": format!("{url}/secret")}).to_string()).await;
    assert!(!out.ok, "localhost fetch should be blocked");
    assert!(out.content.contains("blocked"), "{}", out.content);
}

#[tokio::test]
async fn slot_cache_uses_correct_request_shape() {
    let (url, seen) = mock_server(Arc::new(|_, path, _| {
        if path.starts_with("/slots/0?action=save") || path.starts_with("/slots/0?action=restore") {
            (200, "application/json".into(), r#"{"ok":true}"#.into())
        } else {
            (
                404,
                "application/json".into(),
                r#"{"error":{"message":"not found"}}"#.into(),
            )
        }
    }))
    .await;

    let dir = std::env::temp_dir().join(format!("llama-studio-slot-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cache = SlotCache {
        save_dir: dir.clone(),
        session_id: "default".into(),
        slot_id: 0,
    };
    let slot_file = cache.slot_file("test-model");
    std::fs::write(&slot_file, b"dummy").unwrap();

    let restored = cache.restore(&format!("{url}/v1"), "test-model").await;
    let saved = cache.save(&format!("{url}/v1"), "test-model").await;
    assert!(restored);
    assert!(saved);

    let seen = seen.lock().unwrap();
    assert!(seen.len() >= 2);
    for (line, body) in seen.iter() {
        assert!(line.contains("/slots/0?action="), "line={line}");
        assert!(!line.contains("/slots/0/save"), "wrong path shape: {line}");
        let json: serde_json::Value = serde_json::from_str(body).unwrap();
        let filename = json["filename"].as_str().unwrap();
        assert!(!filename.contains('/'), "filename must be bare: {filename}");
        assert!(filename.ends_with(".bin"));
        assert_eq!(json["model"].as_str().unwrap(), "test-model");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn cancel_before_request_preserves_history_and_makes_no_request() {
    let (url, seen) = mock_server(Arc::new(|_, _, _| {
        (
            200,
            "text/event-stream".into(),
            sse_body(&[
                r#"{"choices":[{"delta":{"content":"should not run"},"finish_reason":"stop"}]}"#,
            ]),
        )
    }))
    .await;

    let rt = test_runtime(&url, AgentConfig::default());
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let original = vec![
        llama_agent_core::llm::types::ChatMessage::user("previous question".to_string()),
        llama_agent_core::llm::types::ChatMessage::assistant("previous answer".to_string()),
    ];
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: original.clone(),
            user_text: "hello".into(),
        },
        Arc::new(AtomicBool::new(true)),
        rx_approval,
    );
    let events = collect_events(rx, Duration::from_secs(2)).await;

    assert!(matches!(events.last(), Some(AgentEvent::Done)));
    let history = events
        .iter()
        .rev()
        .find_map(|e| match e {
            AgentEvent::History(h) => Some(h.clone()),
            _ => None,
        })
        .expect("history event");
    assert_eq!(history.len(), original.len());
    assert_eq!(history[0].role, original[0].role);
    assert_eq!(history[0].content, original[0].content);
    assert_eq!(history[1].role, original[1].role);
    assert_eq!(history[1].content, original[1].content);

    let seen = seen.lock().unwrap();
    assert_eq!(
        seen.len(),
        0,
        "cancelled turn should not hit the model, saw {} requests",
        seen.len()
    );
}

#[tokio::test]
async fn approval_denied_returns_tool_error_without_executing_command() {
    let marker = std::env::temp_dir().join(format!(
        "llama-studio-denied-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_file(&marker);
    let marker_str = marker.to_string_lossy().to_string();
    let cmd = format!("echo hacked > {}", marker_str.replace('"', "\\\""));

    let (url, seen) = mock_server(Arc::new(move |idx, _, _| {
        if idx == 0 {
            let body = serde_json::json!({
                "choices": [{
                    "delta": {"tool_calls":[{"index":0,"id":"call_1","function":{"name":"shell","arguments": serde_json::json!({"command": cmd}).to_string()}}]},
                    "finish_reason":"tool_calls"
                }]
            }).to_string();
            (200, "text/event-stream".into(), format!("data: {body}\n\ndata: [DONE]\n\n"))
        } else {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"denied handled"},"finish_reason":"stop"}]}"#]),
            )
        }
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Ask,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (approval_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let cancel = Arc::new(AtomicBool::new(false));
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "run".into(),
        },
        cancel,
        rx_approval,
    );

    let mut events = Vec::new();
    let mut saw_approval = false;
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        let mut rx = rx;
        while let Some(ev) = rx.next().await {
            if matches!(ev, AgentEvent::ApprovalRequested { .. }) && !saw_approval {
                saw_approval = true;
                approval_tx
                    .unbounded_send(("call_1".to_string(), false))
                    .unwrap();
            }
            let done = matches!(ev, AgentEvent::Done);
            events.push(ev);
            if done {
                break;
            }
        }
    })
    .await;

    assert!(saw_approval, "expected approval request");
    let tool_finished = events
        .iter()
        .find_map(|e| match e {
            AgentEvent::ToolFinished { ok, output, .. } => Some((*ok, output.clone())),
            _ => None,
        })
        .expect("tool finished event");
    assert!(!tool_finished.0, "denied tool should be reported as not ok");
    assert!(
        tool_finished.1.contains("rejected") || tool_finished.1.contains("denied"),
        "output={}",
        tool_finished.1
    );
    assert!(!marker.exists(), "denied shell command must not execute");

    let seen = seen.lock().unwrap();
    assert!(
        seen.len() >= 2,
        "model should get tool result and continue, saw {}",
        seen.len()
    );
    let req2: serde_json::Value = serde_json::from_str(&seen[1].1).unwrap();
    let tool_msg = req2["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("tool result message");
    let content = tool_msg["content"].as_str().unwrap();
    assert!(
        content.contains("rejected") || content.contains("denied"),
        "tool message should carry denial: {content}"
    );

    let _ = std::fs::remove_file(&marker);
}

#[tokio::test]
async fn duplicate_tool_call_ids_are_made_unique() {
    let (url, seen) = mock_server(Arc::new(|idx, _, _| {
        if idx == 0 {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"dup","function":{"name":"shell","arguments":"{\"command\":\"echo one\"}"}},{"index":1,"id":"dup","function":{"name":"shell","arguments":"{\"command\":\"echo two\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
            )
        } else {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}"#]),
            )
        }
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Auto,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "run".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let _events = collect_events(rx, Duration::from_secs(5)).await;

    let seen = seen.lock().unwrap();
    assert!(seen.len() >= 2);
    let req2: serde_json::Value = serde_json::from_str(&seen[1].1).unwrap();
    let messages = req2["messages"].as_array().unwrap();
    let assistant = messages
        .iter()
        .find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .unwrap();
    let ids: Vec<String> = assistant["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1], "duplicate IDs must be uniquified: {ids:?}");
    let tool_ids: Vec<String> = messages
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["tool_call_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(tool_ids, ids, "tool results must reference uniquified IDs");
}

#[tokio::test]
async fn error_after_tool_exchange_preserves_history() {
    let (url, _seen) = mock_server(Arc::new(|idx, _, _| {
        if idx == 0 {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"shell","arguments":"{\"command\":\"echo hi\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
            )
        } else {
            (500, "application/json".into(), r#"{"error":{"message":"boom after tool"}}"#.into())
        }
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Auto,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "run".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let events = collect_events(rx, Duration::from_secs(5)).await;

    let errors: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::Error(s) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert!(
        errors
            .iter()
            .any(|e| e.contains("500") || e.contains("boom after tool")),
        "errors={errors:?}"
    );

    let history = events
        .iter()
        .rev()
        .find_map(|e| match e {
            AgentEvent::History(h) => Some(h.clone()),
            _ => None,
        })
        .expect("history");
    // Should preserve the tool exchange: user + assistant(tool_calls) + tool result.
    assert!(
        history
            .iter()
            .any(|m| m.role == "user" && m.content.as_deref() == Some("run"))
    );
    assert!(
        history
            .iter()
            .any(|m| m.role == "assistant" && m.tool_calls.as_ref().is_some_and(|c| !c.is_empty()))
    );
    assert!(
        history
            .iter()
            .any(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("call_1"))
    );
    assert!(
        !history.iter().any(|m| m.role == "system"),
        "committed history should not include system prompt"
    );
}

#[tokio::test]
async fn missing_tool_call_id_is_synthesized() {
    let (url, seen) = mock_server(Arc::new(|idx, _, _| {
        if idx == 0 {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"shell","arguments":"{\"command\":\"echo hi\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
            )
        } else {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}"#]),
            )
        }
    }))
    .await;

    let cfg = AgentConfig {
        shell_posture: ShellPosture::Auto,
        ..Default::default()
    };
    let rt = test_runtime(&url, cfg);
    let (_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "run".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );
    let _events = collect_events(rx, Duration::from_secs(5)).await;

    let seen = seen.lock().unwrap();
    assert!(seen.len() >= 2);
    let req2: serde_json::Value = serde_json::from_str(&seen[1].1).unwrap();
    let messages = req2["messages"].as_array().unwrap();
    let assistant = messages
        .iter()
        .find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .unwrap();
    let id = assistant["tool_calls"][0]["id"].as_str().unwrap();
    assert!(!id.is_empty(), "missing tool_call id should be synthesized");
    let tool = messages.iter().find(|m| m["role"] == "tool").unwrap();
    assert_eq!(tool["tool_call_id"].as_str().unwrap(), id);
}

#[tokio::test]
async fn restart_server_tool_is_gated_and_does_not_execute_without_approval() {
    let (url, seen) = mock_server(Arc::new(|idx, _, _| {
        if idx == 0 {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"restart_server","arguments":"{\"reason\":\"model stuck\"}"}}]},"finish_reason":"tool_calls"}]}"#]),
            )
        } else {
            (
                200,
                "text/event-stream".into(),
                sse_body(&[r#"{"choices":[{"delta":{"content":"restart denied"},"finish_reason":"stop"}]}"#]),
            )
        }
    }))
    .await;

    let rt = test_runtime(&url, AgentConfig::default());
    let (approval_tx, rx_approval) = futures::channel::mpsc::unbounded();
    let rx = rt.spawn_turn(
        TurnInput {
            workspace_root: std::env::temp_dir(),
            history: vec![],
            user_text: "restart server".into(),
        },
        Arc::new(AtomicBool::new(false)),
        rx_approval,
    );

    let mut events = Vec::new();
    let mut saw_approval = false;
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        let mut rx = rx;
        while let Some(ev) = rx.next().await {
            if let AgentEvent::ApprovalRequested { id, command, cwd } = &ev
                && !saw_approval
            {
                saw_approval = true;
                assert!(id.starts_with("restart_server:"), "id={id}");
                assert!(command.contains("Restart managed llama-server"));
                assert!(command.contains("model stuck"));
                assert!(cwd.is_none());
                approval_tx.unbounded_send((id.clone(), false)).unwrap();
            }
            let done = matches!(ev, AgentEvent::Done);
            events.push(ev);
            if done {
                break;
            }
        }
    })
    .await;

    assert!(saw_approval, "expected restart approval request");
    let tool_finished = events
        .iter()
        .find_map(|e| match e {
            AgentEvent::ToolFinished {
                name, ok, output, ..
            } => Some((name.clone(), *ok, output.clone())),
            _ => None,
        })
        .expect("tool finished");
    assert_eq!(tool_finished.0, "restart_server");
    assert!(!tool_finished.1);
    assert!(tool_finished.2.contains("rejected"));

    let seen = seen.lock().unwrap();
    assert!(seen.len() >= 2, "model should continue after denial");
}
