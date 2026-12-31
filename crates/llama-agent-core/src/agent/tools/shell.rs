use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Deserialize;
use tokio::io::{AsyncRead, AsyncReadExt};

use super::{ToolResult, wait_cancel};

pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;
pub const MAX_TIMEOUT_MS: u64 = 120_000;
pub const MIN_TIMEOUT_MS: u64 = 1_000;
pub const MAX_OUTPUT_CHARS: usize = 12_000;
/// How long to wait for pipe EOF after the shell exits / is killed. Background
/// grandchildren (`sleep 100 &`) can hold stdout open forever; never hang on them.
const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(300);
/// Raw bytes captured per stream before final character truncation.
const CAPTURE_MAX_BYTES: usize = MAX_OUTPUT_CHARS * 4;

#[derive(Debug, Deserialize)]
struct ShellArgs {
    command: String,
    cwd: Option<String>,
    timeout_ms: Option<u64>,
}

pub async fn run(arguments: &str, workspace_root: &Path, sandbox: bool) -> ToolResult {
    run_with_cancel(arguments, workspace_root, sandbox, None).await
}

pub async fn run_with_cancel(
    arguments: &str,
    workspace_root: &Path,
    sandbox: bool,
    cancel: Option<&AtomicBool>,
) -> ToolResult {
    let args: ShellArgs = match serde_json::from_str(arguments) {
        Ok(a) => a,
        Err(err) => {
            return fail(
                "shell: invalid arguments",
                format!("error: invalid arguments: {err}"),
            );
        }
    };

    let command = args.command.trim().to_string();
    if command.is_empty() {
        return fail("shell: empty command", "error: command is empty".into());
    }

    let cwd = match resolve_cwd(workspace_root, args.cwd.as_deref(), sandbox) {
        Ok(p) => p,
        Err(msg) => return fail("shell: invalid cwd", msg),
    };

    let timeout_ms = args
        .timeout_ms
        .unwrap_or(DEFAULT_TIMEOUT_MS)
        .clamp(MIN_TIMEOUT_MS, MAX_TIMEOUT_MS);
    let timeout = Duration::from_millis(timeout_ms);
    let mut cmd = tokio::process::Command::new("sh");
    cmd.arg("-c")
        .arg(&command)
        .current_dir(&cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    // Put the shell in its own process group so timeout/cancel can kill its
    // children too, not just `sh`.
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return fail(
                "shell: failed to start",
                format!("error: failed to start command: {err}"),
            );
        }
    };

    #[cfg(unix)]
    let pgid = child.id().map(|id| id as i32);
    #[cfg(not(unix))]
    let pgid: Option<i32> = None;

    let stdout_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let stderr_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let mut out_task = tokio::spawn(read_drain_capped(child.stdout.take(), stdout_buf.clone()));
    let mut err_task = tokio::spawn(read_drain_capped(child.stderr.take(), stderr_buf.clone()));

    enum Exit {
        Status(std::process::ExitStatus),
        WaitError(String),
        TimedOut,
        Cancelled,
    }

    let exit = tokio::select! {
        res = child.wait() => match res {
            Ok(s) => Exit::Status(s),
            Err(e) => Exit::WaitError(e.to_string()),
        },
        _ = tokio::time::sleep(timeout) => Exit::TimedOut,
        _ = wait_cancel(cancel) => Exit::Cancelled,
    };

    let exit = match exit {
        Exit::TimedOut => {
            terminate(&mut child, pgid).await;
            Exit::TimedOut
        }
        Exit::Cancelled => {
            terminate(&mut child, pgid).await;
            Exit::Cancelled
        }
        other => other,
    };

    // Wait briefly for EOF on pipes. If background grandchildren still hold the
    // write ends open, abort the reader tasks and return what we captured so far.
    let readers = tokio::time::timeout(PIPE_DRAIN_GRACE, async {
        let _ = tokio::join!(&mut out_task, &mut err_task);
    })
    .await;
    if readers.is_err() {
        out_task.abort();
        err_task.abort();
    }

    let stdout =
        String::from_utf8_lossy(&stdout_buf.lock().unwrap_or_else(|e| e.into_inner())).to_string();
    let stderr =
        String::from_utf8_lossy(&stderr_buf.lock().unwrap_or_else(|e| e.into_inner())).to_string();

    let mut combined = String::new();
    if !stdout.is_empty() {
        combined.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr);
    }
    // Truncate on character boundaries, never byte boundaries.
    if combined.chars().count() > MAX_OUTPUT_CHARS {
        combined = combined.chars().take(MAX_OUTPUT_CHARS).collect();
        combined.push_str("\n[truncated]");
    }

    match exit {
        Exit::Status(status) => {
            let code = status.code().unwrap_or(-1);
            let ok = status.success();
            ToolResult {
                ok,
                name: "shell".into(),
                summary: format!("shell: exit {code}"),
                content: if combined.is_empty() {
                    format!("exit_code: {code}")
                } else {
                    format!("exit_code: {code}\n{combined}")
                },
            }
        }
        Exit::TimedOut => {
            let prefix = format!("error: command timed out after {timeout_ms}ms");
            ToolResult {
                ok: false,
                name: "shell".into(),
                summary: format!("shell: timed out after {timeout_ms}ms"),
                content: if combined.is_empty() {
                    prefix
                } else {
                    format!("{prefix}\n{combined}")
                },
            }
        }
        Exit::Cancelled => ToolResult {
            ok: false,
            name: "shell".into(),
            summary: "shell: cancelled".into(),
            content: if combined.is_empty() {
                "error: command cancelled by user".into()
            } else {
                format!("error: command cancelled by user\n{combined}")
            },
        },
        Exit::WaitError(err) => fail(
            "shell: wait failed",
            format!("error: failed waiting for command: {err}"),
        ),
    }
}

fn fail(summary: &str, content: String) -> ToolResult {
    ToolResult {
        ok: false,
        name: "shell".into(),
        summary: summary.into(),
        content,
    }
}

/// Kill the shell's process group (so grandchildren die too) and reap `sh`.
async fn terminate(child: &mut tokio::process::Child, pgid: Option<i32>) {
    #[cfg(unix)]
    if let Some(pg) = pgid {
        // SAFETY: negative pid targets the process group id; no pointer/memory use.
        unsafe {
            libc::kill(-pg, libc::SIGKILL);
        }
    }
    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
}

/// Continuously drain the pipe to EOF so writers never block or SIGPIPE, keeping
/// only the first `CAPTURE_MAX_BYTES` in `buf`.
async fn read_drain_capped<R: AsyncRead + Unpin>(reader: Option<R>, buf: Arc<Mutex<Vec<u8>>>) {
    let Some(mut reader) = reader else { return };
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) => break,
            Ok(n) => {
                let mut guard = buf.lock().unwrap_or_else(|e| e.into_inner());
                let remaining = CAPTURE_MAX_BYTES.saturating_sub(guard.len());
                if remaining > 0 {
                    let take = n.min(remaining);
                    guard.extend_from_slice(&chunk[..take]);
                }
            }
            Err(_) => break,
        }
    }
}

fn resolve_cwd(root: &Path, cwd: Option<&str>, sandbox: bool) -> Result<PathBuf, String> {
    let Some(cwd) = cwd.filter(|s| !s.trim().is_empty()) else {
        // Default to the workspace root; tolerate a missing root when the sandbox is off.
        return Ok(root.canonicalize().unwrap_or_else(|_| root.to_path_buf()));
    };
    let requested = PathBuf::from(cwd);
    let joined = if requested.is_absolute() {
        requested
    } else {
        root.join(requested)
    };
    let resolved = match joined.canonicalize() {
        Ok(p) => p,
        // With the sandbox off, a path need not exist or canonicalize.
        Err(e) if sandbox => return Err(format!("error: invalid cwd: {e}")),
        Err(_) => joined,
    };
    if sandbox {
        let root = root
            .canonicalize()
            .map_err(|e| format!("error: invalid workspace root: {e}"))?;
        if !resolved.starts_with(&root) {
            return Err("error: cwd must be inside the workspace root".into());
        }
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    fn unique_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "llama-studio-shell-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn truncates_multibyte_utf8_without_panicking() {
        let dir = unique_dir("utf8");
        let mut payload = "a".repeat(11_999);
        payload.push('€'); // straddles byte 12_000
        payload.push_str(&"b".repeat(500));
        std::fs::write(dir.join("payload.txt"), payload.as_bytes()).unwrap();

        let args = serde_json::json!({"command": "cat payload.txt"}).to_string();
        let res = run(&args, &dir, true).await;
        assert!(res.ok);
        assert!(res.content.contains("[truncated]"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn background_child_does_not_block_past_timeout() {
        let dir = unique_dir("bg");
        let args =
            serde_json::json!({"command": "sleep 5 & echo started", "timeout_ms": 500}).to_string();
        let t0 = std::time::Instant::now();
        // Note timeout_ms=500 is clamped to MIN_TIMEOUT_MS (1s), and `sh` exits
        // immediately; the pipe grace period keeps total time well under sleep 5.
        let res = run(&args, &dir, true).await;
        let elapsed = t0.elapsed();
        assert!(res.ok, "expected ok, got {res:?}");
        assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn timeout_kills_process_group_with_children() {
        let dir = unique_dir("pgkill");
        let marker = dir.join("should-not-exist");
        let args = serde_json::json!({
            "command": format!("(sleep 2 && touch {}) & sleep 30", marker.display()),
            "timeout_ms": 1200
        })
        .to_string();
        let t0 = std::time::Instant::now();
        let res = run(&args, &dir, true).await;
        let elapsed = t0.elapsed();
        assert!(!res.ok);
        assert!(res.summary.contains("timed out"), "{}", res.summary);
        assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
        // If the subshell/background child survived, it would touch the marker at t+2s.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(
            !marker.exists(),
            "background child survived process-group kill"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cancel_flag_stops_running_command_promptly() {
        let dir = unique_dir("cancel");
        let cancel = AtomicBool::new(true);
        let args = serde_json::json!({"command": "sleep 30", "timeout_ms": 60_000}).to_string();
        let t0 = std::time::Instant::now();
        let res = run_with_cancel(&args, &dir, true, Some(&cancel)).await;
        assert!(!res.ok);
        assert!(res.summary.contains("cancelled"), "{}", res.summary);
        assert!(t0.elapsed() < Duration::from_secs(3));
        cancel.store(false, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn clamps_zero_timeout_instead_of_instant_failure() {
        let dir = unique_dir("zero-timeout");
        let args = serde_json::json!({"command": "echo hi", "timeout_ms": 0}).to_string();
        let res = run(&args, &dir, true).await;
        assert!(res.ok, "expected ok with clamped timeout, got {res:?}");
        assert!(res.content.contains("hi"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn keeps_draining_past_capture_cap_without_sigpipe() {
        let dir = unique_dir("big-out");
        // 512 KB of output via yes/head (or dd from /dev/zero piped to tr).
        let args = serde_json::json!({"command": "head -c 512000 /dev/zero | tr '\\0' 'x'; echo END_MARK"}).to_string();
        let res = run(&args, &dir, true).await;
        assert!(res.ok, "writer should not be killed by SIGPIPE: {res:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_cwd_enforces_sandbox() {
        let root = unique_dir("cwd");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        assert!(resolve_cwd(&root, Some("sub"), true).is_ok());
        assert!(resolve_cwd(&root, Some("../.."), true).is_err());
        assert!(resolve_cwd(&root, Some("/"), true).is_err());
        assert!(resolve_cwd(&root, Some("missing-sub"), true).is_err());
        assert!(resolve_cwd(&root, Some("../.."), false).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }
}
