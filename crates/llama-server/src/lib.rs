use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::{Child, Command};

pub use llama_agent_core::server::{ServerConfig, ServerState};

// MARK: Router mode

/// Configuration for launching `llama-server` in router mode
/// (model presets loaded on demand via `--models-preset` / `--models-dir`).
#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub bin: PathBuf,
    pub host: String,
    pub port: u16,
    /// INI file with model presets (required for router mode unless models_dir is used).
    pub preset: Option<PathBuf>,
    /// Maximum models loaded simultaneously (router default is 4).
    pub models_max: Option<u32>,
    /// Directory for KV slot snapshots (`--slot-save-path`); enables /slots save/restore.
    pub slot_save_path: Option<PathBuf>,
    /// Physical batch size (`-b`); None omits the flag.
    pub batch_size: Option<u32>,
    /// Micro-batch size for prompt processing (`-ub`); None omits the flag.
    pub ubatch_size: Option<u32>,
    /// Extra raw args appended last (params tuning comes later).
    pub extra_args: Vec<String>,
    /// Whether to launch llama-server with `--metrics` so `/metrics` exposes
    /// draft-acceptance counters (speculative decoding telemetry).
    pub metrics: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            bin: PathBuf::from("llama-server"),
            host: "127.0.0.1".to_string(),
            port: 9931,
            preset: default_preset_path(),
            models_max: Some(1),
            slot_save_path: Some(default_slot_dir()),
            batch_size: Some(2048),
            ubatch_size: Some(512),
            extra_args: Vec::new(),
            metrics: true,
        }
    }
}

/// Default KV slot snapshot directory (`~/.cache/llama-studio/slots`).
pub fn default_slot_dir() -> PathBuf {
    llama_agent_core::llm::slots::default_save_dir()
}

/// Default router preset location (`~/.config/llama.cpp/models.ini`).
pub fn default_preset_path() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(|home| Path::new(&home).join(".config/llama.cpp/models.ini"))
        .filter(|p| p.exists())
}

/// A running router-mode `llama-server`. Killing the child on drop guarantees
/// the server shuts down when the owning app exits (including view/entity drop
/// on window close), without needing an async runtime.
pub struct RouterServer {
    child: std::process::Child,
    host: String,
    port: u16,
}

impl RouterServer {
    pub fn spawn(cfg: &RouterConfig) -> std::io::Result<Self> {
        let mut cmd = std::process::Command::new(&cfg.bin);
        cmd.arg("--host")
            .arg(&cfg.host)
            .arg("--port")
            .arg(cfg.port.to_string());
        if let Some(preset) = &cfg.preset {
            cmd.arg("--models-preset").arg(preset);
        }
        if let Some(max) = cfg.models_max {
            cmd.arg("--models-max").arg(max.to_string());
        }
        if let Some(dir) = &cfg.slot_save_path {
            let _ = std::fs::create_dir_all(dir);
            cmd.arg("--slot-save-path").arg(dir);
        }
        if let Some(b) = cfg.batch_size {
            cmd.arg("--batch-size").arg(b.to_string());
        }
        if let Some(ub) = cfg.ubatch_size {
            cmd.arg("--ubatch-size").arg(ub.to_string());
        }
        if cfg.metrics {
            cmd.arg("--metrics");
        }
        for arg in &cfg.extra_args {
            cmd.arg(arg);
        }
        // Router logs go to the app's terminal for now; piping would need a
        // reader or the pipe buffer fills and the server stalls.
        cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
        let child = cmd.spawn()?;
        Ok(Self {
            child,
            host: cfg.host.clone(),
            port: cfg.port,
        })
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}/v1", self.host, self.port)
    }

    /// Kill and respawn with the same config, blocking until the router answers
    /// `/health` (or the timeout elapses). Models reload lazily on next request.
    pub fn restart(&mut self, cfg: &RouterConfig) -> std::io::Result<()> {
        self.restart_with(cfg)
    }

    /// Kill and respawn, optionally with a changed config (e.g. new batch sizes
    /// after a preset/config edit). Blocks until healthy. KV slot snapshots on
    /// disk (if `slot_save_path` is set) let conversations resume afterwards.
    pub fn restart_with(&mut self, cfg: &RouterConfig) -> std::io::Result<()> {
        self.kill();
        *self = Self::spawn(cfg)?;
        wait_healthy_child(
            &mut self.child,
            &cfg.host,
            cfg.port,
            Duration::from_secs(120),
        )
    }

    /// Poll until `/health` returns 200 or timeout / process exit.
    pub fn wait_healthy(&mut self, timeout: Duration) -> std::io::Result<()> {
        let host = self.host.clone();
        let port = self.port;
        wait_healthy_child(&mut self.child, &host, port, timeout)
    }

    pub fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Poll `/health` until the router responds 200, or fail on timeout / early exit.
pub fn wait_healthy(host: &str, port: u16, timeout: Duration) -> std::io::Result<()> {
    let deadline = std::time::Instant::now() + timeout;
    while std::time::Instant::now() < deadline {
        if is_healthy_once(host, port) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::TimedOut,
        "router did not become healthy in time",
    ))
}

fn wait_healthy_child(
    child: &mut std::process::Child,
    host: &str,
    port: u16,
    timeout: Duration,
) -> std::io::Result<()> {
    let deadline = std::time::Instant::now() + timeout;
    while std::time::Instant::now() < deadline {
        if let Some(status) = child.try_wait()? {
            return Err(std::io::Error::other(format!(
                "llama-server exited before becoming healthy: {status}"
            )));
        }
        if is_healthy_once(host, port) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::TimedOut,
        "router did not become healthy in time",
    ))
}

fn is_healthy_once(host: &str, port: u16) -> bool {
    let addr = format!("{host}:{port}");
    let Ok(mut addrs) = addr.to_socket_addrs() else {
        return false;
    };
    let Some(addr) = addrs.next() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(800)));
    let req = format!("GET /health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    use std::io::{Read, Write};
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 128];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 200"),
        _ => false,
    }
}

impl Drop for RouterServer {
    fn drop(&mut self) {
        self.kill();
    }
}

/// True if something is already accepting TCP connections on host:port.
pub fn port_in_use(host: &str, port: u16) -> bool {
    let addr = format!("{host}:{port}");
    let Ok(mut addrs) = addr.to_socket_addrs() else {
        return false;
    };
    match addrs.next() {
        Some(addr) => TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok(),
        None => false,
    }
}

/// Best-effort probe: returns true when `/health` responds 200.
pub fn is_healthy(host: &str, port: u16) -> bool {
    is_healthy_once(host, port)
}

pub struct LlamaServerProcess {
    child: Child,
}

impl LlamaServerProcess {
    pub fn spawn(config: &ServerConfig) -> std::io::Result<Self> {
        let mut cmd = Command::new(&config.llama_server_bin);
        cmd.arg("-m")
            .arg(&config.model_path)
            .arg("--host")
            .arg(&config.host)
            .arg("--port")
            .arg(config.port.to_string())
            .arg("-c")
            .arg(config.ctx_size.to_string());
        if config.gpu_layers > 0 {
            cmd.arg("-ngl").arg(config.gpu_layers.to_string());
        }
        if config.threads > 0 {
            cmd.arg("-t").arg(config.threads.to_string());
        }
        for arg in &config.extra_args {
            cmd.arg(arg);
        }
        // Avoid deadlocking on a full pipe buffer: inherit stdio unless/until
        // we add explicit log draining.
        cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
        cmd.kill_on_drop(true);
        let child = cmd.spawn()?;
        Ok(Self { child })
    }

    pub fn child_mut(&mut self) -> &mut Child {
        &mut self.child
    }

    pub async fn stop(&mut self) -> std::io::Result<()> {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
        Ok(())
    }
}

impl Drop for LlamaServerProcess {
    fn drop(&mut self) {
        // Best-effort sync kill; kill_on_drop also applies when tokio runtime drops.
        let _ = self.child.start_kill();
    }
}

pub fn base_url(config: &ServerConfig) -> String {
    format!("http://{}:{}/v1", config.host, config.port)
}

pub fn default_model_path() -> PathBuf {
    PathBuf::new()
}
