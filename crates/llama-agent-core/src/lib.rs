pub mod agent;
pub mod llm;
pub mod models;
pub mod server;
pub mod state;

pub use agent::posture::{ShellPosture, WebPosture};
pub use agent::runtime::{AgentConfig, AgentEvent, AgentRuntime, TurnInput};

/// Process-wide shared Tokio runtime for agent turns and background tasks.
///
/// Both the agent loop and UI-spawned background HTTP work can share this
/// runtime instead of spinning up separate single-purpose runtimes.
pub fn shared_tokio_runtime() -> &'static tokio::runtime::Runtime {
    static RT: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .expect("llama-studio shared tokio runtime")
    })
}
