// Server types shared by UI. Process management lives in the `llama-server` crate.
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub llama_server_bin: PathBuf,
    pub model_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub gpu_layers: u32,
    pub threads: u16,
    pub extra_args: Vec<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            llama_server_bin: PathBuf::from("llama-server"),
            model_path: PathBuf::new(),
            host: "127.0.0.1".into(),
            port: 9931,
            ctx_size: 8192,
            gpu_layers: 0,
            threads: 0,
            extra_args: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ServerState {
    Stopped,
    Starting,
    Ready { base_url: String },
    Failed { message: String },
}
