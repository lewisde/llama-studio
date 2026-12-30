use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelEntry {
    pub repo: String,
    pub revision: String,
    pub path: PathBuf,
    pub filename: String,
    pub size_bytes: u64,
    pub quant: Option<String>,
    pub complete: bool,
}
