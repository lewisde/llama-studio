use std::path::{Path, PathBuf};

use llama_agent_core::models::ModelEntry;

pub fn default_hf_cache_dir() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("HF_HOME") {
        return Some(PathBuf::from(home).join("hub"));
    }
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".cache/huggingface/hub"))
}

/// Scan the Hugging Face hub cache for GGUF models. Best-effort; returns what it can parse.
pub fn scan_hf_cache(cache_dir: &Path) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let Ok(models) = std::fs::read_dir(cache_dir) else {
        return out;
    };
    for model_dir in models.flatten() {
        let name = model_dir.file_name().to_string_lossy().to_string();
        let Some(rest) = name.strip_prefix("models--") else {
            continue;
        };
        let repo = rest.replace("--", "/");
        let snapshots = model_dir.path().join("snapshots");
        let Ok(revs) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        // Prefer refs/main if present.
        let preferred_rev = std::fs::read_to_string(model_dir.path().join("refs/main"))
            .ok()
            .map(|s| s.trim().to_string());
        let mut rev_dirs: Vec<PathBuf> = revs.flatten().map(|e| e.path()).collect();
        rev_dirs.sort();
        if let Some(pref) = preferred_rev {
            let pref_path = snapshots.join(&pref);
            if pref_path.is_dir() {
                rev_dirs.retain(|p| p != &pref_path);
                rev_dirs.insert(0, pref_path);
            }
        }
        for rev_path in rev_dirs {
            let revision = rev_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let Ok(files) = std::fs::read_dir(&rev_path) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                let Some(filename) = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_string())
                else {
                    continue;
                };
                if !filename.ends_with(".gguf") {
                    continue;
                }
                // Skip projector/mmproj files: they are not standalone chat models.
                let lower = filename.to_ascii_lowercase();
                if lower.contains("mmproj") {
                    continue;
                }
                // For sharded models, keep only the first shard to avoid duplicate entries.
                if is_non_first_shard(&lower) {
                    continue;
                }

                let symlink_meta = std::fs::symlink_metadata(&path).ok();
                let is_symlink = symlink_meta
                    .as_ref()
                    .is_some_and(|m| m.file_type().is_symlink());
                let target_meta = std::fs::metadata(&path).ok();
                let broken_symlink = is_symlink && target_meta.is_none();
                let size_bytes = target_meta.as_ref().map(|m| m.len()).unwrap_or(0);
                let incomplete_marker = path.with_extension("gguf.incomplete").exists();
                // Also catch HF blob-download style ".incomplete" siblings when the
                // snapshot entry itself is a broken symlink to a missing blob.
                let complete = !broken_symlink && !incomplete_marker && size_bytes > 0;

                out.push(ModelEntry {
                    repo: repo.clone(),
                    revision: revision.clone(),
                    path,
                    filename: filename.clone(),
                    size_bytes,
                    quant: parse_quant(&filename),
                    complete,
                });
            }
        }
    }
    out.sort_by(|a, b| a.repo.cmp(&b.repo).then(a.filename.cmp(&b.filename)));
    out
}

fn is_non_first_shard(lower_filename: &str) -> bool {
    // Matches ...-00002-of-00005.gguf (or similar). Keep 00001-of-*.
    let Some(of_pos) = lower_filename.find("-of-") else {
        return false;
    };
    let before = &lower_filename[..of_pos];
    let Some(dash) = before.rfind('-') else {
        return false;
    };
    let shard = &before[dash + 1..];
    if shard.len() < 5 || !shard.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    shard != "00001"
}

fn parse_quant(filename: &str) -> Option<String> {
    // Common patterns like Q4_K_M, Q8_0, IQ4_XS, BF16, F16.
    let upper = filename.to_ascii_uppercase();
    for raw in upper.replace(['.', '-'], " ").split_whitespace() {
        if is_quant_token(raw) {
            // Preserve common canonical forms where possible.
            return Some(raw.to_string());
        }
    }
    None
}

fn is_quant_token(token: &str) -> bool {
    if matches!(token, "BF16" | "F16" | "F32" | "FP16" | "FP32") {
        return true;
    }
    // IQ2_XXS / IQ4_NL / IQ4_XS ...
    if let Some(rest) = token.strip_prefix("IQ") {
        let mut chars = rest.chars();
        return matches!(chars.next(), Some(c) if c.is_ascii_digit());
    }
    // Q4_K_M / Q8_0 / Q6_K ...
    if let Some(rest) = token.strip_prefix('Q') {
        let mut chars = rest.chars();
        return matches!(chars.next(), Some(c) if c.is_ascii_digit());
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_quant_ignores_model_family_names() {
        assert_eq!(
            parse_quant("Qwen3-8B-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(parse_quant("Qwen2.5-7B-Q8_0.gguf").as_deref(), Some("Q8_0"));
        assert_eq!(
            parse_quant("Meta-Llama-3.1-8B-IQ4_XS.gguf").as_deref(),
            Some("IQ4_XS")
        );
        assert_eq!(parse_quant("model-F16.gguf").as_deref(), Some("F16"));
        assert_eq!(parse_quant("no-quant.gguf"), None);
    }

    #[test]
    fn scan_skips_mmproj_and_marks_broken_symlink_incomplete() {
        let base = std::env::temp_dir().join(format!("llama-models-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("models--org--Qwen3-8B/snapshots/abc123");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Qwen3-8B-Q4_K_M.gguf"), b"fake").unwrap();
        std::fs::write(dir.join("mmproj-F16.gguf"), b"fake").unwrap();
        std::fs::write(dir.join("model-00001-of-00002.gguf"), b"fake").unwrap();
        std::fs::write(dir.join("model-00002-of-00002.gguf"), b"fake").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/nonexistent/blob", dir.join("broken-Q4_0.gguf")).unwrap();

        let models = scan_hf_cache(&base);
        let names: Vec<String> = models.iter().map(|m| m.filename.clone()).collect();
        assert!(names.contains(&"Qwen3-8B-Q4_K_M.gguf".to_string()));
        assert!(names.contains(&"model-00001-of-00002.gguf".to_string()));
        assert!(!names.iter().any(|n| n.contains("mmproj")));
        assert!(!names.iter().any(|n| n.contains("00002-of-00002")));

        let broken = models
            .iter()
            .find(|m| m.filename.starts_with("broken-"))
            .unwrap();
        assert!(!broken.complete);
        assert_eq!(broken.size_bytes, 0);
        assert_eq!(broken.quant.as_deref(), Some("Q4_0"));

        let qwen = models
            .iter()
            .find(|m| m.filename.starts_with("Qwen3"))
            .unwrap();
        assert_eq!(qwen.quant.as_deref(), Some("Q4_K_M"));

        let _ = std::fs::remove_dir_all(&base);
    }
}
