use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ShellPosture {
    /// Expose the shell tool but require explicit approval per command.
    #[default]
    Ask,
    /// Expose the shell tool and run commands automatically (still capped/sandboxed).
    Auto,
}

impl ShellPosture {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ask => "Ask",
            Self::Auto => "Auto",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Ask => "Shell commands require approval before running.",
            Self::Auto => "Shell commands run automatically (with limits).",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WebPosture {
    /// Do not expose web tools.
    Off,
    /// Allow URL fetch only (no search).
    #[default]
    Fetch,
    /// Allow URL fetch plus web search via a SearXNG instance.
    Search,
}

impl WebPosture {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Fetch => "Fetch",
            Self::Search => "Search",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Off => "Web tool is disabled.",
            Self::Fetch => "Can fetch a specific URL (no web search).",
            Self::Search => "Can fetch URLs and search the web via SearXNG.",
        }
    }
}
