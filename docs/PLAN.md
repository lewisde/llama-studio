# Llama Studio — Plan

## Goal
Build a local-first Rust desktop app (GPUI + gpui-kit 1.0.0) that manages a local `llama-server` (llama.cpp), lets the user select models from the local Hugging Face cache, and provides a full (v1) agent chat experience with chat as the central panel.

This is planned as a **hybrid**:
- a reusable, UI-agnostic agent/runtime core
- a new chat-central GPUI app (`llama-studio-gpui`)
- future integration into **AgentCode** (GPUI, same stack) as a central chat view, and optionally **Valinor** (Freya) by reusing the core backend

## Confirmed scope (v1)
- Local `llama-server` process management (start/stop/restart, logs, health/readiness).
- Model selection from Hugging Face cache (GGUF discovery).
- Chat-centered UI with streaming responses, bottom-anchored transcript updates.
- Agent stack with tool calling loop.
- Tools for v1: **shell** + **web** (fetch). No MCP initially.
- **Shell posture** and **Web posture** toggles in the UI, placed at the bottom of the composer (Unsloth/Openbox-style).
- Local-machine optimization presets for `llama-server` flags (with manual override).
- Prefer code reuse/hybrid architecture.

## Non-goals (for initial MVP)
- MCP server integration (deferred; Unsloth MCP support is recent).
- Complex `edit_file`/patch tool (Unsloth models have had issues; prefer shell/file access).
- Full web search backend (start with URL fetch; add search when a backend is configured).
- Perfect sandboxing/security hardening (provide sane limits/controls; hardening is follow-up).

## Architecture

### Workspace layout
```text
llama-studio/
  Cargo.toml
  crates/
    llama-agent-core/   # UI-agnostic core (Tokio/reqwest/serde/futures only)
    llama-server/       # llama-server process wrapper (expand to manager)
    llama-models/       # HF cache GGUF scanner
  apps/
    llama-studio-gpui/  # chat-central GPUI app (gpui 0.3.0, gpui-kit 1.0.0)
  docs/
```

### Core responsibilities
- `llama-agent-core`
  - OpenAI-compatible LLM client (chat + SSE streaming + tool-call accumulation)
  - Agent turn loop (max steps, cancellation, tool execution, prompted-tool fallback)
  - Posture-aware system prompt and tool exposure
  - Tool implementations (`shell`, `web_fetch`)
  - Shared config/state/types (postures, server config, model entries)
- `llama-server`
  - Spawn/stop `llama-server` process with args
  - (planned) health checks, logs, restart, status events
- `llama-models`
  - Scan HF hub cache for GGUF files and metadata
  - (planned) richer grouping, mmproj detection, incomplete download detection
- `llama-studio-gpui`
  - Chat-central UI, composer, streaming transcript rendering
  - Posture toggles, model/server controls
  - (planned) server/model panels and settings persistence

## UX design (v1)

### Main layout
- **Center (primary):** chat transcript (streaming, bottom-sticky).
- **Bottom:** composer text box + footer controls.
- **Top/side (compact):** server URL, model selection, server status.

### Composer footer toggles (required)
- `Shell: Ask | Auto` (default `Ask`) — no `Off` option; the shell tool is always exposed
- `Web: Off | Fetch` (default `Fetch`)
- `Sandbox: On | Off` (default `On`) — workspace confinement for shell cwd; Off removes it and is rendered as a warning state

Behavior:
- `Off` (web) = tool not exposed to model for that turn.
- `Ask` = shell command requires explicit approval in UI.
- `Auto` = shell tool runs automatically (still capped; confined when Sandbox is On).
- `Fetch` = URL fetch only (no search).
- `Sandbox: Off` = shell cwd is not confined to the workspace root (timeout/output caps still apply).

## Agent/tool design

### Tools (flat schemas)
- `shell { command: string, cwd?: string, timeout_ms?: integer }`
- `web_fetch { url: string, max_chars?: integer }`

### Safety/limits (v1 defaults)
- Shell cwd confined to workspace root.
- Shell timeout capped (default 30s, max 120s).
- Output capped/truncated (tool result + UI display).
- Web fetch `http/https` only, timeout, byte/char cap, HTML-to-text extraction.
- Agent max steps capped (default 16).
- Cancellation supported.

### Model compatibility
- Native OpenAI tool calls supported.
- Prompted JSON tool-call fallback supported (`{"tool_call":{...}}`) for flaky models.
- No `edit_file` tool in v1; use `shell` for file operations.

## llama-server management plan
- Launch `llama-server` with selected GGUF and generated args.
- Readiness probe (`/health`, fallback `/v1/models`).
- Capture stdout/stderr into bounded log buffer for UI.
- Clean shutdown on stop/exit; restart on config/model change.
- Expose base URL to agent client (default `http://127.0.0.1:9931/v1`).

## HF model selection plan
- Scan `$HF_HOME/hub` or `~/.cache/huggingface/hub`.
- Discover `models--org--name/snapshots/<rev>/*.gguf`.
- Prefer `refs/main` revision when present.
- Parse quant/size/filename; mark incomplete entries.
- (next) detect companion projector (`mmproj*`) and group variants.

## Optimization plan
- Detect local hardware (CPU/RAM/GPU VRAM where available).
- Presets: `Safe | Balanced/Auto | Max`.
- Map to llama-server args: threads, `-c`, `-ngl`, batch/ubatch, mmap/mlock, flash-attn/kv cache where supported.
- Manual override field for raw extra args.
- Constrain options by detected build/model capabilities.

### Precedence & persistence
- Precedence (highest wins): raw extra-args override > explicit user settings > preset defaults > hardware-detected defaults.
- Hardware detection produces *defaults* only; it must never silently override explicit user settings.
- Persist settings as TOML in the config dir (e.g. `config.toml` with a `ServerConfig` section); settings panel edits this file and the server manager applies it (restart on change).
- Model-derived inputs (quant/size parsed by `llama-models`) feed heuristics as estimates, not decisions; any model-driven suggestions are advisory and require user confirmation.

## Milestones
1. **Foundation (done):** workspace + core crates + GPUI shell + posture toggles + streaming agent loop.
2. **Usable local chat (in progress):** server/model controls, model list, reliable send/cancel/approval UX.
3. **Server+model management:** HF GGUF picker, llama-server start/stop/logs/health, auto base URL/model wiring.
4. **Optimization:** hardware presets and arg tuning UI.
5. **Polish:** stick-to-bottom scroll, transcript persistence, settings persistence, better error states.
6. **Hybrid integration:** embed core into AgentCode central chat view; evaluate Valinor backend reuse.
