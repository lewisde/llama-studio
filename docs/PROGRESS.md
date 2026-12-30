# Llama Studio — Progress

Last updated: 2026-12-28

## Recent updates (2026-12-28)
- Web search: added `WebPosture::Search` — web tool toggle is now `Off | Fetch | Search`.
  `Search` exposes a `web_search(query, category?, max_results?)` tool backed by a SearXNG
  instance (`GET {base}/search?q=...&format=json`). Base URL from `SEARXNG_URL` env or
  `UiSettings.searxng_base_url` (env wins). Note: instance must enable the JSON format
  (`search.formats: [html, json]` in settings.yml); the tool error tells you how. Finished
  after a compile break (borrow error in `searxng_base_url`) and cleaned up clippy warnings
  (`cargo clippy` now clean; removed unused `llama-models` dep from the app crate until the
  HF picker UI lands).
- Model selection: replaced the wrapping model-chips row and free-text model input with a
  `Select` dropdown (gpui-component `SelectState<Vec<String>>`) in the top bar; populated
  automatically from `/v1/models` at app start. `Models` button relabeled `Sync` to re-fetch.
- Shell posture: removed `Off`; now `Ask | Auto` only. Shell tool is always exposed;
  posture governs approval only.
- Shell sandbox toggle: `AgentConfig`/`UiSettings` gained `shell_sandbox: bool` (default `true`).
  When Off, `shell::run` no longer confines cwd to the workspace root. UI chip
  `Sandbox: On | Off` in the composer footer (red when Off); each change is logged to the transcript.
- Router-mode server management: app starts `llama-server --models-preset ~/.config/llama.cpp/models.ini
  --models-max 1 --slot-save-path ~/.cache/llama-studio/slots` at launch (skipped if the port already
  serves); the child is killed when the app exits (Drop guard).
- Per-session KV cache: `llama-agent-core` gained `llm::slots::SlotCache` — restores the session slot
  before a turn and saves after a clean turn via `/slots/0/{restore,save}` (best-effort; endpoints only
  exist while the model is loaded), with 7-day stale-file cleanup. Client now sends `cache_prompt: true`.

## Summary
A new hybrid workspace was scaffolded at `/home/dlewis/Projects/llama-studio/` (separate from existing `AgentCode`/`Valinor` repos). The reusable core + a chat-central GPUI app are in place and the app runs.

## Completed

### 1. Workspace / hybrid scaffold
- Created workspace:
  - `crates/llama-agent-core` (UI-agnostic)
  - `crates/llama-server` (llama-server wrapper)
  - `crates/llama-models` (HF cache scanner)
  - `apps/llama-studio-gpui` (chat-central GPUI app)
- Pinned app to `gpui = "=0.3.0"` and `gpui-kit = "1.0.0"` (AgentCode-compatible stack).

### 2. Core agent/runtime (`llama-agent-core`)
- Added posture types:
  - `ShellPosture`: `Ask | Auto` (default `Ask`; `Off` removed 2026-12-28)
  - `WebPosture`: `Off | Fetch` (default `Fetch`)
- Added posture-aware system prompt builder.
- Added OpenAI-compatible LLM client/types/SSE streaming:
  - `/v1/chat/completions` streaming
  - tool-call accumulation
  - model listing via `/models`
- Added agent runtime turn loop:
  - streams assistant deltas
  - executes tool calls
  - max-step limit
  - cancellation flag
  - prompted JSON tool-call fallback (`{"tool_call":...}`)
  - shell approval channel/event for `Ask` posture
- Added v1 tools (flat schemas):
  - `shell(command, cwd?, timeout_ms?)`
    - runs via `sh -c`
    - workspace-root-confined cwd
    - timeout/output caps
  - `web_fetch(url, max_chars?)`
    - http/https only
    - timeout/size/char caps
    - basic HTML-to-text extraction

### 3. Model/server support crates
- `llama-models`: scans HF cache (`~/.cache/huggingface/hub/models--*/snapshots/*/*.gguf`), prefers `refs/main`, extracts basic quant/size metadata.
- `llama-server`: minimal process spawn/stop wrapper and base URL helper (foundation for full manager).

### 4. GPUI chat-central app (`llama-studio-gpui`)
- Chat transcript is the central panel.
- Composer with text input and Send/Stop.
- **Posture toggles in composer footer** (bottom of text box): Shell/Web.
- Shell approval UI (Approve/Reject) for `Ask` posture.
- Server base URL input (default `http://127.0.0.1:9931/v1`).
- Model dropdown (`Select`) + `Sync` button to fetch `/v1/models` (auto-populated at startup).
- Agent events wired into transcript (deltas, tool start/finish, errors, approvals).

## Fixes / issues encountered

### Build issues fixed
- Missing `futures::SinkExt` import in LLM stream sender path.
- `llama-models` missing dependency on `llama-agent-core` for shared model type.
- GPUI app scaffold compile errors:
  - wrong `AgentEvent` import path (`agent::runtime::AgentEvent`)
  - missing `FluentBuilder` / `Sizable` trait imports
  - `Application::new()` / window open API mismatch for gpui 0.3
  - `whitespace_pre_wrap()` method not available in this gpui version
- Removed unused `anyhow` workspace deps causing warning noise.

### Runtime issue fixed
- Panic on Send: `there is no reactor running...` caused by `tokio::spawn` from GPUI thread.
  - Fixed by spawning agent turns on a shared Tokio runtime.

### Window not showing (fixed)
- Initial scaffold bypassed gpui-kit setup/root.
- Fixed by using `gpui_kit::application().with_assets(...).run(...)`, `gpui_kit::init(cx)`, and `gpui_kit::open_window(...).detach()`.

## Current status (verified)
- `cargo check -p llama-agent-core -p llama-models -p llama-server` passes.
- `cargo check -p llama-studio-gpui` passes.
- App launches and window displays.
- Buttons/text box work.
- Send no longer panics; when server/model is unavailable it reports an appropriate error message.
- Default server port switched to `9931`; server URL is editable.
- Model list fetch (`/v1/models`) wired via `Models` button.

## Known gaps / rough edges
- UI is scaffold-level (functional, not polished).
- Transcript is plain text (no markdown rendering, no per-message rich components yet).
- No true "stick to bottom only when near bottom" scroll behavior yet.
- No Enter/Ctrl+Enter send keybinding yet.
- No settings persistence (postures/server/model/workspace reset on restart).
- No HF cache GGUF picker UI yet (scanner exists, not wired).
- No llama-server start/stop/logs/health controls in UI yet (wrapper exists, not manager/UI).
- No hardware auto-optimization presets yet.
- `llama-models`/`llama-server` currently show unused-dep warnings in app because not wired into UI.
- No tests added yet for new runtime/tools/scanner.
- **Context can be lost silently on turn failure:** on error/cancel the runtime rolls history back to pre-turn (`AgentEvent::History(err.history)` in `crates/llama-agent-core/src/agent/runtime.rs`) while the transcript (`items`) still shows the turn (`apps/llama-studio-gpui/src/ui/app_view.rs` replaces history silently). A dead/not-loading server causes repeated rollbacks, so “continue” replays near-zero committed history. See `docs/WISHLIST.md` “Context fragility…” and “Planned fix (retain context, not just warn) — 2026-12-28 notes”.

## 2026-12-28 investigation note (pickup)
- Confirmed root cause for “agent lost context without telling me”: transcript `items` and committed `history` diverge; error path rolls back history to pre-turn. This is intentional for message well-formedness but destructive for continuity when failures happen before any tool exchange (e.g. server/router not loading).
- Desired fix is **retain context**, not just warn: keep the user turn on pre-tool-exchange failures (optionally add a synthetic failure marker), only roll back for broken tool-exchange well-formedness; commit safe tool-loop boundaries; persist history/transcript to disk; distinguish router-dead/not-ready from normal turn errors.
- **Started (2026-12-28):** (1) first pass landed in `crates/llama-agent-core/src/agent/runtime.rs` (`rollback_or_preserve` + `repair_dangling_tool_calls`). Pre-tool-exchange HTTP/stream/no-output errors now preserve committed history including the current user message; tool-exchange failures/cancels preserve/repair tool history instead of dropping to pre-turn. (5) `http_error_is_reported_not_swallowed` updated to assert preserved history. (3) first slice landed in `apps/llama-studio-gpui/src/ui/app_view.rs`: session `history`+`items` persisted to `~/.local/share/llama-studio/session-default.json` (load on startup, save on turn start/History/Done).
- **Still needed:** explicit connect-error runtime test; mid-tool-loop failure/cancel boundary test; fuller persistence (per-session, migration/versioning, save on more mutations/settings, restore UX); distinguish router dead/not-ready from turn errors; decide whether to inject a synthetic assistant failure marker into committed history (currently error is surfaced in transcript/UI, user message is preserved).

## Recommended next implementation order
1. Wire HF cache model picker (using `llama-models`) and server process controls (start/stop/health/log tail).
2. Auto-select model from running server (`/v1/models`) and improve status/error UX.
3. Add settings persistence + workspace picker.
4. Implement stick-to-bottom transcript behavior and better streaming message rendering.
5. Add hardware detection + llama-server arg presets.
6. Extract/embed core into AgentCode central `Editor | Chat | Split` view.
