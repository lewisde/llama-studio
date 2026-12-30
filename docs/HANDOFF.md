# Llama Studio — Handoff

## What this is
A new hybrid project scaffold for a local Llama agent desktop app.

- Location: `/home/dlewis/Projects/llama-studio/`
- Goal: chat-central GPUI app that can manage local `llama-server`, pick GGUF models from HF cache, and run a local agent loop (shell + web fetch) with posture toggles.
- Hybrid intent: keep agent/runtime logic UI-agnostic so it can be reused by AgentCode (GPUI) and later Valinor (Freya backend reuse).

## Repo layout
- `crates/llama-agent-core/` — reusable core (LLM client + SSE + agent loop + tools + postures + shared types)
- `crates/llama-models/` — HF cache GGUF scanner
- `crates/llama-server/` — llama-server process wrapper (basic)
- `apps/llama-studio-gpui/` — GPUI chat-central app (gpui 0.3.0 / gpui-kit 1.0.0)
- `docs/PLAN.md` — product/architecture plan
- `docs/PROGRESS.md` — what’s done / known gaps

## How to run

### Check core crates
```bash
cd /home/dlewis/Projects/llama-studio
cargo check -p llama-agent-core -p llama-models -p llama-server
```

### Run the GUI app
```bash
cd /home/dlewis/Projects/llama-studio
cargo run -p llama-studio-gpui
```

## How to use (current MVP UI)
1. Start a local OpenAI-compatible server (typically `llama-server`) on port `9931`, or change the server URL in the top bar.
2. In the app top bar:
   - Server URL defaults to `http://127.0.0.1:9931/v1` (editable)
   - Pick a model from the dropdown (auto-populated from `/v1/models` at startup; click `Sync` to re-fetch)
3. Use the composer (center panel bottom):
   - Type a prompt
   - Click `Send` / `Stop`
4. Use posture toggles at the **bottom of the composer**:
   - `Shell: Ask | Auto` (default Ask; no `Off` — the shell tool is always exposed)
   - `Web: Off | Fetch` (default Fetch)
   - `Sandbox: On | Off` (default On; Off removes workspace confinement for shell cwd)
5. If Shell is `Ask` and the model requests a shell command, Approve/Reject buttons appear.

## Important implementation notes

### Runtime/threading
- GPUI runs the UI; Tokio is required for HTTP/SSE/process I/O.
- `AgentRuntime::spawn_turn()` now spawns work on a shared Tokio runtime (fixes the "no reactor running" panic).
- The UI uses `cx.spawn_in(window, ...)` to pump agent events back into the GPUI view.

### Agent behavior
- Shell tool is always exposed; posture governs approval (`Ask`) vs automatic runs (`Auto`).
- Web tool is posture-dependent (not advertised when `Off`).
- Shell Ask posture emits an approval event and waits for UI decision.
- Tool results are fed back into the model as tool messages.
- Prompted JSON tool-call fallback is supported for models that emit tool calls as text.

### Safety defaults (v1)
- Shell cwd confined to workspace root (toggleable via `Sandbox: On | Off`; Off removes confinement, caps still apply)
- shell timeout capped (default 30s, max 120s)
- output truncation/caps
- web fetch only `http/https`, timeout and size/char limits
- max agent steps capped (16)

## Known limitations / next tasks

### High priority (next)
1. **Retain context on server/turn failures (bug, do not just warn)**
   - Symptom: transcript looked fine but “continue” lost context because committed `history` rolled back while `items` remained visible.
   - Root cause: `crates/llama-agent-core/src/agent/runtime.rs` emits `AgentEvent::History(original_history)` on error/cancel; `apps/llama-studio-gpui/src/ui/app_view.rs` applies it silently.
   - Fix direction (see `docs/WISHLIST.md` “Planned fix…” + `docs/PROGRESS.md` 2026-12-28 note): preserve user turn on pre-tool-exchange failures (optional synthetic failure marker), roll back only for broken tool-exchange well-formedness, commit safe tool-loop boundaries, persist history/transcript to disk, distinguish router dead/not-ready from turn errors.
   - **Started 2026-12-28:** (1) rollback-policy first pass landed (`rollback_or_preserve` / `repair_dangling_tool_calls` in runtime) + `http_error_is_reported_not_swallowed` now asserts preserved history. (3) first persistence slice landed (`~/.local/share/llama-studio/session-default.json`, load on startup, save on turn start/History/Done).
   - **Next:** connect-error test; mid-tool-loop failure/cancel boundary test; decide/implement synthetic assistant failure marker vs UI-only error; fuller persistence (per-session/versioning/more save points/settings/restore UX); distinguish router dead/not-ready from turn errors.
2. **Wire HF GGUF picker UI** using `llama-models::scan_hf_cache()`
   - show repo/quant/size/path
   - allow selecting a GGUF
3. **Wire llama-server manager UI** (expand `llama-server` crate)
   - start/stop/restart selected model
   - health check (`/health` or `/v1/models`)
   - log tail in UI
   - set app server URL/model automatically when ready
4. **Settings persistence**
   - server URL, model, postures, workspace root, server args
5. **Chat UX polish**
   - true stick-to-bottom behavior (only when near bottom)
   - better message rendering (markdown/code blocks later)
   - Enter/Ctrl+Enter send

### Medium priority
5. **Local optimization presets**
   - detect CPU/RAM/GPU VRAM (best effort)
   - presets Safe/Balanced/Max
   - map to llama-server args (`-t`, `-c`, `-ngl`, batch, mmap/mlock/flash-attn where supported)
6. **Tooling improvements**
   - optional `read_file`/`list_dir`/`write_file` flat tools (still no complex edit patch tool)
   - better shell command preview/cwd display

### Hybrid integration
7. **AgentCode integration** (same GPUI stack)
   - depend on `llama-agent-core`
   - add central `Editor | Chat | Split` mode (chat can become main panel)
   - reuse composer posture toggles + approval pattern
8. **Valinor integration** (Freya)
   - reuse core backend only (no GPUI UI reuse)
   - adapt Freya agent panel to core runtime/config/events

## Files to know (quick map)
- `crates/llama-agent-core/src/agent/posture.rs` — shell/web posture enums
- `crates/llama-agent-core/src/agent/prompt.rs` — posture-aware system prompt
- `crates/llama-agent-core/src/agent/runtime.rs` — agent turn loop/events/approval/cancel
- `crates/llama-agent-core/src/agent/tools/shell.rs` — shell tool
- `crates/llama-agent-core/src/agent/tools/web.rs` — web fetch tool
- `crates/llama-agent-core/src/llm/client.rs` — OpenAI-compatible client (`/models`, streaming chat)
- `crates/llama-agent-core/src/llm/stream.rs` — SSE parser + tool-call accumulator
- `crates/llama-models/src/lib.rs` — HF cache scanner
- `crates/llama-server/src/lib.rs` — llama-server process wrapper
- `apps/llama-studio-gpui/src/main.rs` — GPUI bootstrap
- `apps/llama-studio-gpui/src/ui/app_view.rs` — main chat UI + posture/sandbox toggles + model dropdown + Sync
- `apps/llama-studio-gpui/src/ui/chat_view.rs` — transcript state/runtime event application

## Gotchas
- If the GUI was started before a rebuild, kill the old process and rerun `cargo run -p llama-studio-gpui`.
- `llama-models` and `llama-server` are currently not fully wired into the GUI (expect unused-dep warnings until then).
- The app currently assumes an OpenAI-compatible server endpoint; it does not auto-launch `llama-server` yet.
- Web support is fetch-only (no search backend). 
