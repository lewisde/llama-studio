# Wishlist

Ideas and things to come back to.

## Logging

- [ ] Decide what to capture and where:
  - Option A: restart llama-server(s) with stdout/stderr redirected to a log file
    (currently PID 4655 logs into a pipe consumed by llama-studio-gpui; PID 4624 logs to /dev/pts/1).
  - Option B: poller that periodically snapshots endpoints to disk:
    - /health (both :9931 and :33137)
    - /v1/models (status, ctx)
    - /slots (idle/busy, tokens)
- [ ] Decide log format: plain text vs structured (JSON lines), rotation, retention.
- [ ] Decide what's worth logging: requests, errors, slot activity, GPU/Vulkan memory.

## Perf / config notes (2026-12-28)

- Vulkan perf baseline (Swift-Qwen4-35B-A3B-IQ2_XXS, llama.cpp-vulkan): ~20 tok/s generation
  after shader-cache warmup (512 tok run in ~25.8 s; first run ~13 tok/s incl. warmup).
- [ ] Drop ctx to 64384 (never hit the cache limit at current setting; was serving at
  --ctx-size 570624). Change is in the router/models preset — restart llama-studio after
  (app respawns the server child on launch; see PROGRESS.md router-mode notes).

## Context fragility / transcript-vs-history divergence (2026-12-28)

Symptom: a session stayed open across ~15 visible turns, yet "continue" behaved as if
context were lost. The session was not the problem; `items` and `history` are two
separate fields that can diverge.

- `apps/llama-studio-gpui/src/ui/chat_view.rs:54` `items: Vec<TranscriptItem>` — the
  display transcript.
- `apps/llama-studio-gpui/src/ui/chat_view.rs:62` `history: Vec<ChatMessage>` —
  "committed conversation history from completed turns."

`history` only advances on a clean `Done`. On error the runtime rolls it back to its
pre-turn value while `items` still renders the exchange:

- `crates/llama-agent-core/src/agent/runtime.rs:147` `tx.send(AgentEvent::History(err.history))`
  (comment at :145-146 explains the rollback intent: avoid a dangling/unanswered user
  message or partial tool exchange).

Net effect: transcript length is not a measure of what the model knows. A turn that
fails leaves visible text with no committed history, so a later "continue" replays a
shorter `history` than the transcript implies.

Trigger found: a bad preset key kills the router at init (hard failure, not a warning):

    failed to initialize router models: option 'spec-draft-gguf' not recognized
    in preset 'gufo-org/Qwen4-35B-A3B-DFlash2-GGUF:Q4_K_M'

If the router is dead, every turn errors, each turn rolls history back, and the session
looks healthy while carrying near-zero history. Fixed in `~/.config/llama.cpp/models.ini`
(`spec-draft-gguf` -> `spec-draft-model`; build 13732 uses `-md`/`--spec-draft-model`).

- [~] Persist the transcript to disk. Currently there is no store: no
  `~/.config/llama-studio` or `~/.local/share/llama-studio` exists, and nothing writes
  `history` to disk. `~/.cache/llama-studio/slots/` holds only KV slot binaries. Turns
  exist nowhere but the screen, so failed turns are unrecoverable.
  - 2026-12-28: first slice landed. App now loads/saves `~/.local/share/llama-studio/session-default.json`
    (committed `history` + transcript `items`) on startup / turn start / History / Done.
    Still missing: settings, per-session files, versioning/migration, explicit save on every item mutation, UI controls.
- [ ] Surface divergence instead of hiding it: when `items.len()` and `history.len()`
  disagree (or when `AgentEvent::Error` fires), show that committed history lagged.
  Silent rollback is what made this hard to diagnose.
- [ ] Decide rollback policy: dropping the turn entirely is correct for request
  well-formedness but destructive for continuity. Consider appending an explicit
  error/user marker so the model can see a turn failed rather than silently vanishing.
- [ ] Distinguish "router dead" from "turn failed" in the UI. A dead router currently
  reads as ordinary per-turn errors, which invites the wrong mental model.
- [ ] Validate preset keys at edit time, before spawning. Unknown keys are a hard init
  failure, so a typo costs the whole session rather than one turn.

### Planned fix (retain context, not just warn) — 2026-12-28 notes

Goal: server not loading / connect errors must **not** erase committed context or the
user's just-sent message.

Root cause (code):
- `crates/llama-agent-core/src/agent/runtime.rs`: `run_turn` builds
  `messages = [system] + input.history + current user message` and keeps
  `original_history` (pre-user-message). On any error it returns
  `TurnError { history: original_history }`; on cancel before completion it also returns
  `original_history`.
- `spawn_turn` emits `AgentEvent::History(err.history)` (rollback) then Error/Done.
- `apps/llama-studio-gpui/src/ui/app_view.rs` applies this by replacing
  `self.chat.history = history` silently. `items` (transcript) still shows the exchange,
  so the next turn sends old history + new input but not the dropped user turn.

Implementation direction (pick up here):
1. **Do not roll back the whole turn on pre-tool-exchange failures.** For connect
   refused / server loading/503 / timeout / "no output" / stream errors that happen
   before any tool exchange is committed, keep
   `original_history + user message` (optionally append a synthetic assistant/error
   marker like `(request failed: <err>)` so the model sees the failure instead of a
   ghost gap). Only roll back when message well-formedness is at risk.
   - 2026-12-28: landed in `crates/llama-agent-core/src/agent/runtime.rs` via `rollback_or_preserve()` / `repair_dangling_tool_calls()`. Pre-tool-exchange errors/cancels preserve committed history including the current user message; tool-exchange failures preserve/repair history instead of dropping to pre-turn.
2. **Commit safe boundaries during tool loops.** If tools already ran but a later model
   step fails, do not discard completed user/assistant-tool_call/tool-result messages.
   Persist through the last valid boundary, or synthesize tool error results for any
   unfinished tool_call ids, instead of jumping back to pre-turn history.
   - 2026-12-28: first pass landed (same runtime change); still needs a dedicated runtime test for mid-tool-loop failure/cancel boundary.
3. **Persist history + transcript to disk.** History lives only in memory
   (`apps/llama-studio-gpui/src/ui/chat_view.rs` `ChatViewState.history/items`); only KV
   slot binaries go to `~/.cache/llama-studio/slots/`. Save/load per session/workspace
   (e.g. `~/.local/share/llama-studio/`), write on History/Done and on mutation.
   - 2026-12-28: first slice landed in `apps/llama-studio-gpui/src/ui/app_view.rs` (`~/.local/share/llama-studio/session-default.json`, load on startup, save on turn start/History/Done). Not complete (no per-session/versioning/full mutation coverage/settings).
4. **Handle server-not-ready as non-destructive.** On health/connect failure, keep the
   pending user message committed locally and retry when healthy (or allow resend
   without losing prior turns). Distinguish "router dead/not ready" from model errors.
5. **Tests:** add runtime test proving HTTP/connect error does not drop prior committed
   turns or the current user turn when no tool exchange was emitted; add tool-loop
   failure-boundary test.
   - 2026-12-28: updated `http_error_is_reported_not_swallowed` to assert preserved history; still need explicit connect-error case and tool-loop boundary case.

Suggested first slice: (1) + (5), then (3), then (2)/(4). **Status:** (1) done (first pass), (3) done (first slice), (5) partial, (2)/(4) still needed.

## Server control

- [ ] Allow the agent to request a router/llama-server restart (useful after `models.ini` edits or stuck server/model state). Gate behind explicit user approval (same as shell), show clear status before/after, and confirm/refuse if a turn is actively streaming. Prefer a dedicated action/tool over shelling out.
- [ ] UI: consider repurposing `Sync` or adding a separate `Restart server` button (Sync currently only refreshes the model list).
