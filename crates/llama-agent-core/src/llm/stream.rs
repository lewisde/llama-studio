use serde::Deserialize;

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct StreamChunk {
    #[serde(default)]
    pub choices: Vec<StreamChoice>,
    /// Token usage, sent in a final chunk when the request sets
    /// `stream_options: {"include_usage": true}` (llama-server supports this).
    #[serde(default)]
    pub usage: Option<Usage>,
    /// Server-measured prompt/eval timings (llama-server sends this on the final
    /// stream chunk). Preferred over client-side stopwatch math when present.
    #[serde(default)]
    pub timings: Option<StreamTimings>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct StreamTimings {
    #[serde(default)]
    pub prompt_n: u32,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub prompt_per_second: f64,
    #[serde(default)]
    pub predicted_n: u32,
    #[serde(default)]
    pub predicted_ms: f64,
    #[serde(default)]
    pub predicted_per_second: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct StreamChoice {
    #[serde(default)]
    pub delta: StreamDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct StreamDelta {
    #[serde(default)]
    pub content: Option<String>,
    /// Thinking/reasoning tokens (`reasoning_content` in llama.cpp and DeepSeek,
    /// `reasoning` in some OpenAI-compatible gateways).
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<StreamToolCall>>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct StreamToolCall {
    #[serde(default)]
    pub index: usize,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub function: Option<StreamFunctionDelta>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct StreamFunctionDelta {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SseEvent {
    Chunk(StreamChunk),
    Done,
    /// Non-fatal unparseable data line (kept separate from fatal transport/HTTP errors).
    Malformed(String),
    /// Fatal request, HTTP status, or mid-stream transport failure.
    Error(String),
}

const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Default)]
pub struct SseParser {
    buffer: Vec<u8>,
    data_lines: Vec<String>,
    done: bool,
}

impl SseParser {
    pub fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        if self.done {
            return Vec::new();
        }
        self.buffer.extend_from_slice(bytes);
        let mut events = Vec::new();
        let mut cursor = 0usize;
        while let Some(rel_end) = self.buffer[cursor..].iter().position(|b| *b == b'\n') {
            let end = cursor + rel_end;
            let raw = &self.buffer[cursor..end];
            cursor = end + 1;
            let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
            let text = String::from_utf8_lossy(raw).into_owned();
            self.process_line(&text, &mut events);
            if self.done {
                break;
            }
        }
        if self.done {
            self.buffer.clear();
            self.data_lines.clear();
            return events;
        }
        if cursor > 0 {
            self.buffer.drain(..cursor);
        }
        if self.buffer.len() > MAX_LINE_BYTES {
            let dropped = std::mem::take(&mut self.buffer).len();
            self.data_lines.clear();
            events.push(SseEvent::Malformed(format!(
                "SSE line exceeded {MAX_LINE_BYTES} bytes ({dropped} buffered); dropped"
            )));
        }
        events
    }

    fn process_line(&mut self, text: &str, events: &mut Vec<SseEvent>) {
        if text.is_empty() {
            // Blank line dispatches the accumulated event.
            if self.data_lines.is_empty() {
                return;
            }
            let data = self.data_lines.join("\n");
            self.data_lines.clear();
            let value = data.trim();
            if value == "[DONE]" {
                self.done = true;
                events.push(SseEvent::Done);
                return;
            }
            if value.is_empty() {
                return;
            }
            match serde_json::from_str::<StreamChunk>(value) {
                Ok(chunk) => events.push(SseEvent::Chunk(chunk)),
                Err(err) => events.push(SseEvent::Malformed(format!("{err}: {value}"))),
            }
            return;
        }
        if text.starts_with(':') {
            return; // SSE comment / keep-alive
        }
        if let Some(value) = text.strip_prefix("data:") {
            // Per SSE spec, strip a single optional leading space after `data:`.
            self.data_lines
                .push(value.strip_prefix(' ').unwrap_or(value).to_string());
        }
        // Ignore other SSE fields (`event:`, `id:`, `retry:`).
    }

    pub fn is_done(&self) -> bool {
        self.done
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct StreamAccumulator {
    pub text: String,
    pub reasoning: String,
    pub tool_calls: Vec<AccumulatedToolCall>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AccumulatedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl StreamAccumulator {
    pub fn apply(&mut self, chunk: &StreamChunk) {
        for choice in &chunk.choices {
            if let Some(reason) = &choice.finish_reason
                && !reason.is_empty()
            {
                self.finish_reason = Some(reason.clone());
            }
            if let Some(reasoning) = &choice.delta.reasoning_content {
                self.reasoning.push_str(reasoning);
            }
            if let Some(content) = &choice.delta.content {
                self.text.push_str(content);
            }
            let Some(calls) = &choice.delta.tool_calls else {
                continue;
            };
            for call in calls {
                if call.index > 256 {
                    continue;
                }
                while self.tool_calls.len() <= call.index {
                    self.tool_calls.push(AccumulatedToolCall::default());
                }
                let slot = &mut self.tool_calls[call.index];
                if let Some(id) = &call.id
                    && slot.id.is_empty()
                {
                    slot.id.push_str(id);
                }
                if let Some(function) = &call.function {
                    if let Some(name) = &function.name {
                        slot.name.push_str(name);
                    }
                    if let Some(arguments) = &function.arguments {
                        slot.arguments.push_str(arguments);
                    }
                }
            }
        }
    }

    /// Tool calls with an actual function name (drops sparse index placeholders).
    pub fn non_empty_tool_calls(&self) -> Vec<&AccumulatedToolCall> {
        self.tool_calls
            .iter()
            .filter(|c| !c.name.trim().is_empty())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_split_chunks_crlf_comments_and_done() {
        let raw = ": keep-alive\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"héllo\"}}]}\r\n\r\ndata: [DONE]\n\n";
        let bytes = raw.as_bytes();
        let mut parser = SseParser::default();
        let mut events = Vec::new();
        // Feed one byte at a time to exercise partial UTF-8 and line framing.
        for b in bytes {
            events.extend(parser.push(std::slice::from_ref(b)));
        }
        assert!(parser.is_done());
        assert_eq!(events.len(), 2);
        match &events[0] {
            SseEvent::Chunk(c) => assert_eq!(c.choices[0].delta.content.as_deref(), Some("héllo")),
            other => panic!("unexpected event: {other:?}"),
        }
        assert_eq!(events[1], SseEvent::Done);
    }

    #[test]
    fn handles_multi_line_data_events() {
        let mut parser = SseParser::default();
        let events =
            parser.push(b"data: {\"choices\":[{\"delta\":{\"con\ndata: tent\":\"x\"}}]}\n\n");
        // Joining data lines with '\n' must still be invalid JSON inside string; use whitespace split point instead.
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], SseEvent::Malformed(_)));

        let mut parser = SseParser::default();
        let events = parser.push(b"data:\n");
        assert!(events.is_empty());
        let events = parser.push(b"data: {\"choices\":[]}\n\n");
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], SseEvent::Chunk(_)));
    }

    #[test]
    fn parses_reasoning_timings_and_finish_reason() {
        let json = r#"{"choices":[{"delta":{"reasoning_content":"think"},"finish_reason":null}],"usage":{"prompt_tokens":5,"completion_tokens":3},"timings":{"prompt_n":5,"prompt_ms":10.0,"prompt_per_second":500.0,"predicted_n":3,"predicted_ms":30.0,"predicted_per_second":100.0}}"#;
        let mut parser = SseParser::default();
        let events = parser.push(format!("data: {json}\n\n").as_bytes());
        let SseEvent::Chunk(chunk) = &events[0] else {
            panic!("expected chunk");
        };
        assert_eq!(
            chunk.choices[0].delta.reasoning_content.as_deref(),
            Some("think")
        );
        assert!((chunk.timings.unwrap().predicted_per_second - 100.0).abs() < f64::EPSILON);

        let mut acc = StreamAccumulator::default();
        acc.apply(chunk);
        assert_eq!(acc.reasoning, "think");
    }

    #[test]
    fn accumulator_concatenates_fragmented_names_and_skips_empty_slots() {
        let mut acc = StreamAccumulator::default();
        for json in [
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"sh"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"ell","arguments":"{\"command\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"ls\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        ] {
            let chunk: StreamChunk = serde_json::from_str(json).unwrap();
            acc.apply(&chunk);
        }
        assert_eq!(acc.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(acc.tool_calls.len(), 2);
        let non_empty = acc.non_empty_tool_calls();
        assert_eq!(non_empty.len(), 1);
        assert_eq!(non_empty[0].name, "shell");
        assert_eq!(non_empty[0].arguments, "{\"command\":\"ls\"}");
    }
}
