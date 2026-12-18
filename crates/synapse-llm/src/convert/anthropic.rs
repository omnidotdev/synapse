//! Conversion between internal types and Anthropic wire format

use std::time::{SystemTime, UNIX_EPOCH};

use crate::protocol::anthropic::{
    AnthropicContent, AnthropicContentBlock, AnthropicImageSource, AnthropicMessage, AnthropicMessageDelta,
    AnthropicRequest, AnthropicResponse, AnthropicResponseBlock, AnthropicStreamContentBlock, AnthropicStreamDelta,
    AnthropicStreamEvent, AnthropicTool, AnthropicToolChoice, AnthropicUsage,
};
use crate::types::{
    Choice, ChoiceMessage, CompletionParams, CompletionRequest, CompletionResponse, Content, ContentPart, FinishReason,
    FunctionCall, FunctionDefinition, Message, Role, StreamDelta, StreamEvent, StreamFunctionCall, StreamToolCall,
    ToolCall, ToolChoice, ToolChoiceFunction, ToolChoiceMode, ToolDefinition,
};

/// Default max tokens when not specified (Anthropic requires this field)
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Family and `(major, minor)` version of a Claude model id, e.g.
/// `claude-opus-5-5` is `("opus", (5, 5))` and `claude-sonnet-4-5-20250929`
/// is `("sonnet", (4, 5))`. `None` for ids that are not current-scheme
/// Claude ids (legacy `claude-3-...` or a non-Claude model)
fn claude_version(model: &str) -> Option<(&str, (u32, u32))> {
    let rest = model.strip_prefix("claude-")?;
    let (family, version) = rest.split_once('-')?;
    // Legacy ids lead with the version (`claude-3-5-haiku-...`)
    if !family.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let mut parts = version.split('-');
    let major = parts.next()?.parse().ok()?;
    // A dated snapshot suffix (8 digits) is not a minor version
    let minor = parts
        .next()
        .filter(|p| p.len() <= 2)
        .and_then(|p| p.parse().ok())
        .unwrap_or(0);
    Some((family, (major, minor)))
}

/// Whether the model accepts `temperature` / `top_p` / `top_k`
///
/// Claude models after the 4.6 generation reject sampling parameters with a
/// 400, so they are dropped rather than failing the request
fn accepts_sampling_params(model: &str) -> bool {
    match claude_version(model) {
        Some(("fable" | "mythos", _)) => false,
        Some((_, version)) => version <= (4, 6),
        None => true,
    }
}

/// Whether the model accepts a forced `tool_choice` (`any` or a named tool)
///
/// Opus and Sonnet from 5.5 and Fable / Mythos from 5.1 reject it with a 400,
/// so a forced choice degrades to `auto` there
fn accepts_forced_tool_choice(model: &str) -> bool {
    match claude_version(model) {
        Some(("opus" | "sonnet", version)) => version < (5, 5),
        Some(("fable" | "mythos", version)) => version < (5, 1),
        _ => true,
    }
}

// -- Inbound: Anthropic wire format -> internal types --

impl From<AnthropicRequest> for CompletionRequest {
    fn from(req: AnthropicRequest) -> Self {
        let mut messages: Vec<Message> = Vec::new();

        // Convert system prompt to a system message
        if let Some(system) = req.system {
            messages.push(Message {
                role: Role::System,
                content: Content::Text(system),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                is_error: false,
            });
        }

        // Convert Anthropic messages
        for msg in req.messages {
            messages.extend(anthropic_message_to_internal(msg));
        }

        Self {
            model: req.model,
            messages,
            params: CompletionParams {
                temperature: req.temperature,
                top_p: req.top_p,
                max_tokens: Some(req.max_tokens),
                stop: req.stop_sequences,
                frequency_penalty: None,
                presence_penalty: None,
                seed: None,
                reasoning_effort: req
                    .output_config
                    .as_ref()
                    .and_then(|config| config.get("effort"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
                thinking: req.thinking,
                output_config: req.output_config,
            },
            tools: req.tools.map(|tools| tools.into_iter().map(Into::into).collect()),
            tool_choice: req.tool_choice.map(|tc| anthropic_tool_choice_to_internal(&tc)),
            stream: req.stream.unwrap_or(false),
        }
    }
}

/// Convert a single Anthropic message to internal representation
///
/// A user message answering parallel tool calls carries several
/// `tool_result` blocks. Each becomes its own `Role::Tool` message, in
/// order, and any text or images alongside them follow as one user message
/// (Anthropic requires the results to lead the content, and `OpenAI`
/// requires tool messages to follow the assistant turn directly)
fn anthropic_message_to_internal(msg: AnthropicMessage) -> Vec<Message> {
    let role = match msg.role.as_str() {
        "assistant" => Role::Assistant,
        _ => Role::User,
    };

    let blocks = match msg.content {
        AnthropicContent::Text(text) => {
            return vec![Message {
                role,
                content: Content::Text(text),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                is_error: false,
            }];
        }
        AnthropicContent::Blocks(blocks) => blocks,
    };

    let mut messages = Vec::new();
    let mut parts = Vec::new();
    let mut tool_calls = Vec::new();

    for block in blocks {
        match block {
            AnthropicContentBlock::Text { text } => {
                parts.push(ContentPart::Text { text });
            }
            AnthropicContentBlock::Image { source } => {
                parts.push(anthropic_image_to_internal(source));
            }
            AnthropicContentBlock::ToolUse { id, name, input } => {
                let arguments = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_owned());
                tool_calls.push(ToolCall {
                    id,
                    function: FunctionCall { name, arguments },
                });
            }
            AnthropicContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                messages.push(Message {
                    role: Role::Tool,
                    content: tool_result_content_to_internal(content),
                    name: None,
                    tool_calls: None,
                    tool_call_id: Some(tool_use_id),
                    is_error: is_error.unwrap_or(false),
                });
            }
            AnthropicContentBlock::Unknown => {}
        }
    }

    // A message of only tool results needs no trailing message
    if !messages.is_empty() && parts.is_empty() && tool_calls.is_empty() {
        return messages;
    }

    let content = if parts.len() == 1 {
        match parts.into_iter().next() {
            Some(ContentPart::Text { text }) => Content::Text(text),
            Some(other) => Content::Parts(vec![other]),
            None => Content::Text(String::new()),
        }
    } else if parts.is_empty() {
        Content::Text(String::new())
    } else {
        Content::Parts(parts)
    };

    messages.push(Message {
        role,
        content,
        name: None,
        tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
        tool_call_id: None,
        is_error: false,
    });
    messages
}

/// Convert an Anthropic image source to an internal image part
fn anthropic_image_to_internal(source: AnthropicImageSource) -> ContentPart {
    let url = if source.source_type == "base64" {
        let mime = source.media_type.unwrap_or_else(|| "image/png".to_owned());
        format!("data:{mime};base64,{}", source.data)
    } else {
        source.data
    };
    ContentPart::Image { url, detail: None }
}

/// Convert a `tool_result` block's content to internal content
///
/// The string form stays text. The array form keeps its text and image
/// blocks as parts, so it returns to Anthropic as an array; any other block
/// kind is dropped
fn tool_result_content_to_internal(content: Option<AnthropicContent>) -> Content {
    match content {
        None => Content::Text(String::new()),
        Some(AnthropicContent::Text(text)) => Content::Text(text),
        Some(AnthropicContent::Blocks(blocks)) => Content::Parts(
            blocks
                .into_iter()
                .filter_map(|block| match block {
                    AnthropicContentBlock::Text { text } => Some(ContentPart::Text { text }),
                    AnthropicContentBlock::Image { source } => Some(anthropic_image_to_internal(source)),
                    _ => None,
                })
                .collect(),
        ),
    }
}

impl From<AnthropicTool> for ToolDefinition {
    fn from(tool: AnthropicTool) -> Self {
        Self {
            tool_type: "function".to_owned(),
            function: FunctionDefinition {
                name: tool.name,
                description: tool.description,
                parameters: Some(tool.input_schema),
            },
        }
    }
}

/// Convert Anthropic tool choice to internal representation
fn anthropic_tool_choice_to_internal(tc: &AnthropicToolChoice) -> ToolChoice {
    match tc.choice_type.as_str() {
        "any" => ToolChoice::Mode(ToolChoiceMode::Required),
        "tool" => tc.name.as_ref().map_or(ToolChoice::Mode(ToolChoiceMode::Auto), |name| {
            ToolChoice::Function(ToolChoiceFunction {
                tool_type: "function".to_owned(),
                function: crate::types::ToolChoiceFunctionName { name: name.clone() },
            })
        }),
        // "auto" and unknown types both default to Auto
        _ => ToolChoice::Mode(ToolChoiceMode::Auto),
    }
}

// -- Outbound: internal types -> Anthropic wire format --

/// Convert an internal `CompletionRequest` to Anthropic wire format
impl From<&CompletionRequest> for AnthropicRequest {
    fn from(req: &CompletionRequest) -> Self {
        let mut system = None;
        let mut messages = Vec::new();

        for msg in &req.messages {
            match msg.role {
                Role::System => {
                    system = Some(msg.content.as_text());
                }
                _ => push_anthropic_message(&mut messages, msg),
            }
        }

        let tools = req.tools.as_ref().map(|tools| {
            tools
                .iter()
                .map(|t| AnthropicTool {
                    name: t.function.name.clone(),
                    description: t.function.description.clone(),
                    input_schema: t
                        .function
                        .parameters
                        .clone()
                        .unwrap_or_else(|| serde_json::json!({"type": "object"})),
                })
                .collect()
        });

        let tool_choice = req
            .tool_choice
            .as_ref()
            .map(|choice| internal_tool_choice_to_anthropic(choice, accepts_forced_tool_choice(&req.model)));
        let sampling = accepts_sampling_params(&req.model);

        Self {
            model: req.model.clone(),
            max_tokens: req.params.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            system,
            messages,
            temperature: req.params.temperature.filter(|_| sampling),
            top_p: req.params.top_p.filter(|_| sampling),
            top_k: None,
            stop_sequences: req.params.stop.clone(),
            stream: if req.stream { Some(true) } else { None },
            tools,
            tool_choice,
            thinking: req.params.thinking.clone(),
            output_config: anthropic_output_config(&req.params),
        }
    }
}

/// The `output_config` to send Anthropic: the caller's own, with `effort`
/// set from the request's reasoning effort when it has one
fn anthropic_output_config(params: &CompletionParams) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut config = params.output_config.clone().unwrap_or_default();
    if let Some(effort) = params.reasoning_effort.as_deref() {
        config.insert(
            "effort".to_owned(),
            serde_json::Value::String(anthropic_effort(effort).to_owned()),
        );
    }
    (!config.is_empty()).then_some(config)
}

/// An effort level as Anthropic names it
///
/// `OpenAI`'s levels below `low` (`none`, `minimal`) have no Anthropic
/// equivalent, so they map to Anthropic's lowest (`low`); every other level
/// passes through unchanged
fn anthropic_effort(effort: &str) -> &str {
    match effort {
        "none" | "minimal" => "low",
        other => other,
    }
}

/// Append an internal message to the Anthropic message list
///
/// Anthropic expects every result for one assistant turn's tool calls in the
/// single user message that follows it, so a run of tool messages becomes
/// one user message with a `tool_result` block per result. A user message
/// right after the run joins it as trailing blocks, the shape Anthropic
/// requires for text sent alongside tool results
fn push_anthropic_message(messages: &mut Vec<AnthropicMessage>, msg: &Message) {
    match (&msg.role, &msg.tool_call_id) {
        (Role::Tool, Some(tool_call_id)) => {
            let block = AnthropicContentBlock::ToolResult {
                tool_use_id: tool_call_id.clone(),
                content: Some(match &msg.content {
                    Content::Text(text) => AnthropicContent::Text(text.clone()),
                    Content::Parts(parts) => {
                        AnthropicContent::Blocks(parts.iter().map(internal_part_to_anthropic).collect())
                    }
                }),
                is_error: msg.is_error.then_some(true),
            };
            if let Some(blocks) = open_tool_results(messages) {
                blocks.push(block);
            } else {
                messages.push(AnthropicMessage {
                    role: "user".to_owned(),
                    content: AnthropicContent::Blocks(vec![block]),
                });
            }
        }
        (Role::User, _) if msg.tool_calls.is_none() => {
            if let Some(blocks) = open_tool_results(messages) {
                match &msg.content {
                    Content::Text(text) if text.is_empty() => {}
                    Content::Text(text) => blocks.push(AnthropicContentBlock::Text { text: text.clone() }),
                    Content::Parts(parts) => blocks.extend(parts.iter().map(internal_part_to_anthropic)),
                }
            } else {
                messages.push(internal_message_to_anthropic(msg));
            }
        }
        _ => messages.push(internal_message_to_anthropic(msg)),
    }
}

/// The blocks of the last message when it is a user message ending in a
/// `tool_result`, so further results (and their accompanying text) can join
/// it
fn open_tool_results(messages: &mut [AnthropicMessage]) -> Option<&mut Vec<AnthropicContentBlock>> {
    let last = messages.last_mut()?;
    if last.role != "user" {
        return None;
    }
    match &mut last.content {
        AnthropicContent::Blocks(blocks) if matches!(blocks.last(), Some(AnthropicContentBlock::ToolResult { .. })) => {
            Some(blocks)
        }
        _ => None,
    }
}

/// Convert an internal content part to an Anthropic content block
fn internal_part_to_anthropic(part: &ContentPart) -> AnthropicContentBlock {
    match part {
        ContentPart::Text { text } => AnthropicContentBlock::Text { text: text.clone() },
        ContentPart::Image { url, .. } => {
            // Parse data URI or use URL directly
            if let Some(rest) = url.strip_prefix("data:")
                && let Some((mime_and_encoding, data)) = rest.split_once(',')
            {
                let media_type = mime_and_encoding.strip_suffix(";base64").unwrap_or(mime_and_encoding);
                AnthropicContentBlock::Image {
                    source: AnthropicImageSource {
                        source_type: "base64".to_owned(),
                        media_type: Some(media_type.to_owned()),
                        data: data.to_owned(),
                    },
                }
            } else {
                AnthropicContentBlock::Image {
                    source: AnthropicImageSource {
                        source_type: "url".to_owned(),
                        media_type: None,
                        data: url.clone(),
                    },
                }
            }
        }
    }
}

/// Convert an internal message to Anthropic wire format
fn internal_message_to_anthropic(msg: &Message) -> AnthropicMessage {
    let role = match msg.role {
        Role::Assistant => "assistant",
        Role::Tool | Role::User | Role::System => "user",
    };

    // Handle assistant messages with tool calls
    if let Some(tool_calls) = &msg.tool_calls {
        let mut blocks: Vec<AnthropicContentBlock> = Vec::new();

        let text = msg.content.as_text();
        if !text.is_empty() {
            blocks.push(AnthropicContentBlock::Text { text });
        }

        for tc in tool_calls {
            let input = serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| serde_json::json!({}));
            blocks.push(AnthropicContentBlock::ToolUse {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                input,
            });
        }

        return AnthropicMessage {
            role: role.to_owned(),
            content: AnthropicContent::Blocks(blocks),
        };
    }

    // Handle regular content
    let content = match &msg.content {
        Content::Text(text) => AnthropicContent::Text(text.clone()),
        Content::Parts(parts) => AnthropicContent::Blocks(parts.iter().map(internal_part_to_anthropic).collect()),
    };

    AnthropicMessage {
        role: role.to_owned(),
        content,
    }
}

/// Convert internal tool choice to Anthropic wire format
///
/// When the model rejects a forced choice, `required` and a named function
/// degrade to `auto`
fn internal_tool_choice_to_anthropic(choice: &ToolChoice, forced_allowed: bool) -> AnthropicToolChoice {
    let simple = |choice_type: &str| AnthropicToolChoice {
        choice_type: choice_type.to_owned(),
        name: None,
    };
    match choice {
        ToolChoice::Mode(ToolChoiceMode::None) => simple("none"),
        ToolChoice::Mode(ToolChoiceMode::Required) if forced_allowed => simple("any"),
        ToolChoice::Function(func) if forced_allowed => AnthropicToolChoice {
            choice_type: "tool".to_owned(),
            name: Some(func.function.name.clone()),
        },
        ToolChoice::Mode(ToolChoiceMode::Auto | ToolChoiceMode::Required) | ToolChoice::Function(_) => simple("auto"),
    }
}

/// Map an Anthropic stop reason to the internal finish reason
fn finish_reason(stop_reason: &str) -> Option<FinishReason> {
    match stop_reason {
        "end_turn" | "stop" | "stop_sequence" => Some(FinishReason::Stop),
        "max_tokens" | "model_context_window_exceeded" => Some(FinishReason::Length),
        "tool_use" => Some(FinishReason::ToolCalls),
        "refusal" => Some(FinishReason::ContentFilter),
        _ => None,
    }
}

// -- Response conversion: Anthropic -> internal --

impl From<AnthropicResponse> for CompletionResponse {
    fn from(resp: AnthropicResponse) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let mut text_content = String::new();
        let mut tool_calls = Vec::new();

        for block in &resp.content {
            match block {
                AnthropicResponseBlock::Text { text } => {
                    text_content.push_str(text);
                }
                AnthropicResponseBlock::ToolUse { id, name, input } => {
                    let arguments = serde_json::to_string(input).unwrap_or_else(|_| "{}".to_owned());
                    tool_calls.push(ToolCall {
                        id: id.clone(),
                        function: FunctionCall {
                            name: name.clone(),
                            arguments,
                        },
                    });
                }
                AnthropicResponseBlock::Unknown => {}
            }
        }

        let finish_reason = resp.stop_reason.as_deref().and_then(finish_reason);

        let message = if tool_calls.is_empty() {
            ChoiceMessage {
                role: "assistant".to_owned(),
                content: Some(text_content),
                tool_calls: None,
            }
        } else {
            ChoiceMessage {
                role: "assistant".to_owned(),
                content: if text_content.is_empty() {
                    None
                } else {
                    Some(text_content)
                },
                tool_calls: Some(tool_calls),
            }
        };

        Self {
            id: resp.id,
            object: "chat.completion".to_owned(),
            created: now,
            model: resp.model,
            choices: vec![Choice {
                index: 0,
                message,
                finish_reason,
            }],
            usage: Some(resp.usage.to_usage(resp.usage.input_tokens)),
        }
    }
}

// -- Outbound: internal response -> Anthropic wire format --

impl From<CompletionResponse> for AnthropicResponse {
    fn from(resp: CompletionResponse) -> Self {
        let choice = resp.choices.into_iter().next();

        let mut content = Vec::new();
        if let Some(ref c) = choice {
            if let Some(text) = &c.message.content {
                content.push(AnthropicResponseBlock::Text { text: text.clone() });
            }
            if let Some(tool_calls) = &c.message.tool_calls {
                for tc in tool_calls {
                    let input = serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| serde_json::json!({}));
                    content.push(AnthropicResponseBlock::ToolUse {
                        id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        input,
                    });
                }
            }
        }

        let stop_reason = choice
            .as_ref()
            .and_then(|c| c.finish_reason.as_ref())
            .map(|fr| match fr {
                // Anthropic has no content_filter reason; map both to end_turn
                FinishReason::Stop | FinishReason::ContentFilter => "end_turn".to_owned(),
                FinishReason::Length => "max_tokens".to_owned(),
                FinishReason::ToolCalls => "tool_use".to_owned(),
            });

        let usage = resp.usage.unwrap_or_default();

        Self {
            id: resp.id,
            response_type: "message".to_owned(),
            role: "assistant".to_owned(),
            content,
            model: resp.model,
            stop_reason,
            stop_sequence: None,
            usage: AnthropicUsage {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
                synapse_cost: usage.cost,
                ..AnthropicUsage::default()
            },
        }
    }
}

// -- Stream conversion --

/// State tracker for converting Anthropic stream events
#[derive(Debug, Default)]
pub struct AnthropicStreamState {
    /// Current content block index being streamed
    current_block_index: u32,
    /// Current tool call info (id, name) for `tool_use` blocks
    current_tool: Option<(String, String)>,
    /// Whether we've started accumulating tool input JSON
    tool_json_started: bool,
    /// Sequential 0-based index of the tool call currently being streamed
    ///
    /// Anthropic's content block index is shared across all block types (text,
    /// `tool_use`, …), so it cannot be used as the tool-call index. A tool use
    /// that follows a text block would have `content_block` index 1+, which creates
    /// phantom entries in consumers that index by this value.
    current_tool_call_index: u32,
    /// Counter used to assign the next tool call its sequential index
    next_tool_call_index: u32,
    /// Input tokens reported by `message_start`, used when the final
    /// `message_delta` usage reports output tokens only
    input_tokens: u32,
    /// Cache and tool use reported by `message_start`, billed with the final
    /// usage
    start_usage: AnthropicUsage,
}

impl AnthropicStreamState {
    /// Create a new stream state tracker
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse one SSE `data` payload and convert it to internal stream events
    ///
    /// Returns every converted event: a `message_delta` carries both the stop
    /// reason and the usage that billing meters, so keeping only the first
    /// event drops usage. Unparseable payloads are skipped
    pub fn convert_sse_data(&mut self, data: &str) -> Vec<StreamEvent> {
        let data = data.trim();
        if data.is_empty() {
            return Vec::new();
        }
        match serde_json::from_str::<AnthropicStreamEvent>(data) {
            Ok(event) => self.convert_event(&event),
            Err(e) => {
                tracing::debug!(error = %e, "skipping unparseable Anthropic SSE event");
                Vec::new()
            }
        }
    }

    /// Convert an Anthropic stream event to internal stream events
    #[allow(clippy::too_many_lines)]
    pub fn convert_event(&mut self, event: &AnthropicStreamEvent) -> Vec<StreamEvent> {
        match event {
            AnthropicStreamEvent::MessageStart { message } => match &message.usage {
                // Emitted now so a stream cut off before `message_delta` is
                // still billed for the prompt Anthropic already charged
                Some(usage) => {
                    self.input_tokens = usage.input_tokens;
                    self.start_usage = usage.clone();
                    vec![StreamEvent::PromptTokens(usage.input_tokens)]
                }
                None => Vec::new(),
            },

            AnthropicStreamEvent::Ping | AnthropicStreamEvent::Unknown => Vec::new(),

            AnthropicStreamEvent::ContentBlockStart { index, content_block } => {
                self.current_block_index = *index;
                match content_block {
                    AnthropicStreamContentBlock::Text { .. } | AnthropicStreamContentBlock::Unknown => Vec::new(),
                    AnthropicStreamContentBlock::ToolUse { id, name, .. } => {
                        self.current_tool = Some((id.clone(), name.clone()));
                        self.current_tool_call_index = self.next_tool_call_index;
                        self.next_tool_call_index += 1;
                        self.tool_json_started = false;
                        vec![StreamEvent::Delta(StreamDelta {
                            index: 0,
                            content: None,
                            tool_call: Some(StreamToolCall {
                                index: self.current_tool_call_index,
                                id: Some(id.clone()),
                                function: Some(StreamFunctionCall {
                                    name: Some(name.clone()),
                                    arguments: None,
                                }),
                            }),
                            finish_reason: None,
                        })]
                    }
                }
            }

            AnthropicStreamEvent::ContentBlockDelta { delta, .. } => match delta {
                AnthropicStreamDelta::TextDelta { text } => {
                    vec![StreamEvent::Delta(StreamDelta {
                        index: 0,
                        content: Some(text.clone()),
                        tool_call: None,
                        finish_reason: None,
                    })]
                }
                AnthropicStreamDelta::InputJsonDelta { partial_json } => {
                    self.tool_json_started = true;
                    vec![StreamEvent::Delta(StreamDelta {
                        index: 0,
                        content: None,
                        tool_call: Some(StreamToolCall {
                            index: self.current_tool_call_index,
                            id: None,
                            function: Some(StreamFunctionCall {
                                name: None,
                                arguments: Some(partial_json.clone()),
                            }),
                        }),
                        finish_reason: None,
                    })]
                }
                AnthropicStreamDelta::Unknown => Vec::new(),
            },

            AnthropicStreamEvent::ContentBlockStop { .. } => {
                self.current_tool = None;
                self.tool_json_started = false;
                Vec::new()
            }

            AnthropicStreamEvent::MessageDelta { delta, usage } => {
                let mut events = Vec::new();

                let finish_reason = delta.stop_reason.as_deref().and_then(finish_reason);

                if finish_reason.is_some() {
                    events.push(StreamEvent::Delta(StreamDelta {
                        index: 0,
                        content: None,
                        tool_call: None,
                        finish_reason,
                    }));
                }

                if let Some(usage) = usage {
                    let input_tokens = usage.input_tokens.max(self.input_tokens);
                    // The final usage repeats what it reports and leaves out the
                    // rest, which `message_start` reported
                    let merged = AnthropicUsage {
                        input_tokens,
                        output_tokens: usage.output_tokens,
                        cache_creation_input_tokens: usage
                            .cache_creation_input_tokens
                            .or(self.start_usage.cache_creation_input_tokens),
                        cache_read_input_tokens: usage
                            .cache_read_input_tokens
                            .or(self.start_usage.cache_read_input_tokens),
                        cache_creation: usage
                            .cache_creation
                            .clone()
                            .or_else(|| self.start_usage.cache_creation.clone()),
                        server_tool_use: usage
                            .server_tool_use
                            .clone()
                            .or_else(|| self.start_usage.server_tool_use.clone()),
                        synapse_cost: None,
                    };
                    events.push(StreamEvent::Usage(merged.to_usage(input_tokens)));
                }

                events
            }

            AnthropicStreamEvent::MessageStop => {
                vec![StreamEvent::Done]
            }
        }
    }
}

/// Build Anthropic stream events from internal stream events (for Anthropic-compatible output)
pub fn internal_to_anthropic_stream_events(
    event: &StreamEvent,
    _model: &str,
    _response_id: &str,
) -> Vec<AnthropicStreamEvent> {
    match event {
        StreamEvent::Delta(delta) => {
            let mut events = Vec::new();

            if let Some(content) = &delta.content {
                events.push(AnthropicStreamEvent::ContentBlockDelta {
                    index: 0,
                    delta: AnthropicStreamDelta::TextDelta { text: content.clone() },
                });
            }

            if let Some(tc) = &delta.tool_call
                && let Some(func) = &tc.function
                && let Some(args) = &func.arguments
            {
                events.push(AnthropicStreamEvent::ContentBlockDelta {
                    index: tc.index,
                    delta: AnthropicStreamDelta::InputJsonDelta {
                        partial_json: args.clone(),
                    },
                });
            }

            if let Some(finish_reason) = &delta.finish_reason {
                let stop_reason = match finish_reason {
                    FinishReason::Stop | FinishReason::ContentFilter => "end_turn",
                    FinishReason::Length => "max_tokens",
                    FinishReason::ToolCalls => "tool_use",
                };

                events.push(AnthropicStreamEvent::MessageDelta {
                    delta: AnthropicMessageDelta {
                        stop_reason: Some(stop_reason.to_owned()),
                        stop_sequence: None,
                    },
                    usage: None,
                });
            }

            events
        }
        StreamEvent::Usage(usage) => {
            vec![AnthropicStreamEvent::MessageDelta {
                delta: AnthropicMessageDelta {
                    stop_reason: None,
                    stop_sequence: None,
                },
                usage: Some(AnthropicUsage {
                    input_tokens: usage.prompt_tokens,
                    output_tokens: usage.completion_tokens,
                    synapse_cost: usage.cost,
                    ..AnthropicUsage::default()
                }),
            }]
        }
        StreamEvent::Done => {
            vec![AnthropicStreamEvent::MessageStop]
        }
        StreamEvent::PromptTokens(_) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn request(model: &str, extra: &serde_json::Value) -> CompletionRequest {
        let mut body = json!({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "top_p": 0.9,
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let mut req: CompletionRequest = serde_json::from_value(json!({
            "model": body["model"],
            "messages": body["messages"],
            "tools": body["tools"],
            "tool_choice": body.get("tool_choice").cloned(),
        }))
        .unwrap();
        req.params.temperature = body["temperature"].as_f64();
        req.params.top_p = body["top_p"].as_f64();
        req
    }

    fn wire(model: &str, extra: &serde_json::Value) -> AnthropicRequest {
        (&request(model, extra)).into()
    }

    #[test]
    fn sampling_params_are_dropped_for_models_that_reject_them() {
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-fable-5-2",
        ] {
            let req = wire(model, &json!({}));
            assert_eq!(req.temperature, None, "{model} kept temperature");
            assert_eq!(req.top_p, None, "{model} kept top_p");
        }
    }

    #[test]
    fn sampling_params_are_kept_for_models_that_accept_them() {
        for model in [
            "claude-sonnet-4-6",
            "claude-opus-4-6",
            "claude-haiku-4-5",
            "claude-sonnet-4-5-20250929",
            "claude-3-5-haiku-20241022",
            "some-anthropic-compatible-model",
        ] {
            let req = wire(model, &json!({}));
            assert_eq!(req.temperature, Some(0.7), "{model} dropped temperature");
            assert_eq!(req.top_p, Some(0.9), "{model} dropped top_p");
        }
    }

    fn tool_choice_type(model: &str, choice: &serde_json::Value) -> String {
        wire(model, &json!({ "tool_choice": choice }))
            .tool_choice
            .unwrap()
            .choice_type
    }

    #[test]
    fn forced_tool_choice_becomes_auto_where_it_is_rejected() {
        let named = json!({"type": "function", "function": {"name": "lookup"}});
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5-2",
            "claude-fable-5-1",
        ] {
            assert_eq!(tool_choice_type(model, &json!("required")), "auto", "{model}");
            let req = wire(model, &json!({ "tool_choice": named }));
            let choice = req.tool_choice.unwrap();
            assert_eq!(choice.choice_type, "auto", "{model}");
            assert_eq!(choice.name, None, "{model}");
        }
    }

    #[test]
    fn forced_tool_choice_is_kept_where_it_is_accepted() {
        for model in [
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-haiku-5-5",
            "claude-sonnet-4-6",
        ] {
            assert_eq!(tool_choice_type(model, &json!("required")), "any", "{model}");
        }
    }

    #[test]
    fn tool_choice_none_maps_to_none() {
        assert_eq!(tool_choice_type("claude-opus-5-5", &json!("none")), "none");
    }

    #[test]
    fn response_with_thinking_blocks_parses_and_keeps_text() {
        let resp: AnthropicResponse = serde_json::from_value(json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "redacted_thinking", "data": "abc"},
                {"type": "text", "text": "answer"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 20, "cache_read_input_tokens": 0}
        }))
        .unwrap();
        let out: CompletionResponse = resp.into();
        assert_eq!(out.choices[0].message.content.as_deref(), Some("answer"));
        assert_eq!(out.usage.unwrap().completion_tokens, 20);
    }

    #[test]
    fn refusal_maps_to_content_filter() {
        let resp: AnthropicResponse = serde_json::from_value(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [], "stop_reason": "refusal",
            "usage": {"input_tokens": 1, "output_tokens": 0}
        }))
        .unwrap();
        let out: CompletionResponse = resp.into();
        assert_eq!(out.choices[0].finish_reason, Some(FinishReason::ContentFilter));
    }

    fn sse(state: &mut AnthropicStreamState, events: &[serde_json::Value]) -> Vec<StreamEvent> {
        events
            .iter()
            .flat_map(|e| state.convert_sse_data(&e.to_string()))
            .collect()
    }

    fn usage_of(events: &[StreamEvent]) -> Vec<(u32, u32)> {
        events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::Usage(u) => Some((u.prompt_tokens, u.completion_tokens)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_translated_response_carries_its_cache_tokens() {
        let resp: AnthropicResponse = serde_json::from_value(serde_json::json!({
            "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 20, "cache_creation_input_tokens": 300,
                "cache_read_input_tokens": 4000, "cache_creation": {"ephemeral_1h_input_tokens": 100},
                "server_tool_use": {"web_search_requests": 2}}
        }))
        .unwrap();
        let usage = CompletionResponse::from(resp).usage.unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.cache_write_tokens,
                usage.cache_write_1h_tokens,
                usage.cache_read_tokens,
                usage.web_search_requests,
                usage.total_tokens
            ),
            (10, 300, 100, 4000, 2, 4330)
        );
    }

    #[test]
    fn a_translated_stream_bills_the_cache_tokens_from_message_start() {
        let mut state = AnthropicStreamState::new();
        let events = sse(
            &mut state,
            &[
                serde_json::json!({"type": "message_start", "message": {"id": "m", "type": "message",
                    "role": "assistant", "model": "claude-opus-5-5",
                    "usage": {"input_tokens": 100, "cache_creation_input_tokens": 7,
                        "cache_read_input_tokens": 90, "output_tokens": 1}}}),
                serde_json::json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 42}}),
            ],
        );
        let usage = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::Usage(u) => Some(u.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cache_write_tokens,
                usage.cache_read_tokens
            ),
            (100, 42, 7, 90)
        );
    }

    #[test]
    fn stream_reports_usage_alongside_the_stop_reason() {
        let mut state = AnthropicStreamState::new();
        let events = sse(
            &mut state,
            &[
                json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant",
                    "model": "claude-opus-5-5", "usage": {"input_tokens": 100, "output_tokens": 1}}}),
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
                json!({"type": "content_block_stop", "index": 0}),
                json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 42}}),
                json!({"type": "message_stop"}),
            ],
        );
        // Output-only delta usage falls back to the input count from message_start
        assert_eq!(usage_of(&events), vec![(100, 42)]);
        assert!(events.iter().any(|e| matches!(e,
            StreamEvent::Delta(d) if d.finish_reason == Some(FinishReason::Stop))));
        assert!(matches!(events.last(), Some(StreamEvent::Done)));
    }

    #[test]
    fn stream_reports_prompt_tokens_at_message_start() {
        // A stream cut off before message_delta is still billed for its prompt
        let mut state = AnthropicStreamState::new();
        let events = sse(
            &mut state,
            &[
                json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant",
                    "model": "claude-opus-5-5", "usage": {"input_tokens": 100, "output_tokens": 1}}}),
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ],
        );
        assert!(matches!(events.first(), Some(StreamEvent::PromptTokens(100))));
        assert!(usage_of(&events).is_empty());
    }

    #[test]
    fn stream_skips_thinking_blocks_and_keeps_tool_indexes() {
        let mut state = AnthropicStreamState::new();
        let events = sse(
            &mut state,
            &[
                json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant",
                    "model": "claude-opus-5-5", "usage": {"input_tokens": 5, "output_tokens": 1}}}),
                json!({"type": "content_block_start", "index": 0,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                json!({"type": "content_block_delta", "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
                json!({"type": "content_block_delta", "index": 0,
                    "delta": {"type": "signature_delta", "signature": "s"}}),
                json!({"type": "content_block_stop", "index": 0}),
                json!({"type": "content_block_start", "index": 1,
                    "content_block": {"type": "tool_use", "id": "t1", "name": "lookup", "input": {}}}),
                json!({"type": "content_block_delta", "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": "{}"}}),
                json!({"type": "content_block_stop", "index": 1}),
                json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                    "usage": {"input_tokens": 5, "output_tokens": 30}}),
                json!({"type": "message_stop"}),
            ],
        );
        let tool_indexes: Vec<u32> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::Delta(d) => d.tool_call.as_ref().map(|t| t.index),
                _ => None,
            })
            .collect();
        assert_eq!(tool_indexes, vec![0, 0]);
        assert!(!events.iter().any(|e| matches!(e,
            StreamEvent::Delta(d) if d.content.as_deref() == Some("hmm"))));
        assert_eq!(usage_of(&events), vec![(5, 30)]);
    }

    #[test]
    fn stream_ignores_unparseable_and_unknown_events() {
        let mut state = AnthropicStreamState::new();
        assert!(state.convert_sse_data("not json").is_empty());
        assert!(
            state
                .convert_sse_data(&json!({"type": "some_future_event"}).to_string())
                .is_empty()
        );
    }

    /// A client's Anthropic request, through the internal form, to the wire
    /// request sent to an Anthropic upstream
    fn anthropic_round_trip(body: &serde_json::Value) -> serde_json::Value {
        let inbound: AnthropicRequest = serde_json::from_value(body.clone()).unwrap();
        let internal: CompletionRequest = inbound.into();
        serde_json::to_value(AnthropicRequest::from(&internal)).unwrap()
    }

    #[test]
    fn thinking_and_output_config_pass_through_to_anthropic() {
        let sent = anthropic_round_trip(&json!({
            "model": "claude-opus-5-5",
            "max_tokens": 4000,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "xhigh", "format": {"type": "json_schema", "schema": {"type": "object"}}},
        }));

        assert_eq!(sent["thinking"], json!({"type": "adaptive", "display": "summarized"}));
        assert_eq!(sent["output_config"]["effort"], "xhigh");
        assert_eq!(sent["output_config"]["format"]["type"], "json_schema");
    }

    #[test]
    fn a_request_without_thinking_or_effort_sends_neither() {
        let sent = anthropic_round_trip(&json!({
            "model": "claude-opus-5-5",
            "max_tokens": 4000,
            "messages": [{"role": "user", "content": "hi"}],
        }));

        assert!(sent.get("thinking").is_none());
        assert!(sent.get("output_config").is_none());
    }

    #[test]
    fn openai_reasoning_effort_reaches_anthropic_as_output_config_effort() {
        let inbound: crate::protocol::openai::OpenAiRequest = serde_json::from_value(json!({
            "model": "claude-opus-5-5",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
        }))
        .unwrap();
        let internal: CompletionRequest = inbound.into();

        let sent = serde_json::to_value(AnthropicRequest::from(&internal)).unwrap();

        assert_eq!(sent["output_config"], json!({"effort": "high"}));
    }

    #[test]
    fn efforts_below_low_map_to_anthropics_lowest() {
        for effort in ["none", "minimal"] {
            assert_eq!(anthropic_effort(effort), "low");
        }
        for effort in ["low", "medium", "high", "xhigh", "max"] {
            assert_eq!(anthropic_effort(effort), effort);
        }
    }

    /// The assistant turn of a parallel tool call, plus the user turn that
    /// answers it with `results`
    fn parallel_tool_turns(results: &serde_json::Value) -> serde_json::Value {
        json!({
            "model": "claude-opus-5-5",
            "max_tokens": 4000,
            "messages": [
                {"role": "user", "content": "inspect the repo"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Reading three files"},
                    {"type": "tool_use", "id": "toolu_a", "name": "read_file", "input": {"path": "a.rs"}},
                    {"type": "tool_use", "id": "toolu_b", "name": "read_file", "input": {"path": "b.rs"}},
                    {"type": "tool_use", "id": "toolu_c", "name": "read_file", "input": {"path": "c.rs"}},
                ]},
                {"role": "user", "content": results},
            ],
        })
    }

    #[test]
    fn parallel_tool_results_round_trip_intact() {
        let results = json!([
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": "fn a() {}"},
            {"type": "tool_result", "tool_use_id": "toolu_b", "content": "no such file", "is_error": true},
            {"type": "tool_result", "tool_use_id": "toolu_c", "content": "fn c() {}"},
        ]);

        let sent = anthropic_round_trip(&parallel_tool_turns(&results));

        assert_eq!(sent["messages"].as_array().unwrap().len(), 3);
        assert_eq!(sent["messages"][2], json!({"role": "user", "content": results}));
    }

    #[test]
    fn parallel_tool_results_become_one_internal_tool_message_each() {
        let inbound: AnthropicRequest = serde_json::from_value(parallel_tool_turns(&json!([
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": "fn a() {}"},
            {"type": "tool_result", "tool_use_id": "toolu_b", "content": "no such file", "is_error": true},
        ])))
        .unwrap();
        let internal = serde_json::to_value(CompletionRequest::from(inbound)).unwrap();

        let messages = internal["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(
            messages[2],
            json!({"role": "tool", "content": "fn a() {}", "tool_call_id": "toolu_a"})
        );
        assert_eq!(
            messages[3],
            json!({"role": "tool", "content": "no such file", "tool_call_id": "toolu_b", "is_error": true})
        );
    }

    #[test]
    fn tool_result_content_accepts_a_block_array() {
        let results = json!([
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": [
                {"type": "text", "text": "line one\n"},
                {"type": "text", "text": "line two"},
            ]},
            {"type": "tool_result", "tool_use_id": "toolu_b", "content": [
                {"type": "text", "text": "screenshot"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
            ]},
            {"type": "tool_result", "tool_use_id": "toolu_c", "content": "plain"},
        ]);
        let body = parallel_tool_turns(&results);

        let inbound: AnthropicRequest = serde_json::from_value(body.clone()).unwrap();
        let internal = CompletionRequest::from(inbound);
        assert_eq!(internal.messages[2].content.as_text(), "line one\nline two");
        assert_eq!(internal.messages[3].content.as_text(), "screenshot");

        let sent = anthropic_round_trip(&body);
        assert_eq!(sent["messages"][2], json!({"role": "user", "content": results}));
    }

    #[test]
    fn text_alongside_tool_results_is_kept() {
        let results = json!([
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": "fn a() {}"},
            {"type": "tool_result", "tool_use_id": "toolu_b", "content": "fn b() {}"},
            {"type": "text", "text": "Now fix the bug in b.rs"},
        ]);
        let body = parallel_tool_turns(&results);

        let inbound: AnthropicRequest = serde_json::from_value(body.clone()).unwrap();
        let internal = serde_json::to_value(CompletionRequest::from(inbound)).unwrap();
        let messages = internal["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[2]["tool_call_id"], "toolu_a");
        assert_eq!(messages[3]["tool_call_id"], "toolu_b");
        assert_eq!(
            messages[4],
            json!({"role": "user", "content": "Now fix the bug in b.rs"})
        );

        let sent = anthropic_round_trip(&body);
        assert_eq!(sent["messages"].as_array().unwrap().len(), 3);
        assert_eq!(sent["messages"][2], json!({"role": "user", "content": results}));
    }

    #[test]
    fn consecutive_internal_tool_messages_merge_into_one_anthropic_user_message() {
        let inbound: crate::protocol::openai::OpenAiRequest = serde_json::from_value(json!({
            "model": "claude-opus-5-5",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "inspect the repo"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}},
                ]},
                {"role": "tool", "tool_call_id": "call_a", "content": "fn a() {}"},
                {"role": "tool", "tool_call_id": "call_b", "content": "fn b() {}"},
                {"role": "user", "content": "thanks"},
                {"role": "assistant", "content": "done"},
            ],
        }))
        .unwrap();
        let internal: CompletionRequest = inbound.into();

        let sent = serde_json::to_value(AnthropicRequest::from(&internal)).unwrap();

        let messages = sent["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(
            messages[2],
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_a", "content": "fn a() {}"},
                {"type": "tool_result", "tool_use_id": "call_b", "content": "fn b() {}"},
                {"type": "text", "text": "thanks"},
            ]})
        );
        assert_eq!(messages[3], json!({"role": "assistant", "content": "done"}));
    }

    #[test]
    fn separate_tool_turns_stay_separate() {
        let body = json!({
            "model": "claude-opus-5-5",
            "max_tokens": 4000,
            "messages": [
                {"role": "user", "content": "inspect the repo"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_a", "name": "read_file", "input": {"path": "a.rs"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_a", "content": "fn a() {}"},
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_b", "name": "read_file", "input": {"path": "b.rs"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_b", "content": "fn b() {}"},
                ]},
            ],
        });

        let sent = anthropic_round_trip(&body);

        assert_eq!(sent["messages"], body["messages"]);
    }
}
