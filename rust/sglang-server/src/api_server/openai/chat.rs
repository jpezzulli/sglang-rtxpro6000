//! OpenAI Chat Completions endpoint and chat-template preparation.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::post,
};
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_parsers::{ToolChoice as DynamoToolChoice, ToolDefinition};
use dynamo_protocols::types::{
    ChatChoice, ChatChoiceLogprobs, ChatChoiceStream, ChatCompletionMessageContent,
    ChatCompletionRequestMessage, ChatCompletionResponseMessage, ChatCompletionTokenLogprob,
    ChatCompletionToolChoiceOption, CreateChatCompletionRequest, CreateChatCompletionResponse,
    CreateChatCompletionStreamResponse, FinishReason as OpenAIFinishReason, ReasoningEffort,
    ResponseFormat, Role, ServiceTier as ChatServiceTier, Stop, TopLogprobs,
};
use dynamo_renderer::{OAIChatLikeRequest, PromptInput, TextInput};
use futures::StreamExt;
use minijinja::Value as JinjaValue;
use serde_json::{Map, Value};
use sglang_mm::driver::MAX_ITEMS_PER_REQUEST;
use std::sync::OnceLock;
use tokio::sync::{mpsc, oneshot};

use super::super::guard::AbortGuard;
use super::completions::completion_usage;
use super::reasoning::{QWEN3_PROMPT_OPENED, ReasoningStreamSplitter, split_reasoning_unary};
use super::tools::{
    apply_tool_constraint, chat_delta, chat_finish_reason, dynamo_parser_name, dynamo_tool_choice,
    parse_chat_tool_calls,
};
use super::{
    AppState, ChatFormatter, add_sglang_usage_reasoning, collect_output, contains_media,
    error_payload, indexed_decode_stream, openai_error, submit_generation, unix_seconds_u32,
};
use crate::message::config::{DefaultSamplingParams, ServerArgs};
use crate::message::ids::Rid;
use crate::message::request::{GenerateRequest, HeapBytes, MmData, check_broadcast_budget};
use crate::message::response::{ChunkExtras, ResponseItem};
use crate::message::sampling::SamplingParams;
use crate::message::types::OneOrMany;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new().route("/v1/chat/completions", post(chat_completions))
}

/// Take one of the chat body's non-OpenAI boolean flags out of it
/// (`return_token_ids`, `return_prompt_token_ids`): absent is false, as in Python's
/// `protocol.py`, and anything Pydantic's lax bool coercion would reject — `null`,
/// `2`, `"maybe"`, a padded string — is invalid, which the caller 400s, the same
/// answer this route gives for a non-integer `top_k`. Taken, not just read, so the
/// typed parse below never sees a field its request type does not have.
fn take_body_flag(body: &mut Value, name: &str) -> Option<bool> {
    let value = match body.as_object_mut().and_then(|fields| fields.remove(name)) {
        None => return Some(false),
        Some(value) => value,
    };
    match &value {
        // Pydantic rejects `null` for a bool field.
        Value::Null => None,
        // `pydantic_bool` trims; Pydantic does not, so `" true"` stays invalid.
        Value::String(text) if text.trim() != text.as_str() => None,
        _ => pydantic_bool(&value),
    }
}

/// Python `_convert_to_internal_request`: the token-id echo is unary-only, so a
/// stream that asks for either flag is rejected — with Python's own message —
/// before anything is submitted.
fn token_ids_stream_rejection(
    stream: bool,
    return_token_ids: bool,
    return_prompt_token_ids: bool,
) -> Option<String> {
    if !stream {
        return None;
    }
    if return_prompt_token_ids {
        let message = "return_prompt_token_ids is not supported with streaming. Please set \
                       stream=false when using return_prompt_token_ids=true.";
        return Some(message.to_string());
    }
    if return_token_ids {
        let message = "return_token_ids is not supported with streaming on /v1/chat/completions. \
                       Please set stream=false when using return_token_ids=true.";
        return Some(message.to_string());
    }
    None
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    // Parse from the raw JSON so the request's `chat_template_kwargs` survive:
    // the Dynamo request type has no such field and would silently drop it.
    let mut body = match body {
        Ok(Json(body)) => body,
        Err(rejection) => {
            return openai_error(StatusCode::BAD_REQUEST, rejection.body_text(), false);
        }
    };
    let mut request_template_kwargs = match body
        .as_object_mut()
        .and_then(|fields| fields.remove("chat_template_kwargs"))
    {
        None | Some(Value::Null) => None,
        Some(Value::Object(kwargs)) => Some(kwargs),
        // Python pydantic rejects a non-dict `chat_template_kwargs`.
        Some(_) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "chat_template_kwargs must be a JSON object",
                false,
            );
        }
    };
    // The Anthropic-style `reasoning` dict rewrites the top-level effort,
    // fine-grained numeric efforts lift into the template kwargs, and the
    // toggles arm before the typed parse (`protocol.normalize_reasoning_inputs`
    // + `ReasoningEffortType`) — a nested `"none"` must beat a sibling
    // `"xhigh"`, and a `[0, 0.99]` float must reach the template instead of
    // dying on the Dynamo enum. Unknown to the Dynamo request type.
    if let Some(fields) = body.as_object_mut() {
        if let Err(message) = apply_reasoning_overrides(fields, &mut request_template_kwargs) {
            return openai_error(StatusCode::BAD_REQUEST, message, false);
        }
    }
    // The raw `tools` array is the template's `Tool.model_dump()` source
    // (`defer_loading` never reaches the typed value); the typed list stays
    // intact for sampling/validation.
    let raw_tools = body.get("tools").cloned();
    // `top_k` is an SRT extension the Dynamo request type also drops; the
    // sampling chain below needs it (`get_param("top_k")` in Python
    // `to_sampling_params`). Integers and numeric strings accept, as
    // pydantic's lax `Optional[int]` does; anything else (incl. booleans)
    // rejects.
    let request_top_k = match body.get("top_k").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => {
            let parsed = value.as_i64().or_else(|| {
                value
                    .as_str()
                    .and_then(|text| text.trim().parse::<i64>().ok())
            });
            match parsed {
                Some(top_k) => Some(top_k),
                None => {
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        "top_k must be an integer",
                        false,
                    );
                }
            }
        }
    };
    // The token-id echo flags come off the RAW body, for the same reason as
    // `chat_template_kwargs` above: the Dynamo request type has no such field, so
    // the typed parse below would drop it.
    let Some(return_token_ids) = take_body_flag(&mut body, "return_token_ids") else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "return_token_ids must be a boolean",
            false,
        );
    };
    let Some(return_prompt_token_ids) = take_body_flag(&mut body, "return_prompt_token_ids") else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "return_prompt_token_ids must be a boolean",
            false,
        );
    };
    let request: CreateChatCompletionRequest = match serde_json::from_value(body) {
        Ok(request) => request,
        Err(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("Invalid request: {error}"),
                false,
            );
        }
    };
    if request.model != state.server_args.served_model_name {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!("The model `{}` does not exist", request.model),
            false,
        );
    }
    if request.messages.is_empty() {
        return openai_error(StatusCode::BAD_REQUEST, "messages cannot be empty", false);
    }
    // Media parts become the ordered image sources of the native MM pipeline
    // below. Anything this route cannot hand to that pipeline — video, audio,
    // file, a URL that would need a fetch, media outside a user turn — is a 400
    // here, so the chat path never issues an I/O request.
    let messages = match serde_json::to_value(&request.messages) {
        Ok(messages) => messages,
        Err(error) => {
            return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
        }
    };
    let images = match chat_image_data(&messages) {
        Ok(images) => images,
        Err(message) => return openai_error(StatusCode::BAD_REQUEST, message, false),
    };
    // The pipeline's own per-request item budget: the same borrowed constant the
    // native prefetch layer charges (`api_server::prefetch`), applied here so an
    // over-budget request is a 400 before the render, before any choice is
    // submitted and before the stream opens — not an MM worker error holding 65
    // decoded images.
    if images.len() > MAX_ITEMS_PER_REQUEST {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!("multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items"),
            false,
        );
    }
    // The MM Encoding branch runs only for a multimodal model
    // (`to_scheduler`'s `mm.enabled`), which would otherwise ignore `image_data`
    // and answer from a prompt still holding its placeholders: reject here.
    if !images.is_empty() && !state.server_args.model_is_multimodal() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "image content requires a multimodal model",
            false,
        );
    }
    if request.n == Some(0) {
        return openai_error(StatusCode::BAD_REQUEST, "n must be at least 1", false);
    }
    #[allow(deprecated)]
    let max_tokens = request.max_completion_tokens.or(request.max_tokens);
    if max_tokens == Some(0) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "max_completion_tokens must be positive",
            false,
        );
    }
    if request.modalities.as_ref().is_some_and(|modalities| {
        serde_json::to_value(modalities).is_ok_and(|value| value.to_string().contains("\"audio\""))
    }) || request.audio.is_some()
        || request.prediction.is_some()
        || request.web_search_options.is_some()
        || request.mm_processor_kwargs.is_some()
    {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "audio, prediction, web search, and multimodal inputs are not supported",
            false,
        );
    }
    #[allow(deprecated)]
    if request.function_call.is_some() || request.functions.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "deprecated function_call/functions are not supported; use tools and tool_choice",
            false,
        );
    }

    let tool_choice = dynamo_tool_choice(&request.tool_choice);
    let tools_enabled = request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
        && tool_choice != DynamoToolChoice::None;
    let parser = tools_enabled
        .then(|| state.server_args.tool_call_parser.clone())
        .flatten();
    if tools_enabled && parser.is_none() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "tool calls require --tool-call-parser",
            false,
        );
    }
    let tools = chat_tools(&request);
    let tools_slice = tools.as_deref().unwrap_or_default();

    let (request, prompt, image_slots) = match render_chat_request(
        &state,
        request,
        request_template_kwargs,
        raw_tools,
        images.len(),
    ) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    // Python gates the split on `request.separate_reasoning` (default true);
    // the Dynamo request type has no such field, so it is always on when the
    // server was launched with `--reasoning-parser`. The choice is made AFTER
    // rendering, where the generation suffix is known.
    let (reasoning_parser, require_reasoning) =
        reasoning_for_prompt(state.server_args.reasoning_parser.as_deref(), &prompt);

    let sampling = match chat_sampling(
        &request,
        SamplingDefaults::CHAT,
        parser.as_deref(),
        &tool_choice,
        tools_slice,
        request.parallel_tool_calls,
        request_top_k,
        &state.server_args,
    ) {
        Ok(sampling) => sampling,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, false);
        }
    };

    let stream = request.stream.unwrap_or(false);
    if let Some(message) =
        token_ids_stream_rejection(stream, return_token_ids, return_prompt_token_ids)
    {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    let n = request.n.unwrap_or(1) as usize;
    // Every choice carries its own copy of the media, so this is a broadcast and
    // pays the native path's clone budget — `n == 1` is not a broadcast and is
    // never charged. Checked once, before the first submission.
    let image_data = chat_image_payload(&images);
    if let Some(image_data) = image_data.as_ref()
        && let Err(error) = check_broadcast_budget(image_data.heap_bytes(), n, "image_data")
    {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }
    let want_logprobs = request.logprobs.unwrap_or(false);
    let parallel_tool_calls = request.parallel_tool_calls.unwrap_or(true);
    let stream_tool_choice = request.tool_choice.clone();
    let uses_tool_call_structural_tag = sampling.structural_tag.is_some();
    let service_tier = request.service_tier;
    let response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_seconds_u32();
    let model = request.model;
    let include_usage = request
        .stream_options
        .is_some_and(|options| options.include_usage)
        || state.server_args.stream_response_default_include_usage;
    // Python's `should_include_usage`: continuous snapshots are the request's own
    // choice, never a consequence of `include_usage`.
    let continuous_usage = request
        .stream_options
        .is_some_and(|options| options.continuous_usage_stats);
    let mut guard = AbortGuard::new_empty(state.senders.clone());
    let mut submitted = Vec::with_capacity(n);
    // Prompt-id cells, one per choice, in `submitted` order: the flags are
    // request-level, so a request either fills every slot or none does. Unrequested
    // leaves this empty and untouched — no allocation, no merge, no wire change.
    let mut prompt_token_ids = Vec::new();

    let mut prompt = Some(prompt);
    for index in 0..n {
        let rid = Rid::from_client(&format!("{response_id}-{index}"));
        let choice_prompt = if index + 1 == n {
            prompt.take().expect("last chat choice owns the prompt")
        } else {
            prompt
                .as_ref()
                .expect("chat prompt exists until the last choice")
                .clone()
        };
        // The choice's prompt-id cell, filled by the intake stage with the ids it
        // actually submits (see `to_scheduler::push_to_ring`). `None` when the
        // client asked for no echo: no allocation, no write, no wire change.
        let cell = (return_token_ids || return_prompt_token_ids).then(|| Arc::new(OnceLock::new()));
        let native = GenerateRequest {
            rid: rid.clone(),
            text: Some(choice_prompt),
            prompt_token_ids: cell.clone(),
            // Rendered templates own their special tokens — the pool must not
            // add another BOS/EOS (Python's `add_special_tokens=False`).
            skip_special_tokens: true,
            // The same `image_data` a native `/generate` call would carry, so the
            // request enters the pipeline through the one door that exists.
            mm: image_data
                .as_ref()
                .map(|data| chat_mm(data, image_slots.as_deref())),
            sampling_params: sampling.clone(),
            stream,
            require_reasoning,
            return_logprob: want_logprobs,
            logprob_start_len: -1,
            top_logprobs_num: request.top_logprobs.unwrap_or(0) as i64,
            return_text_in_logprobs: want_logprobs.then_some(true),
            ..Default::default()
        };
        let rx = match submit_generation(&state, native, stream, &mut guard).await {
            Ok(rx) => rx,
            Err(response) => return response,
        };
        submitted.push((index, rid, rx));
        if let Some(cell) = cell {
            prompt_token_ids.push(cell);
        }
    }

    if stream {
        let event_stream = chat_event_stream(
            submitted,
            guard,
            response_id,
            model,
            created,
            want_logprobs,
            include_usage,
            continuous_usage,
            parser,
            reasoning_parser,
            tools,
            stream_tool_choice,
            uses_tool_call_structural_tag,
            parallel_tool_calls,
            service_tier,
            None,
            state.server_args.enable_cache_report,
        )
        .map(|data| Ok::<_, Infallible>(Event::default().data(data)));
        Sse::new(event_stream).into_response()
    } else {
        unary_chat(
            submitted,
            guard,
            response_id,
            model,
            created,
            want_logprobs,
            parser,
            reasoning_parser,
            tools,
            parallel_tool_calls,
            service_tier,
            state.server_args.enable_cache_report,
            return_token_ids,
            prompt_token_ids,
        )
        .await
    }
}

/// Ordered in-memory image sources of an OpenAI chat request, ready for
/// `GenerateRequest::mm.image_data` (the native `/generate` MM pipeline takes
/// `data:` URLs as plain strings).
///
/// Takes the serialized `messages` so the walk is the same one
/// [`super::contains_media`] already performs, and so a caller can pass either
/// the parsed request or raw JSON. Only `image_url` parts of `user` messages are
/// accepted, and only as inline `data:` URLs of PNG/JPEG bytes: every other
/// media kind, every other role and every URL scheme that would need a fetch is
/// an explicit error, so nothing here ever touches the network or the disk.
/// The route checks only the declared content type; the worker decodes the
/// actual bytes and applies its own format policy.
///
/// The order of the returned sources is the order the chat template emits its
/// image placeholders (message order, then part order), which is
/// what the MM worker's placeholder expansion requires.
pub(super) fn chat_image_data(messages: &serde_json::Value) -> Result<Vec<String>, String> {
    let mut images = Vec::new();
    // Text-only turns — every request this endpoint served before images — take
    // the same cheap walk `contains_media` already performed.
    if !contains_media(messages) {
        return Ok(images);
    }
    for message in messages.as_array().into_iter().flatten() {
        let parts = match message.get("content") {
            Some(serde_json::Value::Array(parts)) => parts.as_slice(),
            // A string (or absent) content carries no media.
            _ => continue,
        };
        // Media outside a user turn has no place in the rendered prompt for the
        // vision encoder to bind to (the Froggeric template raises for system
        // images outright), so it stays rejected.
        let user = message.get("role").and_then(serde_json::Value::as_str) == Some("user");
        for part in parts {
            let Some(part) = part.as_object() else {
                continue;
            };
            // The `type` tag is the discriminator (`#[serde(tag = "type")]`);
            // a bare payload key is the fallback the template itself sniffs.
            let kind = part
                .get("type")
                .and_then(serde_json::Value::as_str)
                .filter(|kind| *kind != "text")
                .or_else(|| {
                    ["image_url", "image"]
                        .into_iter()
                        .find(|key| part.contains_key(*key))
                })
                .unwrap_or("text");
            if kind == "text" {
                continue;
            }
            if kind != "image_url" && kind != "image" {
                // `video_url` / `input_audio` / `audio_url` / `file` and any
                // other part all land here: this pipeline has one media kind.
                return Err(format!("{kind} message content is not supported"));
            }
            if !user {
                return Err("images are only supported in user messages".to_string());
            }
            let url = part
                .get("image_url")
                .and_then(|image| image.get("url"))
                .or_else(|| part.get("image"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| "image message content must carry a data: URL".to_string())?;
            if !is_inline_image_data_url(url) {
                return Err(
                    "unsupported image source: only inline data:image/png and data:image/jpeg \
                     base64 URLs are supported; remote and file URLs are never fetched"
                        .to_string(),
                );
            }
            images.push(url.to_owned());
        }
    }
    Ok(images)
}

/// An in-memory PNG/JPEG `data:` URL — the only image source this endpoint
/// resolves, because it needs no I/O (the MM worker decodes the base64 inline).
pub(super) fn is_inline_image_data_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("data:image/") else {
        return false;
    };
    let Some(mime) = rest.split([';', ',']).next() else {
        return false;
    };
    matches!(mime, "png" | "jpeg" | "jpg")
        && rest[mime.len()..]
            .strip_prefix(";base64,")
            .is_some_and(|base64| !base64.is_empty())
}

/// The ordered image sources in the shape a native `/generate` body's
/// `image_data` takes — an `rmpv` array of the source strings, `None` for the
/// text-only case — so the chat route feeds the existing MM worker pool instead
/// of a text-only stand-in and the request reaches the scheduler with its media
/// attached. Packed once per request; each choice takes its own copy, exactly as
/// `into_requests` broadcasts one scalar `image_data` across a batch.
fn chat_image_payload(images: &[String]) -> Option<rmpv::Value> {
    (!images.is_empty()).then(|| {
        rmpv::Value::Array(
            images
                .iter()
                .map(|url| rmpv::Value::from(url.as_str()))
                .collect(),
        )
    })
}

/// One choice's copy of the packed sources — a text request's `mm` stays `None`,
/// exactly as it was before images.
fn chat_mm(image_data: &rmpv::Value, image_slots: Option<&[bool]>) -> Box<MmData> {
    Box::new(MmData {
        image_data: Some(image_data.clone()),
        image_slots: image_slots.map(<[bool]>::to_vec),
        ..Default::default()
    })
}

/// Render the chat template for an OpenAI request with the server's
/// `--default-chat-template-kwargs` alone (no per-request template kwargs).
/// The adapter for callers that have not parsed a `chat_template_kwargs`
/// field — keep it so sibling routes (Responses) compose; the chat route
/// itself calls [`prepare_chat_request_with_kwargs`].
pub(super) async fn prepare_chat_request(
    state: &AppState,
    request: CreateChatCompletionRequest,
) -> Result<(CreateChatCompletionRequest, String), Response> {
    prepare_chat_request_with_kwargs(state, request, None, None).await
}

/// Render the chat template for an OpenAI request, mapping a missing
/// formatter or a render failure to the standard 400. The rendered prompt is
/// submitted as text — the tokenizer pool encodes it (with
/// `skip_special_tokens`, since the template owns its special tokens).
/// `request_template_kwargs` is the raw `chat_template_kwargs` object lifted
/// out of the request body before the typed parse; it is merged with the
/// server's `--default-chat-template-kwargs` per
/// [`resolve_chat_template_kwargs`] and reaches the template through
/// [`TemplatedChatRequest`]. `raw_tools` is the wire `tools` array (the
/// Python-shaped template declarations are rebuilt from it, per
/// [`chat_template_tool_declarations`]); `None` falls back to the typed
/// request value.
pub(in crate::api_server) async fn prepare_chat_request_with_kwargs(
    state: &AppState,
    request: CreateChatCompletionRequest,
    request_template_kwargs: Option<Map<String, Value>>,
    raw_tools: Option<Value>,
) -> Result<(CreateChatCompletionRequest, String), Response> {
    let (request, prompt, _) =
        render_chat_request(state, request, request_template_kwargs, raw_tools, 0)?;
    Ok((request, prompt))
}

fn render_chat_request(
    state: &AppState,
    mut request: CreateChatCompletionRequest,
    request_template_kwargs: Option<Map<String, Value>>,
    raw_tools: Option<Value>,
    image_count: usize,
) -> Result<(CreateChatCompletionRequest, String, Option<Vec<bool>>), Response> {
    let Some(formatter) = state.chat_formatter.clone() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "this model has no usable chat template",
            false,
        ));
    };
    let template_kwargs = resolve_chat_template_kwargs(
        &request,
        request_template_kwargs,
        state
            .server_args
            .default_chat_template_kwargs
            .as_ref()
            .map(|kwargs| &kwargs.0),
    )
    .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    // Python `_apply_jinja_template` runs `normalize_assistant_tool_call_arguments`
    // over the history before rendering; malformed assistant tool-call arguments
    // 400 rather than reaching the template raw.
    let history_messages = normalized_chat_messages(&request)
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    // Template stops first, then the request's own — Python
    // `_apply_conversation_template` (`conv.stop_str` + `request.stop`). A
    // token-id stop cannot be merged into the string list (Python has no such
    // field), so it is kept alone.
    merge_template_stops(&mut request, &formatter);
    let mut input = TemplatedChatRequest {
        request: &request,
        template_kwargs: template_kwargs.into_iter().collect(),
        messages: history_messages,
        tool_declarations: chat_template_tool_declarations(&request, raw_tools.as_ref()),
    };
    let prompt = formatter.render(&input).map_err(|error| {
        openai_error(
            StatusCode::BAD_REQUEST,
            format!("chat template render failed: {error}"),
            false,
        )
    })?;
    let slots = image_slot_mask(&formatter, &mut input, &prompt, image_count)
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    Ok((request, prompt, slots))
}

/// The template emits the same spelling that a code sample can quote. Only
/// in that ambiguous case, render a second time with a tag after each typed
/// image. The original, unmodified render is the only one ever tokenized.
fn image_slot_mask(
    formatter: &ChatFormatter,
    input: &mut TemplatedChatRequest<'_>,
    prompt: &str,
    image_count: usize,
) -> Result<Option<Vec<bool>>, String> {
    const PAD: &str = "<|image_pad|>";
    const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
    const AMBIGUOUS: &str = "cannot associate rendered image placeholders with image parts";
    if image_count == 0 || prompt.matches(PAD).count() <= image_count {
        return Ok(None);
    }

    let tag = uuid::Uuid::new_v4().simple().to_string();
    for message in input.messages.as_array_mut().ok_or(AMBIGUOUS)? {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for i in (0..parts.len()).rev() {
            let part = &parts[i];
            if part.get("image_url").is_some() || part.get("image").is_some() {
                parts.insert(i + 1, serde_json::json!({"type":"text", "text":tag}));
            }
        }
    }
    let probe = formatter.render(input).map_err(|_| AMBIGUOUS)?;
    // Never guess from order if the template handles the added text differently.
    if probe.replace(&tag, "") != prompt {
        return Err(AMBIGUOUS.into());
    }
    let mut slots = Vec::new();
    let mut rest = probe.as_str();
    while let Some((before, after)) = rest.split_once(&tag) {
        let text = before.strip_suffix(IMAGE).ok_or(AMBIGUOUS)?;
        slots.extend(text.matches(PAD).map(|_| false));
        slots.push(true);
        rest = after;
    }
    slots.extend(rest.matches(PAD).map(|_| false));
    if slots.iter().filter(|&&real| real).count() != image_count {
        return Err(AMBIGUOUS.into());
    }
    Ok(Some(slots))
}

/// The request's function tools as Dynamo definitions — the shape the
/// tool-choice constraint, the unary parser and the streaming jail all take.
/// Shared with `/v1/responses`, which reaches the same parser through the
/// chat request it is translated into.
pub(in crate::api_server) fn chat_tools(
    request: &CreateChatCompletionRequest,
) -> Option<Vec<ToolDefinition>> {
    request.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|tool| ToolDefinition {
                name: tool.function.name.clone(),
                parameters: tool.function.parameters.clone(),
                strict: tool.function.strict,
            })
            .collect::<Vec<_>>()
    })
}

/// Python's `normalize_assistant_tool_call_arguments` (strict — the mode
/// `_apply_jinja_template` runs for non-`kimi_k3` encodings), applied to the
/// serialized history: an assistant tool call's `function.arguments` must be
/// a JSON object. A string holding one is replaced by the parsed object, so
/// the template renders per-key parameter elements exactly as the Python
/// serving path does — Dynamo's own pre-parse is skipped for templates that
/// branch on `arguments` being a string (`dynamo-renderer` `oai.rs`), which
/// the Penny template does, so the correction is this adapter's job. Invalid
/// JSON or a non-object value is a 400, never a silently raw render; a
/// non-string value passes through untouched, as in Python. `typed_messages`
/// deliberately keeps the unnormalized typed view — only the Jinja context
/// carries the corrected history (legacy templates render no tool history).
fn normalized_chat_messages(request: &CreateChatCompletionRequest) -> Result<Value, String> {
    let mut messages = serde_json::to_value(&request.messages)
        .map_err(|error| format!("failed to serialize request messages: {error}"))?;
    let Value::Array(rows) = &mut messages else {
        return Ok(messages);
    };
    for message in rows {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        // Python ignores non-list `tool_calls` and non-object `function`s.
        let Some(Value::Array(tool_calls)) = message.get_mut("tool_calls") else {
            continue;
        };
        for tool_call in tool_calls {
            let Some(function) = tool_call.get_mut("function").and_then(Value::as_object_mut)
            else {
                continue;
            };
            let Some(arguments) = function.get("arguments").and_then(Value::as_str) else {
                continue;
            };
            let replacement = match serde_json::from_str::<Value>(arguments) {
                Ok(object @ Value::Object(_)) => object,
                Ok(_) => {
                    return Err(
                        "Assistant tool call function.arguments must be a JSON object.".to_string(),
                    );
                }
                Err(_) => {
                    return Err(
                        "Assistant tool call function.arguments must be valid JSON.".to_string()
                    );
                }
            };
            function.insert("arguments".to_string(), replacement);
        }
    }
    Ok(messages)
}

/// The tool declarations Python's `_process_messages` hands the template
/// (`serving_chat.py:1185-1193`): one `Tool.model_dump()` per advertised tool,
/// in pydantic's declared key order with Python defaults — `{"type",
/// "function": {"description": null-able, "name", "parameters": null-able,
/// "strict": false[, "defer_loading"], "defer_loading"}`. NOT Dynamo's
/// `may_be_fix_tool_schema`, which backfills an empty description and an
/// empty-object parameters schema — a token-visible difference against the
/// Python tokenizer. Selection mirrors Python: no tools or
/// `tool_choice: "none"` → nothing; a named choice → only the named tool
/// (empty match → nothing); `auto`/`required` → all. The full typed list
/// still drives sampling/validation untouched.
///
/// Prefers the raw wire array (the typed value has already dropped
/// `defer_loading` and pydantic would keep an explicit one); falls back to
/// the typed serialization for callers without the raw body. An item the
/// typed parse accepted but that is not a `function` object here degrades to
/// skipping (pydantic would have 400ed first).
fn chat_template_tool_declarations(
    request: &CreateChatCompletionRequest,
    raw_tools: Option<&Value>,
) -> Option<Value> {
    let named = match dynamo_tool_choice(&request.tool_choice) {
        DynamoToolChoice::None => return None,
        DynamoToolChoice::Named(name) => Some(name),
        _ => None,
    };
    let items: Vec<Value> = match raw_tools {
        Some(Value::Array(items)) => items.clone(),
        _ => match serde_json::to_value(request.tools.as_deref().unwrap_or_default()) {
            Ok(Value::Array(items)) => items,
            _ => return None,
        },
    };
    let mut declared = Vec::new();
    for item in items {
        let object = item.as_object()?;
        let function = object.get("function")?.as_object()?;
        let name = function.get("name")?.as_str()?;
        if named.as_deref().is_some_and(|selected| selected != name) {
            continue;
        }
        let mut dumped = Map::new();
        dumped.insert(
            "description".to_string(),
            function.get("description").cloned().unwrap_or(Value::Null),
        );
        dumped.insert("name".to_string(), Value::String(name.to_string()));
        dumped.insert(
            "parameters".to_string(),
            function.get("parameters").cloned().unwrap_or(Value::Null),
        );
        dumped.insert(
            "strict".to_string(),
            function
                .get("strict")
                .cloned()
                .filter(|value| value.is_boolean())
                .unwrap_or(Value::Bool(false)),
        );
        let tool_defer = object
            .get("defer_loading")
            .filter(|value| !value.is_null())
            .and_then(pydantic_bool);
        // `_propagate_defer_loading`: a tool-level value fills an unset
        // function-level one; the Function serializer then pops a null
        // `defer_loading` but keeps a set one after `strict`.
        if let Some(defer) = function
            .get("defer_loading")
            .filter(|value| !value.is_null())
            .and_then(pydantic_bool)
            .or(tool_defer)
        {
            dumped.insert("defer_loading".to_string(), Value::Bool(defer));
        }
        let mut tool = Map::new();
        tool.insert(
            "type".to_string(),
            object
                .get("type")
                .cloned()
                .unwrap_or(Value::String("function".to_string())),
        );
        tool.insert("function".to_string(), Value::Object(dumped));
        tool.insert(
            "defer_loading".to_string(),
            tool_defer.map_or(Value::Null, Value::Bool),
        );
        declared.push(Value::Object(tool));
    }
    // Python's `... or None`: an empty selection renders no tools section.
    (!declared.is_empty()).then(|| Value::Array(declared))
}

/// pydantic's lax bool coercion (v2): bools pass, numbers must be exactly
/// 0/1, and the accepted true/false spellings (case- and whitespace-tolerant)
/// map like `BeforeValidator(bool)` — the value `Tool.model_dump()` renders
/// is the coerced boolean, never the wire text. `None` for anything else
/// (pydantic would reject it upstream of the template; the typed request
/// parse does not see `defer_loading`, so this prototype drops it).
fn pydantic_bool(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(*b),
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        Value::Number(number) => number
            .as_i64()
            .map(|i| matches!(i, 0 | 1).then_some(i == 1))
            .unwrap_or_else(|| {
                number.as_f64().and_then(|f| {
                    if f == 0.0 {
                        Some(false)
                    } else if f == 1.0 {
                        Some(true)
                    } else {
                        None
                    }
                })
            }),
        _ => None,
    }
}

/// Context keys the renderer owns: `dynamo-renderer`'s `render` builds
/// `messages`/`tools`/token/`add_generation_prompt` (plus the mixin-provided
/// `datetime`) itself, and the transformers-side `apply_chat_template` pins
/// the rest of these as its own parameters. A `chat_template_kwargs` entry —
/// request-supplied or a pinned default — trying to replace one is rejected
/// rather than silently overriding the real history or tool schemas.
const RESERVED_TEMPLATE_KWARGS: &[&str] = &[
    "messages",
    "tools",
    "chat_template",
    "add_generation_prompt",
    "bos_token",
    "eos_token",
    "unk_token",
    "datetime",
    "documents",
    "continue_final_message",
    "return_assistant_tokens_mask",
];

/// The Anthropic-style `reasoning` dict handling from
/// `protocol.normalize_reasoning_inputs`, applied to the raw body before the
/// typed parse (the Dynamo request type has no `reasoning` field and would
/// drop it): `effort` (or its `reasoning_effort` alias) OVERRIDES the
/// top-level `reasoning_effort` — a nested `"none"` beats a sibling
/// `"xhigh"` — accepting the wire tiers or numeric strings/numbers (numbers
/// then hit the typed field's documented tier-only limit, like a top-level
/// float does); anything else is the Python `invalid reasoning effort`
/// 400. A truthy `enabled`/`enable` (strings `1/true/yes/y/on`, case-
/// insensitive, as Python coerces) arms thinking only when no effort is in
/// play — Python recomputes `thinking = effort != "none"` last, and an
/// effort always wins over `enabled`. The toggles are setdefault into the
/// request's template kwargs (a request-supplied toggle keeps precedence),
/// matching the `ctk.setdefault` step running before the defaults merge.
fn apply_reasoning_overrides(
    body: &mut Map<String, Value>,
    template_kwargs: &mut Option<Map<String, Value>>,
) -> Result<(), String> {
    // Python only reads the dict form; a scalar `reasoning` is ignored.
    if let Some(Value::Object(reasoning)) = body.get("reasoning").cloned() {
        let nested_effort = reasoning
            .get("effort")
            .filter(|value| !value.is_null())
            .or_else(|| reasoning.get("reasoning_effort"))
            .filter(|value| !value.is_null());
        if let Some(effort) = nested_effort {
            let replacement = match effort {
                Value::String(text) => {
                    match serde_json::from_value::<ReasoningEffort>(Value::String(text.clone())) {
                        Ok(tier) => serde_json::to_value(tier)
                            .expect("reasoning effort re-serializes to its wire tier"),
                        Err(_) => {
                            Value::from(validated_numeric_effort(text.trim().parse::<f64>().ok())?)
                        }
                    }
                }
                Value::Number(number) => Value::from(validated_numeric_effort(number.as_f64())?),
                other => return Err(format!("invalid reasoning effort: {other}")),
            };
            body.insert("reasoning_effort".to_string(), replacement);
        }
        let enabled = match reasoning
            .get("enabled")
            .filter(|value| !value.is_null())
            .or_else(|| reasoning.get("enable"))
        {
            Some(Value::String(text)) => {
                ["1", "true", "yes", "y", "on"].contains(&text.trim().to_ascii_lowercase().as_str())
            }
            Some(value) => value.is_boolean() && value.as_bool().unwrap_or(false),
            None => false,
        };
        // Effort (raw wire value — strings outside the tiers count as thinking,
        // as `!= "none"` in Python) decides; `enabled` only lights thinking when
        // no effort is in play.
        let thinking = match body
            .get("reasoning_effort")
            .filter(|value| !value.is_null())
        {
            Some(effort) => Some(effort != &Value::String("none".to_string())),
            None if enabled => Some(true),
            None => None,
        };
        if let Some(thinking) = thinking {
            let kwargs = template_kwargs.get_or_insert_with(Map::new);
            let thinking = Value::Bool(thinking);
            kwargs
                .entry("thinking".to_string())
                .or_insert_with(|| thinking.clone());
            kwargs
                .entry("enable_thinking".to_string())
                .or_insert(thinking);
        }
    }

    // Fine-grained numeric effort (`protocol.ReasoningEffortType`'s float arm:
    // `[0.0, 0.99]`, `allow_inf_nan=False`, lax numeric-string coercion) is
    // outside the Dynamo enum's reach — lift it out of the body BEFORE the
    // typed parse and carry it verbatim through the template kwargs, which
    // reach the Jinja context as `reasoning_effort` (Python renders
    // `extra_template_kwargs["reasoning_effort"] = <float>`). A
    // `chat_template_kwargs.reasoning_effort` still wins — Python pops the
    // kwargs effort over the field — hence `entry`. A numeric effort is never
    // `"none"`, so the thinking toggles default true here (the typed-field
    // path of `resolve_chat_template_kwargs` cannot see it once lifted). A
    // boolean stays in the body and fails the typed parse, as Python's
    // before-validator rejects it.
    let coerced = match body.get("reasoning_effort") {
        Some(Value::Number(number)) => Some(validated_numeric_effort(number.as_f64())?),
        Some(Value::String(text)) => text
            .trim()
            .parse::<f64>()
            .ok()
            .map(|parsed| validated_numeric_effort(Some(parsed)))
            .transpose()?,
        _ => None,
    };
    if let Some(effort) = coerced {
        body.remove("reasoning_effort");
        let kwargs = template_kwargs.get_or_insert_with(Map::new);
        // A kwargs `reasoning_effort` wins only when actually set: Python
        // pops it and assigns the field only past a `is not None` guard, so
        // an explicit JSON null counts as absent and the numeric field
        // survives (over a pinned default too).
        if !kwargs
            .get("reasoning_effort")
            .is_some_and(|value| !value.is_null())
        {
            kwargs.insert("reasoning_effort".to_string(), Value::from(effort));
        }
        kwargs
            .entry("thinking".to_string())
            .or_insert(Value::Bool(true));
        kwargs
            .entry("enable_thinking".to_string())
            .or_insert(Value::Bool(true));
    }
    Ok(())
}

/// Python's `Annotated[float, Field(ge=0.0, le=0.99, allow_inf_nan=False)]`
/// for numeric reasoning effort: a missing, non-finite, or out-of-range value
/// is the pydantic 400, with the nested-dict path raising Python's
/// `invalid reasoning effort` wording.
fn validated_numeric_effort(value: Option<f64>) -> Result<f64, String> {
    match value {
        Some(effort) if effort.is_finite() && (0.0..=0.99).contains(&effort) => Ok(effort),
        Some(effort) => Err(format!(
            "reasoning_effort {effort} must be a float in [0.0, 0.99]"
        )),
        None => Err("invalid reasoning effort".to_string()),
    }
}

/// Merge the request's `chat_template_kwargs` with the server's
/// `--default-chat-template-kwargs`, mirroring the Python chat flow's
/// precedence (`serving_chat.py` / `protocol.py`):
///
/// 1. `normalize_reasoning_inputs`: an explicit `reasoning_effort` defaults
///    the `thinking`/`enable_thinking` template toggles (false only for
///    `"none"`), and a lone bool toggle mirrors to its sibling key.
/// 2. `_convert_to_internal_request`: `reasoning_effort` inside the request's
///    kwargs overrides the top-level field.
/// 3. `_process_messages(…, request_first_reasoning_effort=True)`: the
///    defaults only fill keys the request left unset, and never overwrite a
///    `reasoning_effort` the caller already chose (explicit field or kwargs).
/// 4. The winning effort reaches the template verbatim — incl. `xhigh`/`max`,
///    which the locked `dynamo-protocols` round-trips lowercased (they are
///    neither dropped nor flattened to `medium`).
///
/// Unlike Python, the typed `reasoning_effort` field rejects values outside
/// the wire tiers (e.g. the Python-only float levels) before this point —
/// pre-existing behavior of the Dynamo request type. Float/string efforts
/// sent *inside* `chat_template_kwargs` are untyped and pass through, as in
/// Python. The returned map is the renderer context: Dynamo merges
/// `chat_template_args` last, matching Python's
/// `apply_chat_template(**extra_template_kwargs)` (explicit field first,
/// kwargs updating over it — the same resolved values).
///
/// (5) A key the renderer owns (see [`RESERVED_TEMPLATE_KWARGS`]) in either
/// side is an error — surfaced as a 400 by the caller, including one a
/// pinned server default smuggles in.
fn resolve_chat_template_kwargs(
    request: &CreateChatCompletionRequest,
    request_kwargs: Option<Map<String, Value>>,
    defaults: Option<&Map<String, Value>>,
) -> Result<Map<String, Value>, String> {
    let mut merged = request_kwargs.unwrap_or_default();

    // (1) An explicit effort sets the thinking toggles unless the request
    // already picked them (`effort != "none"` → thinking).
    if let Some(effort) = &request.reasoning_effort {
        let thinking = Value::Bool(!matches!(effort, ReasoningEffort::None));
        merged
            .entry("thinking".to_string())
            .or_insert_with(|| thinking.clone());
        merged
            .entry("enable_thinking".to_string())
            .or_insert(thinking);
    }
    // A single bool toggle mirrors to the sibling key (other templates read
    // the other name).
    let mirrored = match (merged.get("thinking"), merged.get("enable_thinking")) {
        (Some(value @ Value::Bool(_)), None) => Some(("enable_thinking", value.clone())),
        (None, Some(value @ Value::Bool(_))) => Some(("thinking", value.clone())),
        _ => None,
    };
    if let Some((key, value)) = mirrored {
        merged.insert(key.to_string(), value);
    }

    // (2) The kwargs effort supersedes the explicit field; a JSON null is
    // "not set" (Python pops and only assigns non-None).
    let effort = merged
        .remove("reasoning_effort")
        .filter(|value| !value.is_null());
    let effort = effort.or_else(|| {
        request
            .reasoning_effort
            .as_ref()
            .and_then(|effort| serde_json::to_value(effort).ok())
    });

    // (3) Defaults fill the gaps only.
    if let Some(defaults) = defaults {
        for (key, value) in defaults {
            if key == "reasoning_effort" && effort.is_some() {
                continue;
            }
            merged.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }

    // (4) The chosen effort — kwargs > explicit field; when neither is set,
    // (3) already left the default in place, and with no default at all the
    // key stays absent and the template picks its own default.
    if let Some(effort) = effort {
        merged.insert("reasoning_effort".to_string(), effort);
    }

    // (5) Renderer-owned keys are rejected, never merged.
    for key in merged.keys() {
        if RESERVED_TEMPLATE_KWARGS.contains(&key.as_str()) {
            return Err(format!(
                "chat_template_kwargs key `{key}` is reserved by the chat renderer"
            ));
        }
    }
    Ok(merged)
}

/// The request as the renderer sees it: Dynamo's bare chat request plus the
/// resolved chat-template kwargs and the normalized message history. Every
/// other field delegates to the bare request's own [`OAIChatLikeRequest`]
/// impl (`dynamo_renderer::template::oai`); the overrides are
/// `chat_template_args`, the renderer's hook for extra Jinja context (merged
/// last, over the standard keys), and `messages` — the renderer reads the
/// Jinja history through that method (`oai.rs`), so it carries the parsed
/// assistant tool-call arguments while `typed_messages` stays the raw typed
/// view for the legacy formatter.
struct TemplatedChatRequest<'a> {
    request: &'a CreateChatCompletionRequest,
    template_kwargs: std::collections::HashMap<String, Value>,
    /// Output of [`normalized_chat_messages`] for `request`.
    messages: Value,
    /// Output of [`chat_template_tool_declarations`]; `None` renders without
    /// a tools section.
    tool_declarations: Option<Value>,
}

impl OAIChatLikeRequest for TemplatedChatRequest<'_> {
    fn model(&self) -> String {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::model(self.request)
    }

    fn messages(&self) -> JinjaValue {
        // Same conversion shape as the bare impl (serde_json view ->
        // minijinja value), just the normalized copy.
        JinjaValue::from_serialize(&self.messages)
    }

    fn typed_messages(&self) -> Option<&[ChatCompletionRequestMessage]> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::typed_messages(self.request)
    }

    fn tools(&self) -> Option<JinjaValue> {
        // Python-shaped declarations, not the renderer's repaired typed view
        // (see [`chat_template_tool_declarations`]).
        self.tool_declarations
            .as_ref()
            .map(JinjaValue::from_serialize)
    }

    fn tool_choice(&self) -> Option<JinjaValue> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::tool_choice(self.request)
    }

    fn response_format(&self) -> Option<JinjaValue> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::response_format(self.request)
    }

    fn reasoning_effort(&self) -> Option<JinjaValue> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::reasoning_effort(self.request)
    }

    fn should_add_generation_prompt(&self) -> bool {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::should_add_generation_prompt(
            self.request,
        )
    }

    fn prompt_input_type(&self) -> PromptInput {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::prompt_input_type(self.request)
    }

    fn extract_text(&self) -> Option<TextInput> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::extract_text(self.request)
    }

    fn mm_processor_kwargs(&self) -> Option<&Value> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::mm_processor_kwargs(self.request)
    }

    fn chat_template_args(&self) -> Option<&std::collections::HashMap<String, Value>> {
        Some(&self.template_kwargs)
    }
}

/// Full sampling resolution for an OpenAI request, mirroring the Python
/// handler: endpoint defaults → tool-choice validation + constraint → clamp.
/// The tool-choice checks run regardless of whether a parser is configured
/// (see `apply_tool_constraint`).
pub(in crate::api_server) fn chat_sampling(
    request: &CreateChatCompletionRequest,
    defaults: SamplingDefaults,
    parser: Option<&str>,
    tool_choice: &DynamoToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
    request_top_k: Option<i64>,
    server_args: &ServerArgs,
) -> Result<SamplingParams, String> {
    let mut sampling = chat_sampling_params(
        request,
        &defaults.with_model_defaults(&server_args.model_config.default_sampling_params),
        request_top_k,
    )?;
    apply_tool_constraint(
        &mut sampling,
        parser,
        tool_choice,
        tools,
        parallel_tool_calls,
    )?;
    sampling
        .normalize(
            server_args.skip_tokenizer_init,
            server_args.model_config.vocab_size,
        )
        .map_err(|error| error.to_string())?;
    Ok(sampling)
}

/// Merge the formatter's template stops into the request's `stop`.
///
/// Python `_apply_conversation_template`: `stop = copy.copy(conv.stop_str or [])
/// + request.stop` (a string request stop appends as one entry). Without this,
/// generation with a legacy/builtin template would run past the template's own
/// delimiters (e.g. chatml's `<|im_end|>`) whenever they are not model EOS ids.
fn merge_template_stops(request: &mut CreateChatCompletionRequest, formatter: &ChatFormatter) {
    let Some(template_stops) = formatter.stop_strs() else {
        return;
    };
    let mut stops = match template_stops {
        OneOrMany::One(one) => vec![one],
        OneOrMany::Many(many) => many,
    };
    if let Some(request_stop) = &request.stop {
        let Some(request_stops) = request_stop.strings() else {
            return;
        };
        stops.extend(request_stops);
    }
    request.stop = Some(Stop::StringArray(stops));
}

/// Where an omitted `temperature` / `top_p` / `top_k` gets its value. Mirrors
/// Python's `to_sampling_params` priority (`get_param`): user value > model
/// generation_config (when `--sampling-defaults model`) > OpenAI terminal
/// default (`_DEFAULT_SAMPLING_PARAMS`: chat uses 1.0/1.0, and `top_k` -1,
/// which `SamplingParams::post_init` maps to the whole vocabulary).
pub(in crate::api_server) struct SamplingDefaults {
    /// Model defaults; `None` when the model config doesn't set them or when
    /// `--sampling-defaults openai` (the Python dump is then empty).
    temperature: Option<f64>,
    top_p: Option<f64>,
    /// e.g. a generation config's `top_k: 20` — carried and now consumed, so
    /// a Chat request that omits `top_k` inherits it instead of sampling the
    /// full vocabulary.
    top_k: Option<i64>,
    /// OpenAI terminal defaults for chat completions.
    fallback_temperature: f64,
    fallback_top_p: f64,
}

impl SamplingDefaults {
    /// `protocol.py` chat `_DEFAULT_SAMPLING_PARAMS`: temperature 1.0, top_p 1.0,
    /// `top_k` -1 (handled by `SamplingParams::post_init`).
    pub(in crate::api_server) const CHAT: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        top_k: None,
        fallback_temperature: 1.0,
        fallback_top_p: 1.0,
    };
    /// `protocol.py` responses `_DEFAULT_SAMPLING_PARAMS`: temperature 0.7,
    /// top_p 1.0 — the terminal defaults `/v1/responses` falls back to.
    pub(super) const RESPONSES: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        top_k: None,
        fallback_temperature: 0.7,
        fallback_top_p: 1.0,
    };
    /// The resolved model defaults (empty in `--sampling-defaults openai`
    /// mode), which slot between the user's values and the OpenAI terminals.
    pub(super) fn with_model_defaults(mut self, model: &DefaultSamplingParams) -> SamplingDefaults {
        self.temperature = model.temperature;
        self.top_p = model.top_p;
        self.top_k = model.top_k;
        self
    }
}

#[allow(deprecated)]
pub(super) fn chat_sampling_params(
    request: &CreateChatCompletionRequest,
    defaults: &SamplingDefaults,
    request_top_k: Option<i64>,
) -> Result<SamplingParams, String> {
    let mut stop = None;
    let mut stop_token_ids = None;
    match request.stop.as_ref() {
        Some(Stop::String(value)) => stop = Some(OneOrMany::One(value.clone())),
        Some(Stop::StringArray(values)) => stop = Some(OneOrMany::Many(values.clone())),
        Some(Stop::TokenIdArray(values)) => {
            stop_token_ids = Some(values.iter().map(|&id| id as i64).collect())
        }
        None => {}
    }
    let mut logit_bias = BTreeMap::new();
    if let Some(values) = request.logit_bias.as_ref() {
        for (token, bias) in values {
            let bias = bias
                .as_f64()
                .ok_or_else(|| format!("logit_bias[{token:?}] must be a number"))?;
            logit_bias.insert(token.clone(), bias);
        }
    }
    let json_schema = match request.response_format.as_ref() {
        Some(ResponseFormat::JsonSchema { json_schema }) => Some(json_schema.schema.to_string()),
        Some(ResponseFormat::JsonObject) => Some(r#"{"type":"object"}"#.into()),
        _ => None,
    };

    Ok(SamplingParams {
        max_new_tokens: request
            .max_completion_tokens
            .or(request.max_tokens)
            .map(i64::from),
        stop,
        stop_token_ids,
        temperature: request
            .temperature
            .map(f64::from)
            .or(defaults.temperature)
            .unwrap_or(defaults.fallback_temperature),
        top_p: request
            .top_p
            .map(f64::from)
            .or(defaults.top_p)
            .unwrap_or(defaults.fallback_top_p),
        // The Dynamo request type has no `top_k`; the caller lifts it from the
        // raw body (`get_param("top_k")` priority: request > generation config
        // > -1, which `post_init` turns into "whole vocabulary"; greedy keeps
        // its existing override to 1).
        top_k: request_top_k
            .or(defaults.top_k)
            .unwrap_or(crate::message::sampling::TOP_K_DISABLED),
        frequency_penalty: request.frequency_penalty.unwrap_or(0.0) as f64,
        presence_penalty: request.presence_penalty.unwrap_or(0.0) as f64,
        n: 1,
        logit_bias: (!logit_bias.is_empty()).then_some(logit_bias),
        sampling_seed: request.seed,
        json_schema,
        ..Default::default()
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::api_server) async fn unary_chat(
    submitted: Vec<(usize, Rid, mpsc::Receiver<ResponseItem>)>,
    mut guard: AbortGuard,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    parser: Option<String>,
    reasoning_parser: Option<String>,
    tools: Option<Vec<ToolDefinition>>,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    // Whether `usage` may expose the prompt-cache hit: chat asks the operator
    // (`--enable-cache-report`), `/v1/responses` always reports it (see the call
    // site in `responses.rs` and `enable_prompt_tokens_details` in `http_server.py`).
    report_prompt_cache: bool,
    // Python's non-streaming token-id echo. `return_token_ids` additionally asks
    // for the choice's own output ids; the prompt ids ride in the cells handed to
    // the intake stage, one per choice, in `submitted` order (the flags are
    // request-level, so a request either fills every slot or none does). A caller
    // that asks for no echo (the Anthropic adapter) passes `false` and no cells,
    // and pays nothing for the feature: `wants_echo` gates every step below.
    return_token_ids: bool,
    prompt_token_ids: Vec<Arc<OnceLock<Vec<i32>>>>,
) -> Response {
    let mut choices = Vec::with_capacity(submitted.len());
    // `ChatChoice` (Dynamo) has no token-id fields, so the requested arrays ride
    // on the serialized choices — see the merge after `to_value`.
    let mut choice_token_ids = Vec::new();
    let wants_echo = return_token_ids || !prompt_token_ids.is_empty();
    let mut completion_tokens = 0u64;
    // A prompt's cache hit is reported once, for the lowest-numbered choice of that
    // prompt — Python folds every `n_choices`-th per-index snapshot. The reasoning
    // split belongs to each choice, so it sums over all of them.
    let mut canonical = (usize::MAX, 0u32, 0u32); // (choice, prompt_tokens, cached_tokens)
    let mut reasoning_tokens = 0u32;

    for (slot, (index, rid, rx)) in submitted.into_iter().enumerate() {
        let output = match collect_output(rx, &mut guard, &rid).await {
            Ok(output) => output,
            Err((status, message)) => {
                return openai_error(status, message, false);
            }
        };

        if index < canonical.0 {
            canonical = (index, output.prompt_tokens, output.cached_tokens);
        }
        completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
        reasoning_tokens = reasoning_tokens.saturating_add(output.reasoning_tokens);
        let logprobs = want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
        let finish_reason = chat_finish_reason(&output);
        // Split reasoning markers out of the content first (Python splits
        // before tool-call parsing too), then parse tool calls on the clean
        // normal text.
        let (reasoning_text, text) =
            split_reasoning_unary(reasoning_parser.as_deref(), &output.text, &output.token_ids);
        let (content, tool_calls) = parse_chat_tool_calls(
            text,
            parser.as_deref(),
            tools.as_deref(),
            parallel_tool_calls,
        )
        .await;
        let finish_reason = if tool_calls.is_some() {
            Some(OpenAIFinishReason::ToolCalls)
        } else {
            finish_reason
        };
        #[allow(deprecated)]
        let message = ChatCompletionResponseMessage {
            content: (!content.is_empty()).then_some(ChatCompletionMessageContent::Text(content)),
            refusal: None,
            tool_calls,
            role: Role::Assistant,
            function_call: None,
            audio: None,
            // Python: `reasoning_text if reasoning_text else None`.
            reasoning_content: (!reasoning_text.is_empty()).then_some(reasoning_text),
        };
        if wants_echo {
            // Nothing here re-tokenizes: the prompt ids were reported by the intake
            // stage, the output ids are the detok frame already in hand.
            let mut token_ids = Map::new();
            if let Some(prompt_ids) = prompt_token_ids.get(slot).and_then(|cell| cell.get()) {
                token_ids.insert(
                    "prompt_token_ids".into(),
                    serde_json::to_value(prompt_ids).expect("OpenAI response must serialize"),
                );
            }
            if return_token_ids {
                // Python's echo is the scheduler's `output_ids_through_stop`, which
                // INCLUDES the terminal stop token, while this build's detok drops
                // that token from `token_ids` yet still counts it in
                // `completion_tokens`. Restore exactly that one id — into this array
                // only: not the text, not the reasoning split.
                let mut ids = output.token_ids.clone();
                let matched = output
                    .finish_reason
                    .as_ref()
                    .and_then(|reason| reason.matched());
                // The one-off count is the proof the stop was trimmed: no last-id
                // equality check (an id can repeat), and no extra for a string stop, a
                // length finish, a metadata-only terminal or ids never trimmed at all.
                if ids.len() as u64 + 1 == output.completion_tokens
                    && let Some(&crate::message::finish_reason::Matched::Token(id)) = matched
                    && id > 0
                {
                    ids.push(id as i32);
                }
                token_ids.insert(
                    "response_token_ids".into(),
                    serde_json::to_value(ids).expect("OpenAI response must serialize"),
                );
            }
            choice_token_ids.push(token_ids);
        }
        choices.push(ChatChoice {
            index: u32::try_from(index).unwrap_or(u32::MAX),
            message,
            finish_reason,
            logprobs,
        });
    }

    let (_, prompt_tokens, cached_tokens) = canonical;
    let mut response = serde_json::to_value(CreateChatCompletionResponse {
        id: response_id,
        choices,
        created,
        model,
        service_tier,
        system_fingerprint: None,
        object: "chat.completion".into(),
        usage: Some(completion_usage(
            prompt_tokens,
            u32::try_from(completion_tokens).unwrap_or(u32::MAX),
            cached_tokens,
            reasoning_tokens,
            report_prompt_cache,
        )),
    })
    .expect("OpenAI response must serialize");
    // The echo is not part of `ChatChoice`, so it is merged in here — position by
    // position with the choices as they were pushed (i.e. `submitted` order). The
    // ordinary request never gets this far.
    if wants_echo
        && let Some(serialized) = response.get_mut("choices").and_then(Value::as_array_mut)
    {
        for (choice, token_ids) in serialized.iter_mut().zip(choice_token_ids) {
            if let Some(choice) = choice.as_object_mut() {
                choice.extend(token_ids);
            }
        }
    }
    add_sglang_usage_reasoning(&mut response);
    Json(response).into_response()
}

#[allow(clippy::too_many_arguments)]
pub(in crate::api_server) fn chat_event_stream(
    submitted: Vec<(usize, Rid, mpsc::Receiver<ResponseItem>)>,
    mut guard: AbortGuard,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    include_usage: bool,
    // `stream_options.continuous_usage_stats`: a cumulative snapshot on every
    // content frame, which Python sends whether or not the terminal usage frame was
    // asked for (`_generate_stream_content`).
    continuous_usage: bool,
    parser: Option<String>,
    reasoning_parser: Option<String>,
    tools: Option<Vec<ToolDefinition>>,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    uses_tool_call_structural_tag: bool,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    // Where to report the scheduler's own termination kind (`length`, `abort`,
    // …) before it is mapped onto the OpenAI wire value, for a protocol with a
    // status vocabulary of its own (`/v1/responses`). Chat passes `None` and its
    // output is unchanged.
    mut termination: Option<oneshot::Sender<String>>,
    // Whether `usage` may expose the prompt-cache hit; see `unary_chat`.
    report_prompt_cache: bool,
) -> impl futures::Stream<Item = String> {
    let count = submitted.len();
    let raw = async_stream::stream! {
        let count = submitted.len();
        let mut rids = Vec::with_capacity(count);
        let mut streams = Vec::with_capacity(count);
        let mut completion_tokens = 0u64;
        // One LATEST snapshot per choice, exactly as Python's per-index usage dicts
        // (`prompt_tokens[index]`, `cached_tokens[index]`, …) are folded when the
        // stream ends: the last frame of a choice wins however the choices
        // interleaved, and a count a request repeats across frames is never summed.
        // `completion_*` is the exception — those really are per-step deltas.
        let mut latest_by_choice = vec![(0u32, 0u32); count]; // (prompt, cached)
        let mut completion_by_choice = vec![0u64; count];
        let mut reasoning_by_choice = vec![0u32; count];
        // Whether the producer ever received an OUTPUT (a Frame or a Done) — one that
        // carries counters, whatever their values. A stream ended by a transport error
        // or a closed channel before any output has no measurement at all, and an
        // all-zero aggregate invented from initialized state would read as a bill of
        // zero rather than as nothing said.
        let mut observed_output = false;
        // The choice that speaks for the prompt in the final usage: the lowest index
        // submitted, i.e. choice 0 of this turn's single prompt (Python sums every
        // `n_choices`-th choice). Decided up front, so a choice that merely streamed
        // first cannot set the prompt's numbers.
        let canonical = submitted.iter().map(|(index, ..)| *index).min().unwrap_or(0);
        // One stateful reasoning splitter per choice (Python keeps a
        // `reasoning_parser_dict` per index).
        let mut reasoning_splitters: Vec<ReasoningStreamSplitter> =
            if reasoning_parser.is_some() {
                (0..count)
                    .map(|_| ReasoningStreamSplitter::new(reasoning_parser.as_deref()))
                    .collect()
            } else {
                vec![]
            };
        let reasoning_enabled = !reasoning_splitters.is_empty();

        for (index, rid, rx) in submitted {
            rids.push(rid);
            streams.push(indexed_decode_stream(index, rx));
            yield Annotated {
                data: Some(CreateChatCompletionStreamResponse {
                    id: response_id.clone(),
                    choices: vec![ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, Some(Role::Assistant), None, None),
                        finish_reason: None,
                        logprobs: None,
                    }],
                    created,
                    model: model.clone(),
                    service_tier: service_tier.clone(),
                    system_fingerprint: None,
                    object: "chat.completion.chunk".into(),
                    usage: None,
                }),
                id: None,
                event: None,
                comment: None,
                error: None,
            };
        }

        let mut events = futures::stream::select_all(streams);
        while let Some((index, item)) = events.next().await {
            let Some(item) = item else {
                // A channel that closed without a terminal output is terminal for the
                // whole turn, like the status abort below: the error stands, nothing
                // later is billed or emitted, and a sibling that has yet to speak is
                // left to the guard rather than waited on.
                yield Annotated {
                    data: None,
                    id: None,
                    event: None,
                    comment: None,
                    error: Some(error_payload(StatusCode::INTERNAL_SERVER_ERROR, "response truncated before completion").to_string()),
                };
                break;
            };
            let output = match item {
                ResponseItem::Frame(output) => output,
                ResponseItem::Done(output) => {
                    guard.disarm(&rids[index]);
                    if let Some(termination) = termination.take() {
                        let _ = termination.send(
                            output
                                .finish_reason
                                .as_ref()
                                .and_then(|reason| reason.kind_name())
                                .unwrap_or("stop")
                                .to_owned(),
                        );
                    }
                    output
                }
                ResponseItem::Error(error) => {
                    // Terminal for the turn, not for this choice alone: the first error
                    // is unchanged and no sibling output follows it, whether the sibling
                    // already queued one or is still generating (the guard aborts it).
                    guard.disarm(&rids[index]);
                    yield Annotated {
                        data: None,
                        id: None,
                        event: None,
                        comment: None,
                        error: Some(error_payload(StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), error.to_string()).to_string()),
                    };
                    break;
                }
                ResponseItem::Control(_) | ResponseItem::Data(_) => continue,
            };
            // The counters fold BEFORE the abort is examined: an aborted step still
            // billed what it produced, and Python updates its per-index usage dicts at
            // the head of the loop, before the abort branch (`serving_chat.py`
            // `_handle_streaming_response`, `serving_completions.py` likewise). The
            // error frame below is unchanged — only the usage numbers see this chunk.
            observed_output = true;
            latest_by_choice[index] = (output.prompt_tokens, output.cached_tokens);
            reasoning_by_choice[index] = output.reasoning_tokens;
            completion_by_choice[index] = completion_by_choice[index]
                .saturating_add(output.completion_tokens);
            completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
            // A scheduler abort that carries a status code is a system error, and it
            // ENDS the turn: Python yields the error and breaks out of its loop
            // (`serving_chat.py`), so no sibling output and no sibling billing follows
            // and a sibling that never finishes is not waited on. Disarm this rid (it
            // is terminal) and let the guard drop abort whatever is still generating.
            // The requested terminal usage frame and `[DONE]` still follow below.
            // A graceful abort (no status) is a normal finish and falls through.
            if let Some((code, message)) = output
                .finish_reason
                .as_ref()
                .and_then(|reason| reason.abort_status())
            {
                guard.disarm(&rids[index]);
                yield Annotated {
                    data: None,
                    id: None,
                    event: None,
                    comment: None,
                    error: Some(error_payload(StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), message).to_string()),
                };
                break;
            }

            let finish_reason = chat_finish_reason(&output);
            // Split the step's text into (reasoning, normal) deltas when
            // `--reasoning-parser` is set. Mirrors Python's per-step emission:
            // reasoning chunk first (logprobs ride it), then the content chunk.
            let mut emitted = Vec::with_capacity(2);
            if reasoning_enabled {
                let (reasoning_text, normal_text) =
                    reasoning_splitters[index].split(&output.text, &output.token_ids);
                let mut remaining_logprobs =
                    want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
                if !reasoning_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_text)),
                        finish_reason: None,
                        logprobs: remaining_logprobs.clone(),
                    });
                    remaining_logprobs = None;
                }
                if !normal_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(Some(normal_text), None, None, None),
                        finish_reason: None,
                        logprobs: remaining_logprobs,
                    });
                } else {
                    // Nothing took the logprobs this step — the parser still holds the
                    // text (or the step had no text at all). The positions are real,
                    // so they ride their own frame rather than being dropped; a step
                    // with NO new positions keeps producing nothing at all, which is
                    // what Python's end-of-step flush amounts to (`serving_chat.py`).
                    let unattached = remaining_logprobs
                        .filter(|logprobs| {
                            logprobs
                                .content
                                .as_ref()
                                .is_some_and(|tokens| !tokens.is_empty())
                        })
                        .map(|logprobs| ChatChoiceStream {
                            index: u32::try_from(index).unwrap_or(u32::MAX),
                            delta: chat_delta(None, None, None, None),
                            finish_reason: None,
                            logprobs: Some(logprobs),
                        });
                    emitted.extend(unattached);
                }
            } else {
                emitted.push(ChatChoiceStream {
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                    delta: chat_delta(
                        (!output.text.is_empty()).then_some(output.text),
                        None,
                        None,
                        None,
                    ),
                    finish_reason: None,
                    logprobs: want_logprobs.then(|| chat_logprobs(output.extras.as_deref())),
                });
            };
            // Flush the choice's buffered reasoning tail before its terminal
            // frame (Python `parse_stream_end`, which skips aborts — abort
            // frames already became error chunks above). Both columns flush:
            // some parsers buffer the answer text until EOF.
            if reasoning_enabled && finish_reason.is_some() {
                let (reasoning_tail, normal_tail) = reasoning_splitters[index].finish();
                if !reasoning_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_tail)),
                        finish_reason: None,
                        logprobs: None,
                    });
                }
                if !normal_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(Some(normal_tail), None, None, None),
                        finish_reason: None,
                        logprobs: None,
                    });
                }
            }
            // The finish reason rides the last emitted chunk (the wire format
            // the equivalence tests pin); a step whose text was entirely
            // buffered inside the parser still gets a finish-only frame.
            match emitted.last_mut() {
                Some(last) => last.finish_reason = finish_reason,
                None => emitted.push(ChatChoiceStream {
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                    delta: chat_delta(None, None, None, None),
                    finish_reason,
                    logprobs: None,
                }),
            }
            // A `continuous_usage_stats` snapshot rides the frames carrying this
            // step's payload — Python attaches it to the reasoning chunk, the content
            // chunk, tool-argument fragments and any logprob flush, but NOT to a bare
            // finish-reason frame (`_generate_stream_content` sends a chunk with no
            // delta and no usage when the text had already been streamed).
            let snapshot = continuous_usage.then(|| {
                let (choice_prompt, choice_cached) = latest_by_choice[index];
                completion_usage(
                    choice_prompt,
                    u32::try_from(completion_by_choice[index]).unwrap_or(u32::MAX),
                    choice_cached,
                    reasoning_by_choice[index],
                    report_prompt_cache,
                )
            });
            for choice in emitted {
                // A frame with nothing in it — no text, no trace, no call fragment,
                // and a logprobs object with no new positions — is not content, and
                // Python sends no snapshot on it.
                let carries_payload = choice.delta.content.is_some()
                    || choice.delta.reasoning_content.is_some()
                    || choice.delta.tool_calls.is_some()
                    || choice.logprobs.as_ref().is_some_and(|logprobs| {
                        logprobs
                            .content
                            .as_ref()
                            .is_some_and(|tokens| !tokens.is_empty())
                    });
                yield Annotated {
                    data: Some(CreateChatCompletionStreamResponse {
                        id: response_id.clone(),
                        choices: vec![choice],
                        created,
                        model: model.clone(),
                        service_tier: service_tier.clone(),
                        system_fingerprint: None,
                        object: "chat.completion.chunk".into(),
                        usage: snapshot.clone().filter(|_| carries_payload),
                    }),
                    id: None,
                    event: None,
                    comment: None,
                    error: None,
                };
            }
        }

        // Only report usage for a turn that produced output: an early error or a cut
        // channel has no counters to state, and zeros here would be a claim, not a gap.
        if include_usage && observed_output {
            let (prompt_tokens, cached_tokens) = latest_by_choice[canonical];
            yield Annotated {
                data: Some(CreateChatCompletionStreamResponse {
                    id: response_id,
                    choices: vec![],
                    created,
                    model,
                    service_tier,
                    system_fingerprint: None,
                    object: "chat.completion.chunk".into(),
                    usage: Some(completion_usage(
                        prompt_tokens,
                        u32::try_from(completion_tokens).unwrap_or(u32::MAX),
                        cached_tokens,
                        // Summed over the choices (each reported its own trace),
                        // never over the frames each choice streamed.
                        reasoning_by_choice
                            .into_iter()
                            .fold(0u32, u32::saturating_add),
                        report_prompt_cache,
                    )),
                }),
                id: None,
                event: None,
                comment: None,
                error: None,
            };
        }
    };

    let parsed: std::pin::Pin<
        Box<dyn futures::Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send>,
    > = if let Some(parser) = parser {
        Box::pin(apply_tool_calling_jail(
            Some(dynamo_parser_name(&parser).to_owned()),
            tool_choice,
            tools,
            uses_tool_call_structural_tag,
            raw,
        ))
    } else {
        Box::pin(raw)
    };

    async_stream::stream! {
        let mut tool_calls_seen = vec![false; count];
        // After the terminal error the turn's CLIENT CONTENT is over. The parser
        // wrapper can still hand out a synthesised choice, or flush a buffered opener
        // fragment at end of stream, and none of that may reach a client that was just
        // told the request failed. Termination is owned by the real stream boundary, not
        // by counting trailing frames: the producer has already left its event loop, so
        // draining what it queued waits on nothing — and only the choice-less frame
        // carrying the requested usage passes, once, after the single original error.
        let mut failed = false;
        futures::pin_mut!(parsed);
        while let Some(mut item) = parsed.next().await {
            let carries_usage = item
                .data
                .as_ref()
                .is_some_and(|response| response.usage.is_some() && response.choices.is_empty());
            if failed && !carries_usage {
                continue;
            }
            if let Some(response) = item.data.as_mut() {
                if !parallel_tool_calls {
                    for choice in &mut response.choices {
                        let index = choice.index as usize;
                        if let Some(calls) = choice.delta.tool_calls.as_mut() {
                            if tool_calls_seen.get(index).copied().unwrap_or(false) {
                                calls.clear();
                            } else {
                                calls.truncate(1);
                                if !calls.is_empty()
                                    && let Some(seen) = tool_calls_seen.get_mut(index)
                                {
                                    *seen = true;
                                }
                            }
                            if calls.is_empty() {
                                choice.delta.tool_calls = None;
                            }
                        }
                    }
                }
                yield serialize_chat_stream_response(response.clone());
            } else if let Some(error) = item.error {
                failed = true;
                yield error;
            }
        }
        yield "[DONE]".to_string();
    }
}

/// The chat wire's own shaping of a streamed frame; the usage compatibility field is
/// added by `add_sglang_usage_reasoning`.
fn serialize_chat_stream_response(response: CreateChatCompletionStreamResponse) -> String {
    let mut response = serde_json::to_value(response).expect("OpenAI response must serialize");
    if let Some(delta) = response
        .pointer_mut("/choices/0/delta")
        .and_then(serde_json::Value::as_object_mut)
    {
        delta
            .entry("reasoning_content")
            .or_insert(serde_json::Value::Null);
    }
    add_sglang_usage_reasoning(&mut response);
    response.to_string()
}

#[allow(deprecated)]
pub(super) fn chat_logprobs(extras: Option<&ChunkExtras>) -> ChatChoiceLogprobs {
    let mut content = Vec::new();
    let Some(extras) = extras else {
        return ChatChoiceLogprobs {
            content: Some(content),
            refusal: None,
        };
    };
    let mut top_offset = 0usize;
    for (position, (&logprob, &token_id)) in
        extras.out_lp_val.iter().zip(&extras.out_lp_idx).enumerate()
    {
        let token = extras
            .out_lp_txt
            .get(position)
            .cloned()
            .unwrap_or_else(|| format!("token_id:{token_id}"));
        let top_len = extras.out_top_lens.get(position).copied().unwrap_or(0) as usize;
        let top_logprobs = extras.out_top_val[top_offset..]
            .iter()
            .zip(&extras.out_top_idx[top_offset..])
            .take(top_len)
            .enumerate()
            .map(|(offset, (&logprob, &id))| {
                let text = extras
                    .out_top_txt
                    .get(top_offset + offset)
                    .cloned()
                    .unwrap_or_else(|| format!("token_id:{id}"));
                TopLogprobs {
                    bytes: Some(text.as_bytes().to_vec()),
                    token: text,
                    logprob,
                }
            })
            .collect();
        top_offset = top_offset.saturating_add(top_len);
        content.push(ChatCompletionTokenLogprob {
            bytes: Some(token.as_bytes().to_vec()),
            token,
            logprob,
            token_id: u32::try_from(token_id).ok(),
            top_logprobs,
        });
    }
    ChatChoiceLogprobs {
        content: Some(content),
        refusal: None,
    }
}

/// The output parser and scheduler reasoning requirement for a rendered prompt.
/// An open `qwen3` suffix means generation starts inside reasoning. The
/// scheduler uses that disposition for token accounting and to defer any
/// structured-output grammar until the reasoning close.
pub(in crate::api_server) fn reasoning_for_prompt(
    name: Option<&str>,
    prompt: &str,
) -> (Option<String>, bool) {
    match name {
        Some("qwen3") if prompt.trim_end().ends_with("\x3cthink\x3e") => {
            // Internal selector (see `reasoning::QWEN3_PROMPT_OPENED`): the
            // forced R1 fallback would swallow a genuine tool envelope that
            // arrives without a reasoning close.
            (Some(QWEN3_PROMPT_OPENED.to_owned()), true)
        }
        _ => (name.map(str::to_owned), false),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::super::AppState;
    use super::super::template::ChatFormatter;
    use super::super::test_utils::{
        body_json, chat_submitted, chunk, chunk_counted, mock_scheduler, post_json, senders,
        server_args, take_generate,
    };
    use super::{
        SamplingDefaults, apply_reasoning_overrides, chat_event_stream, chat_image_data,
        chat_image_payload, chat_logprobs, chat_sampling_params, chat_template_tool_declarations,
        merge_template_stops, normalized_chat_messages, resolve_chat_template_kwargs, routes,
        take_body_flag, token_ids_stream_rejection, unary_chat,
    };
    use crate::message::config::{ModelConfig, ServerArgs};
    use crate::message::request::RequestKind;
    use crate::message::request::{HeapBytes, MAX_BROADCAST_CLONE_BYTES, check_broadcast_budget};
    use crate::message::response::{ChunkEvent, ResponseItem};
    use crate::utils::error::Error;

    /// Exactly what the route does with the packed payload before submitting.
    fn chat_over_budget(per_choice: usize, choices: usize) -> Option<String> {
        check_broadcast_budget(per_choice, choices, "image_data")
            .err()
            .map(|error| error.to_string())
    }
    use super::TemplatedChatRequest;
    use crate::api_server::guard::AbortGuard;
    use crate::message::config::DefaultSamplingParams;
    use crate::message::response::ChunkExtras;
    use crate::tokenizer_manager::wiring::{AbortSource, Senders, TmEvent};
    use axum::http::StatusCode;
    use dynamo_protocols::types::{CreateChatCompletionRequest, Stop};
    use futures::StreamExt;
    use serde_json::{Map, Value};
    use sglang_mm::driver::MAX_ITEMS_PER_REQUEST;
    use std::path::Path;
    use std::sync::Arc;

    fn request() -> CreateChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
    }

    /// Python `to_sampling_params` priority: user value > model generation
    /// config (`--sampling-defaults model`) > OpenAI terminal default.
    #[test]
    fn sampling_defaults_follow_python_priority_chain() {
        let model = DefaultSamplingParams {
            temperature: Some(0.6),
            top_p: Some(0.9),
            top_k: Some(20),
            ..Default::default()
        };
        // Omitted → model defaults, not the 1.0 OpenAI terminals.
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&model),
            None,
        )
        .unwrap();
        assert_eq!(sampling.temperature, 0.6);
        assert_eq!(sampling.top_p, 0.9);
        // The generation config's top_k (the real Orca sets 20) carries —
        // without it this route would sample the whole vocabulary the
        // checkpoint was not tuned for.
        assert_eq!(sampling.top_k, 20);
        // Explicit request values win. `Option<f32>` loses precision in f64 —
        // compare with tolerance.
        let mut request = request();
        request.temperature = Some(0.2);
        request.top_p = Some(0.5);
        let sampling = chat_sampling_params(
            &request,
            &SamplingDefaults::CHAT.with_model_defaults(&model),
            None,
        )
        .unwrap();
        assert!((sampling.temperature - 0.2).abs() < 1e-6);
        assert!((sampling.top_p - 0.5).abs() < 1e-6);
        // An explicit request top_k wins over the generation config, and no
        // value on either side leaves the -1 "disable" sentinel (which
        // post_init maps to the whole vocabulary — Python
        // `_DEFAULT_SAMPLING_PARAMS`).
        let sampling = chat_sampling_params(
            &request,
            &SamplingDefaults::CHAT.with_model_defaults(&model),
            Some(40),
        )
        .unwrap();
        assert_eq!(sampling.top_k, 40);
        let sampling = chat_sampling_params(&request, &SamplingDefaults::CHAT, None).unwrap();
        assert_eq!(sampling.top_k, crate::message::sampling::TOP_K_DISABLED);
    }

    /// `--sampling-defaults openai` resolves an empty model-config slice, so the
    /// conversion falls back to the OpenAI terminal defaults.
    #[test]
    fn sampling_defaults_fall_back_to_openai_terminals_in_openai_mode() {
        let openai_mode = DefaultSamplingParams::default();
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&openai_mode),
            None,
        )
        .unwrap();
        assert_eq!(sampling.temperature, 1.0);
        assert_eq!(sampling.top_p, 1.0);
    }

    /// Python `_apply_conversation_template`: template `stop_str` first, then
    /// the request's own stops.
    #[test]
    fn template_stops_merge_before_request_stops() {
        let chatml = super::super::template::builtin_template("chatml").unwrap();
        let formatter = super::super::ChatFormatter::Legacy(Box::new(
            super::super::template::LegacyFormatter { spec: chatml },
        ));
        assert_eq!(
            formatter.stop_strs(),
            Some(crate::message::types::OneOrMany::Many(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into()
            ]))
        );
        // No request stop → the template's delimiters alone.
        let mut req = request();
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into()
            ]))
        );
        // A string request stop appends as one entry.
        let mut req = request();
        req.stop = Some(Stop::String("<stop>".into()));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into(),
                "<stop>".into()
            ]))
        );
        // A list request stop extends the list.
        let mut req = request();
        req.stop = Some(Stop::StringArray(vec!["a".into(), "b".into()]));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into(),
                "a".into(),
                "b".into()
            ]))
        );
        // Token-id stops cannot be merged (Python has no such field) — kept alone.
        let mut req = request();
        req.stop = Some(Stop::TokenIdArray(vec![2, 3]));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(req.stop, Some(Stop::TokenIdArray(vec![2, 3])));
    }

    /// The HuggingFace renderer carries no template stops (Python's jinja path
    /// keeps only the request's stops), so the request is left unchanged.
    #[test]
    fn huggingface_formatter_leaves_request_stops_alone() {
        let mut req = request();
        req.stop = Some(Stop::String("x".into()));
        // A prompt formatter is not constructible here without a tokenizer; the
        // empty-legacy-spec twin proves the merge is formatter-gated, and the
        // `HuggingFace` arm returns `None` by construction (see `stop_strs`).
        let legacy = super::super::ChatFormatter::Legacy(Box::new(
            super::super::template::LegacyFormatter {
                spec: super::super::template::LegacySpec::default(),
            },
        ));
        assert!(legacy.stop_strs().is_none());
        merge_template_stops(&mut req, &legacy);
        assert_eq!(req.stop, Some(Stop::String("x".into())));
    }

    /// A request with no `max_tokens`/`max_completion_tokens` stays unbounded —
    /// no terminal default is imposed.
    #[test]
    fn chat_without_a_token_limit_stays_unbounded() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        assert_eq!(
            chat_sampling_params(&request, &SamplingDefaults::CHAT, None)
                .unwrap()
                .max_new_tokens,
            None
        );
    }

    /// Two ordered images with interleaved text, straight off the OpenAI wire
    /// shape: the sources come back in placeholder order, text parts ignored.
    #[test]
    fn chat_image_data_keeps_interleaved_order() {
        let png = "data:image/png;base64,iVBORw0KGgo=";
        let jpeg = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
        let messages = serde_json::json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "before"},
                {"type": "image_url", "image_url": {"url": jpeg}},
                {"type": "text", "text": "between"},
                {"type": "image_url", "image_url": {"url": png, "detail": "high"}},
                {"type": "text", "text": "after"}
            ]
        }]);
        assert_eq!(chat_image_data(&messages).unwrap(), vec![jpeg, png]);

        // A plain string turn and an image-free multi-turn conversation (tool
        // turns included) carry no images and stay an error-free no-op.
        let text_only = serde_json::json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "content": "42", "tool_call_id": "c1"}
        ]);
        assert!(chat_image_data(&text_only).unwrap().is_empty());
    }

    /// Anything the pipeline would have to fetch, decode as another media type,
    /// or hang on another mime is rejected at the route, before a token is spent.
    #[test]
    fn chat_image_data_rejects_http_and_other_media() {
        let with =
            |part: serde_json::Value| serde_json::json!([{"role": "user", "content": [part]}]);
        let err = chat_image_data(&with(serde_json::json!(
            {"type": "image_url", "image_url": {"url": "https://x.example/y.png"}}
        )))
        .err()
        .unwrap();
        assert!(err.contains("unsupported image source"), "{err}");

        // Other schemes and mimes are the same rejection; only inline PNG/JPEG
        // survives.
        for url in [
            "http://x/y.png",
            "file:///tmp/y.png",
            "data:image/gif;base64,R0lGOD",
            "data:image/png;charset=utf8,R0lGOD",
            "data:image/png;base64,",
            "iVBORw0KGgo",
        ] {
            let err = chat_image_data(&with(serde_json::json!(
                {"type": "image_url", "image_url": {"url": url}}
            )))
            .err()
            .unwrap();
            assert!(err.contains("unsupported image source"), "{url}: {err}");
        }

        // Non-image media and non-user turns keep the blanket rejection.
        for kind in ["video_url", "input_audio", "audio_url", "file"] {
            let err = chat_image_data(&with(serde_json::json!({"type": kind, kind: {}})))
                .err()
                .unwrap();
            assert!(err.contains("not supported"), "{kind}: {err}");
        }
        let system_image = serde_json::json!([{
            "role": "system",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        }]);
        let err = chat_image_data(&system_image).err().unwrap();
        assert!(err.contains("user messages"), "{err}");
    }

    /// The Froggeric profile the Qwen3.8 Flash-Next configs select, loaded
    /// through the same `--chat-template` file path the server uses, so the
    /// placeholders the route must preserve are the model's real ones rather
    /// than a fixture's approximation of them.
    const FROGGERIC: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../configs/pennyroyal/templates/froggeric-v22.5.jinja"
    );

    fn vision_formatter() -> ChatFormatter {
        // `--chat-template <file>.jinja` still reads a tokenizer config first,
        // so the test supplies the empty one a bare model path would provide.
        let config =
            std::env::temp_dir().join(format!("sglang-chat-image-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&config, "{}").unwrap();
        let formatter = super::super::template::load_chat_formatter(
            Some(config.to_str().unwrap()),
            None,
            Some(FROGGERIC),
        )
        .unwrap();
        std::fs::remove_file(&config).ok();
        formatter
    }

    /// The image placeholder of that template, read back out of its own source:
    /// the single-quoted literal of the image branch that is not the `Picture N`
    /// label. Hardcoding the token here would only ever restate the template.
    fn vision_placeholder() -> String {
        let source = std::fs::read_to_string(FROGGERIC).unwrap();
        let image_branch = source
            .split("item.type == 'image'")
            .nth(1)
            .and_then(|rest| rest.split("item.type == 'video'").next())
            .expect("the template's image branch");
        image_branch
            .split("{{- '")
            .skip(1)
            .filter_map(|rest| rest.split('\'').next())
            .find(|literal| literal.starts_with('<'))
            .expect("the image placeholder literal")
            .to_string()
    }

    /// The served model must be multimodal or the route rejects images: the
    /// scheduler's own config slice is what the route reads.
    fn mm_server_args() -> Arc<ServerArgs> {
        Arc::new(ServerArgs {
            served_model_name: "model".into(),
            model_config: ModelConfig {
                is_multimodal: true,
                ..Default::default()
            },
            ..Default::default()
        })
    }

    /// A real 1x1 PNG, so the payload the route forwards is one a decoder accepts.
    const PNG_1X1: &str = concat!(
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8",
        "z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    );

    /// How long a route test waits for the submission before calling a hang.
    const RECV_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

    async fn assert_reasoning_header(
        path: &'static str,
        body: Value,
        parser: Option<&str>,
        generation_suffix: &str,
        require_reasoning: bool,
    ) {
        let (senders, mock) = mock_scheduler();
        let state = Arc::new(AppState {
            senders,
            response_buf: 8,
            server_args: Arc::new(ServerArgs {
                served_model_name: "model".into(),
                chat_template: Some(FROGGERIC.into()),
                reasoning_parser: parser.map(str::to_owned),
                default_chat_template_kwargs: Some(
                    crate::message::config::DefaultChatTemplateKwargs(penny_defaults()),
                ),
                ..Default::default()
            }),
            chat_formatter: Some(vision_formatter()),
            tokenizer: None,
            response_activity: Default::default(),
        });
        let task = tokio::spawn(async move {
            post_json(super::super::routes().with_state(state), path, body).await
        });
        let (_, _, request) = tokio::time::timeout(RECV_TIMEOUT, take_generate(&mock))
            .await
            .expect("the route must submit a generation request");
        task.abort();

        let prompt = request.text.as_deref().expect("a rendered prompt");
        assert!(prompt.ends_with(generation_suffix), "{prompt}");
        assert_eq!(
            request.sampling_params.json_schema.as_deref(),
            Some(r#"{"type":"object"}"#),
        );
        let bytes = request.encode_header().unwrap();
        let header = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let fields = header.as_array().unwrap();
        assert_eq!(fields[3].as_str(), Some(prompt));
        assert_eq!(fields.len(), 34);
        assert!(
            fields[32].is_nil(),
            "routing_key must precede require_reasoning"
        );
        assert_eq!(fields[33].as_bool(), Some(require_reasoning));
    }

    #[tokio::test]
    async fn chat_reasoning_ingress_uses_the_rendered_generation_suffix() {
        let opened = "<|im_start|>assistant\n<think>\n";
        let closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        for (content, effort, parser, suffix, required) in [
            ("hello", Value::Null, Some("qwen3"), opened, true),
            (
                "literal <think>",
                "none".into(),
                Some("qwen3"),
                closed,
                false,
            ),
            ("<|think_off|>", "high".into(), Some("qwen3"), closed, false),
            ("<|think_on|>", "none".into(), Some("qwen3"), opened, true),
            ("hello", Value::Null, Some("qwen3-thinking"), opened, false),
            ("hello", Value::Null, None, opened, false),
        ] {
            assert_reasoning_header(
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": content}],
                    "reasoning_effort": effort,
                    "response_format": {"type": "json_object"},
                }),
                parser,
                suffix,
                required,
            )
            .await;
        }
    }

    #[tokio::test]
    async fn responses_reasoning_ingress_uses_the_rendered_generation_suffix() {
        let opened = "<|im_start|>assistant\n<think>\n";
        let closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        for (content, effort, suffix, required) in [
            ("hello", "high", opened, true),
            ("literal <think>", "none", closed, false),
            ("<|think_off|>", "high", closed, false),
            ("<|think_on|>", "none", opened, true),
        ] {
            assert_reasoning_header(
                "/v1/responses",
                serde_json::json!({
                    "model": "model",
                    "input": content,
                    "reasoning": {"effort": effort},
                    "text": {"format": {"type": "json_object"}},
                }),
                Some("qwen3"),
                suffix,
                required,
            )
            .await;
        }
    }

    async fn submit_image_chat(body: Value) -> Box<super::GenerateRequest> {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let state = Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: tm_tx,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: mm_server_args(),
            chat_formatter: Some(vision_formatter()),
            tokenizer: None,
            response_activity: Default::default(),
        });
        let task = tokio::spawn(post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            body,
        ));

        let intake = tokio::time::timeout(RECV_TIMEOUT, tm_rx.recv_async())
            .await
            .expect("the route submits or the test hangs")
            .expect("the tm inbox stays open");
        let TmEvent::Intake(request) = intake else {
            panic!("chat must submit a request");
        };
        let RequestKind::Generate(generated) = request.kind else {
            panic!("chat must submit a generate request");
        };
        // Nothing answers the choice, so stop the handler now that the payload
        // is in hand.
        task.abort();
        generated
    }

    /// The route lowering of a real typed Chat request: the rendered prompt
    /// keeps the template's image placeholders — interleaved with the text
    /// parts, in order, one per image — and the scheduler payload carries the
    /// same sources in `image_data`, exactly as a native `/generate` body would
    /// (not a text-only stand-in), with the earlier tool turn intact.
    #[tokio::test]
    async fn chat_route_submits_images_through_the_native_mm_path() {
        let jpeg = concat!(
            "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQN",
            "DAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEB",
            "AREA/8QAFAABAAAAAAAAAAAAAAAAAAAAAv/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q==",
        );
        let png = PNG_1X1;
        let body = serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "tool", "tool_call_id": "c1", "content": "weather-tool said sunny"},
                {"role": "user", "content": [
                    {"type": "text", "text": "first: "},
                    {"type": "image_url", "image_url": {"url": jpeg}},
                    {"type": "text", "text": " then: "},
                    {"type": "image_url", "image_url": {"url": png, "detail": "high"}}
                ]}
            ]
        });
        let generated = submit_image_chat(body).await;
        let prompt = generated.text.expect("a rendered prompt");
        assert!(prompt.contains("weather-tool said sunny"), "{prompt}");
        let markers: Vec<usize> = prompt
            .match_indices(vision_placeholder().as_str())
            .map(|(index, _)| index)
            .collect();
        assert_eq!(markers.len(), 2, "one placeholder per image: {prompt}");
        assert!(
            markers[0] > prompt.find("first: ").unwrap()
                && markers[0] < prompt.find(" then: ").unwrap()
                && markers[1] > prompt.find(" then: ").unwrap(),
            "placeholders stay where the parts were: {prompt}"
        );

        let mm = generated.mm.expect("images ride the mm path");
        assert!(mm.image_slots.is_none());
        assert!(mm.video_data.is_none() && mm.audio_data.is_none());
        let image_data = mm.image_data.expect("image_data");
        let urls: Vec<&str> = image_data
            .as_array()
            .expect("a list of sources")
            .iter()
            .map(|url| url.as_str().expect("a string source"))
            .collect();
        assert_eq!(urls, vec![jpeg, png], "ordered, unmodified data URLs");
        assert!(generated.skip_special_tokens, "the template owns specials");
    }

    #[tokio::test]
    async fn chat_image_slots_preserve_quoted_markers() {
        let marker = vision_placeholder();
        let image = serde_json::json!({"type": "image_url", "image_url": {"url": PNG_1X1}});
        let code = format!("literal = \"{marker}\"");
        let mut req = submit_image_chat(serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": code}, image,
                {"type": "text", "text": marker}, image,
                {"type": "text", "text": "trailing <|image_pad|>"}
            ]}]
        }))
        .await;
        let work = req.take_mm_work();
        let prompt = work.text.unwrap();
        assert!(prompt.contains(&code));
        assert!(prompt.contains("trailing <|image_pad|>"));
        assert_eq!(prompt.matches(&marker).count(), 4);
        assert_eq!(work.image_slots.unwrap(), [false, true, false, true, false]);

        let mut history = submit_image_chat(serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "user", "content": code},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": [image, {"type": "text", "text": "Read it."}]}
            ]
        }))
        .await;
        let work = history.take_mm_work();
        assert!(work.text.unwrap().contains(&code));
        assert_eq!(work.image_slots.unwrap(), [false, true]);
    }

    /// A text model gets a 400, not a silent downgrade: the scheduler ignores
    /// `image_data` when the served model is not multimodal, so the only
    /// honest answer is a rejection, and it must happen before submission.
    #[tokio::test]
    async fn chat_route_rejects_images_for_a_text_model() {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let state = Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: tm_tx,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: server_args(),
            chat_formatter: Some(vision_formatter()),
            tokenizer: None,
            response_activity: Default::default(),
        });
        let response = post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            serde_json::json!({"model": "model", "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": PNG_1X1}}
            ]}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value = body_json(response).await;
        assert_eq!(
            value["error"]["message"],
            "image content requires a multimodal model"
        );
        assert!(
            tm_rx.try_recv().is_err(),
            "a rejected request never reaches the scheduler"
        );
    }

    /// A normal text request is unaffected: prompt rendered, no mm payload.
    #[tokio::test]
    async fn chat_route_leaves_a_text_request_mm_free() {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let state = Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: tm_tx,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: mm_server_args(),
            chat_formatter: Some(vision_formatter()),
            tokenizer: None,
            response_activity: Default::default(),
        });
        let task = tokio::spawn(post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            serde_json::json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]}),
        ));
        let intake = tokio::time::timeout(RECV_TIMEOUT, tm_rx.recv_async())
            .await
            .expect("the route submits or the test hangs")
            .expect("the tm inbox stays open");
        let TmEvent::Intake(request) = intake else {
            panic!("chat must submit a request");
        };
        task.abort();
        let RequestKind::Generate(generated) = request.kind else {
            panic!("chat must submit a generate request");
        };
        assert!(generated.text.as_deref().unwrap().contains("hi"));
        assert!(generated.mm.is_none(), "a text turn gets no mm payload");
    }

    /// Parallel choices broadcast the packed media, so they pay the native
    /// broadcast budget — the same ceiling, the same heap walk, no new knob.
    /// Bounded on purpose: a small payload times enough choices trips it, so the
    /// test never has to allocate the 64 MiB itself.
    #[test]
    fn image_choices_pay_the_native_broadcast_budget() {
        let images = vec!["u".repeat(1 << 12), "v".repeat(1 << 12)];
        let payload = chat_image_payload(&images).expect("both sources pack");
        let per_choice = payload.heap_bytes();
        // The shared walk, not a route-side estimate.
        assert!(per_choice >= 1 << 13);

        // One choice is not a broadcast, so it is never charged at all.
        assert!(chat_over_budget(per_choice, 1).is_none());
        // The largest number of copies that still fits, and one more past it:
        // the ceiling is the native "MAX_BROADCAST_CLONE_BYTES", quoted not re-derived.
        let fits = MAX_BROADCAST_CLONE_BYTES / per_choice;
        assert!(chat_over_budget(per_choice, fits).is_none());
        let message = chat_over_budget(per_choice, fits + 2).expect("extra copies overflow");
        assert!(message.contains("image_data"), "{message}");
        assert!(message.contains("broadcast"), "{message}");
    }

    /// The item budget is admission, not a worker error: one request carrying a
    /// source past the pipeline constant is a 400 with nothing submitted, so no
    /// render, no decode, no stream. Sized off the constant, so the payload the
    /// test builds stays tiny.
    #[tokio::test]
    async fn chat_route_rejects_too_many_images_before_submitting() {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let state = Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: tm_tx,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: mm_server_args(),
            chat_formatter: Some(vision_formatter()),
            tokenizer: None,
            response_activity: Default::default(),
        });
        let images: Vec<serde_json::Value> = (0..=MAX_ITEMS_PER_REQUEST)
            .map(|index| {
                serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:image/png;base64,AA{index}=")}
                })
            })
            .collect();
        // Bounded, and asked for the two shapes that would make an accidental
        // admission hang rather than fail: a stream this test never drains, and
        // two choices, so a missed cap would park on a responder that does not
        // exist instead of returning 200.
        let response = tokio::time::timeout(
            RECV_TIMEOUT,
            post_json(
                routes().with_state(state),
                "/v1/chat/completions",
                serde_json::json!({"model": "model", "stream": true, "n": 2,
                                  "messages": [{"role": "user", "content": images}]}),
            ),
        )
        .await
        .expect("bounded admission");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value = body_json(response).await;
        assert_eq!(
            value["error"]["message"],
            format!("multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items")
        );
        assert!(
            tm_rx.try_recv().is_err(),
            "an over-budget request never reaches the scheduler"
        );
    }

    #[test]
    fn chat_logprobs_use_dynamo_wire_types() {
        let extras = ChunkExtras {
            out_lp_val: vec![-0.25],
            out_lp_idx: vec![7],
            out_lp_txt: vec!["x".into()],
            out_top_val: vec![-0.25, -1.0],
            out_top_idx: vec![7, 8],
            out_top_lens: vec![2],
            out_top_txt: vec!["x".into(), "y".into()],
            ..Default::default()
        };
        let logprobs = chat_logprobs(Some(&extras));
        let token = &logprobs.content.unwrap()[0];
        assert_eq!(token.token, "x");
        assert_eq!(token.token_id, Some(7));
        assert_eq!(token.top_logprobs.len(), 2);
        assert_eq!(token.top_logprobs[1].token, "y");
    }

    /// A non-streaming choice with `return_token_ids=true` carries BOTH arrays, as
    /// Python's `ChatCompletionResponseChoice` does: the prompt ids the intake
    /// stage reported and the detok output ids already in hand (stop-trimmed, so
    /// the prompt is never tokenized a second time).
    #[tokio::test]
    async fn unary_chat_returns_prompt_and_response_token_ids() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        let cell = Arc::new(OnceLock::new());
        cell.set(vec![10, 11, 12]).unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            true,
            vec![cell],
        )
        .await;
        let value = body_json(response).await;
        assert_eq!(
            value["choices"][0]["prompt_token_ids"],
            serde_json::json!([10, 11, 12])
        );
        assert_eq!(
            value["choices"][0]["response_token_ids"],
            serde_json::json!([1])
        );
    }

    /// `return_prompt_token_ids=true` alone is the prompt array ONLY: no
    /// `response_token_ids`, and no `token_ids` alias (which the original protocol
    /// explicitly forbids).
    #[tokio::test]
    async fn unary_chat_returns_prompt_token_ids_alone() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        let cell = Arc::new(OnceLock::new());
        cell.set(vec![10, 11]).unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            false,
            vec![cell],
        )
        .await;
        let value = body_json(response).await;
        assert_eq!(
            value["choices"][0]["prompt_token_ids"],
            serde_json::json!([10, 11])
        );
        assert!(value["choices"][0].get("response_token_ids").is_none());
        assert!(value["choices"][0].get("token_ids").is_none());
    }

    /// Each choice gets ITS OWN cell (the arrays are per-choice, in choice order),
    /// and a choice that asked for nothing keeps the shape it had before: no empty
    /// arrays, no `null`s — including when the caller passes no cells at all, the
    /// way the Anthropic adapter does.
    #[tokio::test]
    async fn unary_chat_echoes_ids_choice_by_choice() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        tx1.send(chunk_counted("r1", "Rome", true, 3, 1))
            .await
            .unwrap();
        let first = Arc::new(OnceLock::new());
        first.set(vec![1, 2]).unwrap();
        let second = Arc::new(OnceLock::new());
        second.set(vec![3, 4, 5]).unwrap();

        let response = unary_chat(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            true,
            vec![first, second],
        )
        .await;
        let value = body_json(response).await;
        assert_eq!(
            value["choices"][0]["prompt_token_ids"],
            serde_json::json!([1, 2])
        );
        assert_eq!(
            value["choices"][1]["prompt_token_ids"],
            serde_json::json!([3, 4, 5])
        );
        assert_eq!(
            value["choices"][1]["response_token_ids"],
            serde_json::json!([1])
        );

        let (choice, tx) = chat_submitted(0, "r2");
        tx.send(chunk_counted("r2", "Paris", true, 3, 2))
            .await
            .unwrap();
        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            false,
            Vec::new(),
        )
        .await;
        let value = body_json(response).await;
        assert!(value["choices"][0].get("prompt_token_ids").is_none());
        assert!(value["choices"][0].get("response_token_ids").is_none());
    }

    /// Either flag on a stream is a 400 before submission, with Python's own
    /// message; neither flag (or no stream) is not an error.
    #[test]
    fn token_id_flags_reject_streaming_either_way() {
        assert_eq!(
            token_ids_stream_rejection(true, false, true).unwrap(),
            "return_prompt_token_ids is not supported with streaming. Please set stream=false \
             when using return_prompt_token_ids=true."
        );
        assert_eq!(
            token_ids_stream_rejection(true, true, false).unwrap(),
            "return_token_ids is not supported with streaming on /v1/chat/completions. Please \
             set stream=false when using return_token_ids=true."
        );
        assert!(token_ids_stream_rejection(true, false, false).is_none());
        assert!(token_ids_stream_rejection(false, true, true).is_none());
    }

    /// The flags are this route's own body fields, so they get this route's own
    /// Pydantic-lax-bool reader: absent is false, and what the tagged Python
    /// rejects (`null`, an out-of-set word, a padded string, any other type) is
    /// invalid. Taken, not peeked: the typed parse never sees them.
    #[test]
    fn take_body_flag_follows_pydantic_lax_bools() {
        let mut body = serde_json::json!({
            "flag": true, "word": "yes", "caps": "OFF", "int": 1, "float": 0.0,
            "padded": " true", "maybe": "maybe", "nothing": null, "number": 2,
        });
        assert_eq!(take_body_flag(&mut body, "flag"), Some(true));
        assert_eq!(take_body_flag(&mut body, "word"), Some(true));
        assert_eq!(take_body_flag(&mut body, "caps"), Some(false));
        assert_eq!(take_body_flag(&mut body, "int"), Some(true));
        assert_eq!(take_body_flag(&mut body, "float"), Some(false));
        assert_eq!(take_body_flag(&mut body, "missing"), Some(false));
        assert_eq!(take_body_flag(&mut body, "padded"), None);
        assert_eq!(take_body_flag(&mut body, "maybe"), None);
        assert_eq!(take_body_flag(&mut body, "nothing"), None);
        assert_eq!(take_body_flag(&mut body, "number"), None);
        // Removed, not read: a second look sees the field absent.
        assert_eq!(take_body_flag(&mut body, "flag"), Some(false));
    }

    /// Python's echo is `output_ids_through_stop` — INCLUSIVE of the terminal stop
    /// token — while this build's detok drops that token from `token_ids` and still
    /// counts it. So exactly one id comes back, and only when the ACCUMULATED count
    /// proves the trim and the finish names a token stop: the count is the proof, not
    /// the last id (the same id can repeat), and a string stop has no id to restore.
    #[tokio::test]
    async fn response_token_ids_restore_only_a_trimmed_token_stop() {
        // (frames of (text, ids shipped by detok, ids counted), meta_info `matched`,
        // expected `response_token_ids`). The last frame is the terminal one.
        for (frames, matched, echo) in [
            // Trimmed: 3 ids counted, 2 arrived.
            (
                vec![("Hi", vec![1, 2], 2), ("!", vec![], 1)],
                serde_json::json!(9),
                serde_json::json!([1, 2, 9]),
            ),
            // Trimmed AND the stop repeats the id before it — no last-id dedup.
            (
                vec![("", vec![1, 9, 9], 3), ("!", vec![], 1)],
                serde_json::json!(9),
                serde_json::json!([1, 9, 9, 9]),
            ),
            // Never trimmed: the accumulated counts already agree, so nothing invented.
            (
                vec![("Hi!", vec![1, 2, 9], 3)],
                serde_json::json!(9),
                serde_json::json!([1, 2, 9]),
            ),
            // A string stop is not a token id.
            (
                vec![("Hi", vec![1, 2], 2), ("!", vec![], 1)],
                serde_json::json!("</s>"),
                serde_json::json!([1, 2]),
            ),
        ] {
            let (choice, tx) = chat_submitted(0, "r0");
            let text = frames.iter().map(|(text, _, _)| *text).collect::<String>();
            let counted = frames.iter().map(|(_, _, count)| count).sum::<u64>();
            let last = frames.len() - 1;
            for (index, (text, token_ids, completion_tokens)) in frames.into_iter().enumerate() {
                let reason = serde_json::json!({ "type": "stop", "matched": matched });
                let event = ChunkEvent {
                    rid: "r0".into(),
                    text: text.to_string(),
                    token_ids,
                    completion_tokens,
                    // Only the terminal frame carries one; the fold keeps it.
                    finish_reason: (index == last).then(|| serde_json::from_value(reason).unwrap()),
                    ..Default::default()
                };
                tx.send(if index == last {
                    ResponseItem::Done(event)
                } else {
                    ResponseItem::Frame(event)
                })
                .await
                .unwrap();
            }

            let response = unary_chat(
                vec![choice],
                AbortGuard::new_empty(senders()),
                "chatcmpl-test".into(),
                "model".into(),
                1,
                false,
                None,
                None,
                None,
                true,
                None,
                false,
                true,
                Vec::new(),
            )
            .await;
            let value = body_json(response).await;
            // The echo touches that one array and nothing else: the same text and
            // usage the request would have had without either flag, and no prompt
            // key when the caller handed out no cells.
            assert_eq!(value["choices"][0]["message"]["content"], text);
            assert_eq!(value["usage"]["completion_tokens"], counted);
            assert!(value["choices"][0].get("prompt_token_ids").is_none());
            assert_eq!(value["choices"][0]["response_token_ids"], echo);
        }
    }

    #[tokio::test]
    async fn unary_chat_fans_in_choices_and_usage() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        // Two choices of ONE prompt, each with its own reasoning trace: the cache
        // hit is the prompt's (reported once), the trace is the choice's (summed).
        tx0.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        tx1.send(chunk_counted("r1", "Paris", true, 3, 1))
            .await
            .unwrap();

        let response = unary_chat(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            true,
            false,
            Vec::new(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["choices"][0]["message"]["role"], "assistant");
        assert_eq!(value["choices"][0]["message"]["content"], "Paris");
        assert_eq!(value["choices"][1]["index"], 1);
        assert_eq!(value["usage"]["prompt_tokens"], 5);
        assert_eq!(value["usage"]["completion_tokens"], 2);
        assert_eq!(
            value["usage"]["prompt_tokens_details"]["cached_tokens"], 3,
            "one prompt's cache hit, not one per choice"
        );
        // SGLang's chat usage states the split twice: the OpenAI details object and
        // the top-level field Python's `UsageInfo` always serializes.
        assert_eq!(
            value["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        assert_eq!(value["usage"]["reasoning_tokens"], 3);
    }

    /// Same request, launched without `--enable-cache-report`: the cache hit
    /// disappears from `usage` while the reasoning split stays, which is Python's
    /// split exactly (`_details_if_cached` is gated, `reasoning_tokens` is not).
    #[tokio::test]
    async fn unary_usage_without_cache_report_withholds_only_the_cache_hit() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            false,
            Vec::new(),
        )
        .await;
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(value["usage"]["prompt_tokens_details"].is_null());
        assert_eq!(
            value["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(
            value["usage"]["reasoning_tokens"], 2,
            "gated away is not unstated"
        );
        assert_eq!(
            value["usage"]["total_tokens"], 6,
            "the bill itself never changes"
        );
    }

    #[tokio::test]
    async fn unary_chat_separates_reasoning_content_with_parser_configured() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk(
            "r0",
            "<think>because Paris is famous</think>Paris",
            true,
        ))
        .await
        .unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            Some("deepseek-r1".into()),
            None,
            true,
            None,
            false,
            false,
            Vec::new(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["choices"][0]["message"]["reasoning_content"],
            "because Paris is famous"
        );
        assert_eq!(value["choices"][0]["message"]["content"], "Paris");
        assert!(value["choices"][0]["message"]["reasoning_content"].is_string());
    }

    #[tokio::test]
    async fn streaming_chat_separates_reasoning_into_own_deltas() {
        let (choice, tx) = chat_submitted(0, "r0");
        // Force mode starts in reasoning, so the opener is stripped and the first
        // reasoning fragment streams immediately.
        tx.send(chunk("r0", "<think>be", false)).await.unwrap();
        tx.send(chunk("r0", "cause</think>Par", false))
            .await
            .unwrap();
        tx.send(chunk("r0", "is", true)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            Some("deepseek-r1".into()),
            None,
            None,
            false,
            true,
            None,
            None,
            false,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let first_reasoning: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let second_reasoning: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let content: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        let terminal: serde_json::Value = serde_json::from_str(&frames[4]).unwrap();
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(
            first_reasoning["choices"][0]["delta"]["reasoning_content"],
            "be"
        );
        assert!(first_reasoning["choices"][0]["delta"]["content"].is_null());
        assert_eq!(
            second_reasoning["choices"][0]["delta"]["reasoning_content"],
            "cause"
        );
        assert_eq!(content["choices"][0]["delta"]["content"], "Par");
        assert!(content["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(terminal["choices"][0]["delta"]["content"], "is");
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert_eq!(frames.len(), 7);
    }

    #[tokio::test]
    async fn streaming_chat_emits_role_deltas_usage_and_done() {
        let (choice, tx) = chat_submitted(0, "r0");
        // The counters ride BOTH frames and are cumulative for the request, so a
        // reader that added them per frame would report 3 cached / 4 reasoning here
        // instead of 3 / 3. The hit only appears on the terminal frame, so a reader
        // that latched the first value it saw reports no details at all.
        tx.send(chunk_counted("r0", "Par", false, 0, 1))
            .await
            .unwrap();
        tx.send(chunk_counted("r0", "is", true, 3, 3))
            .await
            .unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(frames.len(), 5);
        let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let delta: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let terminal: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let usage: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert!(role["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(delta["choices"][0]["delta"]["content"], "Par");
        assert!(delta["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(terminal["choices"][0]["delta"]["content"], "is");
        assert!(terminal["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert_eq!(usage["usage"]["completion_tokens"], 2);
        // The usage chunk is terminal-only: no frame before it carried any usage.
        assert!(role["usage"].is_null() && delta["usage"].is_null() && terminal["usage"].is_null());
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"], 3,
            "the terminal frame's cumulative count, not 1 + 3"
        );
        assert_eq!(usage["usage"]["reasoning_tokens"], 3);
        assert_eq!(frames[4], "[DONE]");
    }

    /// `n=2`, and the SECOND choice streams first with a different cache hit: the
    /// prompt is still reported from choice 0 — the canonical choice is fixed before
    /// the first frame arrives — while each choice's own trace counts once.
    #[tokio::test]
    async fn streaming_usage_reports_the_canonical_choice_whatever_the_arrival_order() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");

        let stream = chat_event_stream(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        // The two role frames, then choice 1's content is sent AND consumed while
        // choice 0 has nothing queued at all: the reversal is real arrival order, not
        // two messages sitting in a channel up front.
        for _ in 0..2 {
            assert!(stream.next().await.is_some(), "one role frame per choice");
        }
        tx1.send(chunk_counted("r1", "Berlin", true, 8, 2))
            .await
            .unwrap();
        let early = stream.next().await.expect("choice 1 streams first");
        assert!(early.contains("Berlin"), "{early}");
        tx0.send(chunk_counted("r0", "Paris", true, 3, 1))
            .await
            .unwrap();
        let frames: Vec<String> = stream.collect().await;

        let usage: serde_json::Value = serde_json::from_str(&frames[frames.len() - 2]).unwrap();
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3,
            "choice 0 speaks for the prompt although choice 1 (hit 8) finished first"
        );
        assert_eq!(usage["usage"]["completion_tokens"], 2);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    /// An abort that carries a status code ends the turn with an error frame, but the
    /// step it reported still billed what it produced: the counters fold before the
    /// abort branch, so the requested final usage is the terminal one (2 deltas, cache
    /// hit 3, trace 2), not the values of the last normal frame.
    #[tokio::test]
    async fn streaming_usage_counts_an_aborted_final_step() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Par", false, 1, 1))
            .await
            .unwrap();
        tx.send(ResponseItem::Done(ChunkEvent {
            rid: "r0".into(),
            text: "is".into(),
            token_ids: vec![1],
            prompt_tokens: 5,
            completion_tokens: 1,
            cached_tokens: 3,
            reasoning_tokens: 2,
            finish_reason: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "abort",
                    "status_code": 504,
                    "message": "timed out",
                }))
                .unwrap(),
            ),
            ..Default::default()
        }))
        .await
        .unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let error: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let usage: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        // The error frame stands, and it carries no content of its own.
        assert_eq!(error["error"]["code"], 504, "{error}");
        assert!(error.get("choices").is_none());
        assert_eq!(usage["usage"]["completion_tokens"], 2, "both steps counted");
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(usage["usage"]["reasoning_tokens"], 2);
        assert_eq!(frames[4], "[DONE]");
    }

    /// `continuous_usage_stats` is the request's own choice and does not depend on a
    /// terminal usage frame: the content deltas carry that choice's cumulative
    /// snapshot, the role delta carries none — and neither does a bare finish frame,
    /// whose delta holds no text, reasoning, call fragment or logprobs at all.
    #[tokio::test]
    async fn streaming_continuous_usage_snapshots_deltas_without_a_final_frame() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Par", false, 3, 1))
            .await
            .unwrap();
        tx.send(chunk_counted("r0", "is", false, 3, 3))
            .await
            .unwrap();
        // Terminal, empty: the text is already out, so this step ships a finish only.
        tx.send(chunk_counted("r0", "", true, 3, 3)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            false, // no terminal usage frame
            true,  // …but continuous snapshots were asked for
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(frames.len(), 5, "{frames:?}"); // role, two deltas, finish, [DONE]
        let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let first: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let second: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let finish: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert!(role["usage"].is_null(), "the role frame precedes any usage");
        assert_eq!(first["usage"]["completion_tokens"], 1);
        assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            first["usage"]["completion_tokens_details"]["reasoning_tokens"],
            1
        );
        assert_eq!(first["usage"]["reasoning_tokens"], 1);
        // Cumulative per choice, not per frame: the trace grew to 3, it did not add up.
        assert_eq!(second["usage"]["completion_tokens"], 2);
        assert_eq!(
            second["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        assert_eq!(second["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        // A finish-only frame has no payload, so Python sends no snapshot on it.
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
        assert!(finish["choices"][0]["delta"]["content"].is_null());
        assert!(finish["usage"].is_null(), "no usage on a bare finish frame");
        assert_eq!(frames[4], "[DONE]");
    }

    /// A 503 abort on choice 0 ends the whole turn: the sibling that starts
    /// producing only AFTER the error is neither emitted nor billed, the stream does
    /// not wait for it, the requested usage frame and `[DONE]` still arrive, and the
    /// unfinished sibling is cancelled through the guard.
    #[tokio::test]
    async fn streaming_abort_ends_the_turn_without_billing_a_sibling() {
        let (abort_tx, abort_rx) = flume::unbounded();
        let senders = Senders {
            tok_manager_tx: flume::unbounded().0,
            abort_tx,
            tokenizer_tx: flume::unbounded().0,
            detokenizer_tx: vec![],
        };
        // As the handler does: every submitted rid is armed, and stays armed until it
        // reaches a terminal frame.
        let mut guard = AbortGuard::new(senders, "r0".into());
        guard.arm("r1".into());
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(ResponseItem::Done(ChunkEvent {
            rid: "r0".into(),
            text: "Par".into(),
            token_ids: vec![1],
            prompt_tokens: 5,
            completion_tokens: 1,
            cached_tokens: 3,
            reasoning_tokens: 2,
            finish_reason: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "abort",
                    "status_code": 503,
                    "message": "timed out",
                }))
                .unwrap(),
            ),
            ..Default::default()
        }))
        .await
        .unwrap();

        let stream = chat_event_stream(
            vec![choice0, choice1],
            guard,
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        for _ in 0..2 {
            assert!(stream.next().await.is_some(), "one role frame per choice");
        }
        let error: serde_json::Value =
            serde_json::from_str(&stream.next().await.expect("the error frame")).unwrap();
        assert_eq!(error["error"]["code"], 503, "{error}");
        // The sibling starts only now, with the turn already over.
        tx1.send(chunk_counted("r1", "Berlin", true, 8, 4))
            .await
            .unwrap();

        let rest: Vec<String> = stream.collect().await;
        assert_eq!(
            rest.len(),
            2,
            "usage then DONE, never the sibling: {rest:?}"
        );
        let usage: serde_json::Value = serde_json::from_str(&rest[0]).unwrap();
        assert_eq!(
            usage["usage"]["completion_tokens"], 1,
            "the sibling is not billed"
        );
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(rest[1], "[DONE]");
        let abort = abort_rx.try_recv();
        assert!(
            matches!(&abort, Ok(AbortSource::Guard(rid)) if rid.as_str() == "r1"),
            "the unfinished sibling must be cancelled, not left generating: {abort:?}"
        );
        assert!(
            abort_rx.try_recv().is_err(),
            "exactly one abort: the finished choice was disarmed"
        );
    }

    /// A stream the producer aborts BEFORE any output reports no usage at all: the
    /// aggregate would otherwise be an assertion of zeros built from state that never
    /// saw a request, which `/v1/responses` would then fold in as measured counts. And
    /// an error ENDS the turn: measured counts survive once, no sibling is waited on
    /// or billed, and no content reaches a client that was just told it failed.
    #[tokio::test]
    async fn streaming_error_before_any_output_reports_no_usage() {
        let (choice, tx) = chat_submitted(0, "r0");
        drop(tx);

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        // role, the closed-channel error, DONE — and no usage frame claiming anything.
        assert_eq!(frames.len(), 3, "{frames:?}");
        let truncated: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        assert_eq!(
            truncated["error"]["message"],
            "response truncated before completion"
        );

        // The same for an error item, and a sibling that speaks up afterwards: its
        // counters fold (what the turn really did is kept) while its text is not sent
        // to a client that has already been told the request failed.
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(chunk_counted("r0", "Par", false, 3, 2))
            .await
            .unwrap();
        tx0.send(ResponseItem::Error(Error::Internal("backend died".into())))
            .await
            .unwrap();
        let stream = chat_event_stream(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        for _ in 0..2 {
            assert!(stream.next().await.is_some(), "one role frame per choice");
        }
        // The failed choice's own content reached the client BEFORE the failure.
        let before: serde_json::Value =
            serde_json::from_str(&stream.next().await.expect("content frame")).unwrap();
        assert!(
            serde_json::to_string(&before).unwrap().contains("Par"),
            "pre-failure content still streams: {before}"
        );
        let error: serde_json::Value =
            serde_json::from_str(&stream.next().await.expect("the error frame")).unwrap();
        assert!(
            error["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("backend died")),
            "the reported error is passed through: {error}"
        );
        // The sibling reports only now, after the turn has already failed, and stays
        // alive with a queued frame: the stream must still end at once, and that work
        // must not be billed. (With the sibling silent instead of queued the same
        // holds — the guidance stays at the ONE completion the failed choice produced.)
        tx1.send(chunk_counted("r1", "late", true, 8, 9))
            .await
            .unwrap();
        let rest = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stream.collect::<Vec<String>>(),
        )
        .await
        .expect("the error ends the stream without waiting for the pending sibling");
        assert_eq!(rest.len(), 2, "usage then DONE: {rest:?}");
        assert!(
            !rest[0].contains("late"),
            "no content after the error: {}",
            rest[0]
        );
        let usage: serde_json::Value = serde_json::from_str(&rest[0]).unwrap();
        // The measured counts survive, once: the failed choice's own step, prompt and
        // hit, exactly as it reported them before the error.
        assert_eq!(usage["usage"]["completion_tokens"], 1, "one measured step");
        assert_eq!(usage["usage"]["prompt_tokens"], 5);
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(rest[1], "[DONE]");
    }

    /// A tokenless finish whose only payload is an EMPTY logprobs object is still not
    /// content, so no snapshot rides it; the real logprob flush before it does carry
    /// one.
    #[tokio::test]
    async fn streaming_continuous_usage_ignores_an_empty_logprobs_object() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(ResponseItem::Frame(ChunkEvent {
            rid: "r0".into(),
            text: "a".into(),
            token_ids: vec![1],
            prompt_tokens: 5,
            completion_tokens: 1,
            cached_tokens: 3,
            reasoning_tokens: 1,
            extras: Some(Box::new(ChunkExtras {
                out_lp_val: vec![-0.5],
                out_lp_idx: vec![7],
                ..Default::default()
            })),
            ..Default::default()
        }))
        .await
        .unwrap();
        // Terminal, tokenless, and no new logprob positions at all.
        tx.send(chunk_counted("r0", "", true, 3, 1)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            true, // logprobs requested, so every frame carries a logprobs object
            false,
            true,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let content: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let finish: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        assert_eq!(
            content["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            content["usage"]["completion_tokens"], 1,
            "a real flush snapshots"
        );
        assert_eq!(
            finish["choices"][0]["logprobs"]["content"],
            serde_json::json!([])
        );
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
        assert!(
            finish["usage"].is_null(),
            "an empty logprobs object is not payload"
        );
    }

    /// With a reasoning parser active, a step whose text the parser did not release
    /// still has REAL logprob positions, and they must not be dropped: they ride their
    /// own frame (here the terminal one, so it carries the finish reason too). Python
    /// flushes unattached positions at the end of the step for the same reason.
    #[tokio::test]
    async fn streaming_reasoning_parser_keeps_unattached_logprob_positions() {
        let (choice, tx) = chat_submitted(0, "r0");
        let step = |text: &str, token: i32, done: bool| {
            let output = ChunkEvent {
                rid: "r0".into(),
                text: text.into(),
                token_ids: vec![token],
                prompt_tokens: 5,
                completion_tokens: 1,
                cached_tokens: 3,
                reasoning_tokens: 2,
                extras: Some(Box::new(ChunkExtras {
                    out_lp_val: vec![-0.5],
                    out_lp_idx: vec![token],
                    ..Default::default()
                })),
                finish_reason: done.then(|| {
                    serde_json::from_value(serde_json::json!({"type": "stop", "matched": "x"}))
                        .unwrap()
                }),
                ..Default::default()
            };
            if done {
                ResponseItem::Done(output)
            } else {
                ResponseItem::Frame(output)
            }
        };
        tx.send(step("a", 7, false)).await.unwrap();
        // Terminal step: one token, one logprob, and no text the parser would release.
        tx.send(step("", 8, true)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            true, // logprobs requested
            false,
            false,
            None,
            Some("deepseek-r1".into()),
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let positions: Vec<usize> = frames
            .iter()
            .filter_map(|frame| serde_json::from_str::<serde_json::Value>(frame).ok())
            .filter_map(|frame| {
                frame["choices"][0]["logprobs"]["content"]
                    .as_array()
                    .map(|tokens| tokens.len())
            })
            .collect();
        assert_eq!(
            positions,
            vec![1, 1],
            "both steps reported, none swallowed: {frames:?}"
        );
        let terminal: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            terminal["choices"][0]["logprobs"]["content"][0]["token_id"],
            8
        );
    }

    // ------------------------------------------------------------------
    // `--default-chat-template-kwargs` bridge, exercised on the real
    // Penny profile template (configs/pennyroyal/templates/
    // froggeric-v22.5.jinja). The exact expected prompts are the byte
    // output of the Python chat-template path (HF transformers' Jinja
    // renderer, as driven by `tokenizer.apply_chat_template`); regenerate
    // them with `python scripts/froggeric_render_baseline.py` at the repo
    // root and diff before updating these constants.
    // ------------------------------------------------------------------

    /// The pinned launcher default (`configs/pennyroyal/reasoning-effort.sh`).
    fn penny_defaults() -> Map<String, Value> {
        serde_json::from_value(serde_json::json!({
            "enable_thinking": true,
            "preserve_thinking": true,
            "reasoning_effort": "medium",
        }))
        .unwrap()
    }

    /// The real profile template through the route's own loader (the same
    /// `--chat-template <file.jinja>` path a Penny launch takes). A unique
    /// config dir per call: the suite runs tests in parallel, so a shared
    /// path would let one test truncate another's `tokenizer_config.json`
    /// mid-load (observed as an EOF error under `--test-threads=4`).
    fn froggeric_formatter() -> super::super::ChatFormatter {
        let dir =
            std::env::temp_dir().join(format!("sglang-froggeric-render-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("tokenizer_config.json");
        std::fs::write(&config, r#"{"chat_template": "unused"}"#).unwrap();
        let template = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configs/pennyroyal/templates/froggeric-v22.5.jinja")
            .canonicalize()
            .unwrap();
        super::super::template::load_chat_formatter(config.to_str(), None, template.to_str())
            .unwrap()
    }

    /// What `chat_completions` does with one body: lift the raw
    /// `chat_template_kwargs`, parse the typed request, merge the kwargs,
    /// render.
    fn froggeric_render(body: Value, defaults: Option<&Map<String, Value>>) -> String {
        let mut body = body;
        let mut request_kwargs = match body
            .as_object_mut()
            .and_then(|fields| fields.remove("chat_template_kwargs"))
        {
            None | Some(Value::Null) => None,
            Some(Value::Object(kwargs)) => Some(kwargs),
            Some(_) => panic!("chat_template_kwargs must be an object"),
        };
        if let Some(fields) = body.as_object_mut() {
            apply_reasoning_overrides(fields, &mut request_kwargs).unwrap();
        }
        // Mirror the route: the raw wire `tools` array is the declaration
        // source; the typed list still drives everything else.
        let raw_tools = body.get("tools").cloned();
        let request: CreateChatCompletionRequest = serde_json::from_value(body).unwrap();
        let template_kwargs =
            resolve_chat_template_kwargs(&request, request_kwargs, defaults).unwrap();
        let messages = normalized_chat_messages(&request).unwrap();
        let formatter = froggeric_formatter();
        formatter
            .render(&TemplatedChatRequest {
                request: &request,
                template_kwargs: template_kwargs.into_iter().collect(),
                messages,
                tool_declarations: chat_template_tool_declarations(&request, raw_tools.as_ref()),
            })
            .unwrap()
    }

    /// A plain chat with no per-request kwargs renders with the pinned
    /// defaults (thinking on, medium effort → no effort instruction line).
    #[test]
    fn froggeric_plain_chat_uses_pinned_defaults() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "You are Penny."},
                    {"role": "user", "content": "Hello."}
                ]
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system
You are Penny.<|im_end|>
<|im_start|>user
Hello.<|im_end|>
<|im_start|>assistant
<think>
"
        );
    }

    /// The launcher tier raised (``PENNY_REASONING_EFFORT=xhigh`` rewrites the
    /// pinned default): a plain chat with those defaults must render the
    /// xhigh reasoning instruction — the server-side xhigh default reaches
    /// the template intact, not silently held at medium.
    #[test]
    fn froggeric_pinned_xhigh_default_renders_xhigh() {
        let mut defaults = penny_defaults();
        defaults.insert("reasoning_effort".to_string(), serde_json::json!("xhigh"));
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "You are Penny."},
                    {"role": "user", "content": "Hello."}
                ]
            }),
            Some(&defaults),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nYou are Penny.<|im_end|>\n<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    /// Tool history with explicit overrides: the request's
    /// `chat_template_kwargs` beat the pinned defaults (xhigh effort,
    /// thinking from history dropped), while `enable_thinking` still
    /// comes from the defaults. Exact-text baseline comparison point for
    /// the Python tokenizer.
    #[test]
    fn froggeric_tool_history_with_explicit_overrides() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "Call tools when needed."},
                    {"role": "user", "content": "What is 2+2?"},
                    {
                        "role": "assistant",
                        "content": "The answer is 4.",
                        "reasoning_content": "Adding two small integers.",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": "{\"expression\": \"2+2\"}"
                            }
                        }]
                    },
                    {"role": "tool", "content": "4", "tool_call_id": "call_1"},
                    {"role": "user", "content": "thanks"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "description": "Compute an arithmetic expression.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "expression": {
                                    "description": "The expression to evaluate",
                                    "type": "string"
                                }
                            },
                            "required": ["expression"]
                        }
                    }
                }],
                "chat_template_kwargs": {
                    "reasoning_effort": "xhigh",
                    "preserve_thinking": false
                }
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(prompt, "<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

# Tools

You have access to the following functions:

<tools>
{\"type\": \"function\", \"function\": {\"description\": \"Compute an arithmetic expression.\", \"name\": \"calculator\", \"parameters\": {\"type\": \"object\", \"properties\": {\"expression\": {\"description\": \"The expression to evaluate\", \"type\": \"string\"}}, \"required\": [\"expression\"]}, \"strict\": false}, \"defer_loading\": null}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<think>
Brief explanation of tool call
</think>
<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- You can use the <think></think> block to plan your next tool call OR to synthesize data and formulate your final response to the user.
- ALL explanation and reasoning MUST be placed strictly inside the <think></think> block.
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags.
- If you choose to call a tool, you MUST output the <tool_call> block IMMEDIATELY after thinking, with NO conversational text before it.
- The <tool_call> and <function> tags MUST be at the very beginning of a new line, with NO spaces or indentation before them.
- To call multiple functions, output a separate, completely closed <tool_call></tool_call> block for EACH function. Do NOT nest <tool_call> blocks.
- If you have all necessary data, provide your final answer directly to the user without any tool call.
</IMPORTANT>

Call tools when needed.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
The answer is 4.

<tool_call>
<function=calculator>
<parameter=expression>
2+2
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
4
</tool_response><|im_end|>
<|im_start|>user
thanks<|im_end|>
<|im_start|>assistant
<think>
");
    }

    /// An explicit top-level `reasoning_effort: "none"` normalizes to the
    /// false thinking toggles, which the pinned `enable_thinking: true`
    /// default must not undo; the trailer carries an empty think block.

    /// Two advertised tools and a named `tool_choice`: `_process_messages`
    /// passes the template ONLY the named tool's dump (the full list still
    /// drives sampling/validation). Same expected prompt as the single-tool
    /// case — the second tool must vanish from the rendered section.
    #[test]
    fn froggeric_named_tool_choice_advertises_only_the_named_tool() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "Call tools when needed."},
                    {"role": "user", "content": "What is 2+2?"},
                    {
                        "role": "assistant",
                        "content": "The answer is 4.",
                        "reasoning_content": "Adding two small integers.",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": "{\"expression\": \"2+2\"}"
                            }
                        }]
                    },
                    {"role": "tool", "content": "4", "tool_call_id": "call_1"},
                    {"role": "user", "content": "thanks"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "description": "Compute an arithmetic expression.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "expression": {
                                    "description": "The expression to evaluate",
                                    "type": "string"
                                }
                            },
                            "required": ["expression"]
                        }
                    }
                }, {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Fetch current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        }
                    }
                }],
                "tool_choice": {"type": "function", "function": {"name": "calculator"}},
                "chat_template_kwargs": {
                    "reasoning_effort": "xhigh",
                    "preserve_thinking": false
                }
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"description\": \"Compute an arithmetic expression.\", \"name\": \"calculator\", \"parameters\": {\"type\": \"object\", \"properties\": {\"expression\": {\"description\": \"The expression to evaluate\", \"type\": \"string\"}}, \"required\": [\"expression\"]}, \"strict\": false}, \"defer_loading\": null}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<think>\nBrief explanation of tool call\n</think>\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- You can use the <think></think> block to plan your next tool call OR to synthesize data and formulate your final response to the user.\n- ALL explanation and reasoning MUST be placed strictly inside the <think></think> block.\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags.\n- If you choose to call a tool, you MUST output the <tool_call> block IMMEDIATELY after thinking, with NO conversational text before it.\n- The <tool_call> and <function> tags MUST be at the very beginning of a new line, with NO spaces or indentation before them.\n- To call multiple functions, output a separate, completely closed <tool_call></tool_call> block for EACH function. Do NOT nest <tool_call> blocks.\n- If you have all necessary data, provide your final answer directly to the user without any tool call.\n</IMPORTANT>\n\nCall tools when needed.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\nThe answer is 4.\n\n<tool_call>\n<function=calculator>\n<parameter=expression>\n2+2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n4\n</tool_response><|im_end|>\n<|im_start|>user\nthanks<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert!(prompt.contains("calculator") && !prompt.contains("get_weather"));
    }

    /// A fine-grained numeric effort (the `ReasoningEffortType` float arm)
    /// reaches the template verbatim: lifted before the typed parse (the
    /// Dynamo enum cannot hold it), then carried through the kwargs merge.
    #[test]
    fn froggeric_numeric_effort_reaches_template() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "You are Penny."},
                    {"role": "user", "content": "Hello."}
                ],
                "reasoning_effort": 0.5
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are Penny.<|im_end|>\n<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    /// The whole lift -> typed-parse -> resolve chain for numeric efforts:
    /// the typed field stays unset (no enum 400), the value lands in the
    /// template kwargs, thinking arms, and a kwargs effort still wins.
    #[test]
    fn numeric_effort_survives_the_typed_parse_into_kwargs() {
        for (wire, expected) in [
            (serde_json::json!(0.5), serde_json::json!(0.5)),
            (serde_json::json!("0.5"), serde_json::json!(0.5)),
            (serde_json::json!(0), serde_json::json!(0.0)),
            (serde_json::json!(0.99), serde_json::json!(0.99)),
        ] {
            let mut body = serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": wire
            });
            let mut kwargs = None;
            apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs).unwrap();
            let request: CreateChatCompletionRequest =
                serde_json::from_value(body.clone()).unwrap();
            assert_eq!(
                request.reasoning_effort, None,
                "{wire} must not reach the enum"
            );
            let merged =
                resolve_chat_template_kwargs(&request, kwargs, Some(&penny_defaults())).unwrap();
            assert_eq!(merged.get("reasoning_effort"), Some(&expected));
            assert_eq!(merged.get("thinking"), Some(&serde_json::json!(true)));
        }
        // Explicit kwargs effort wins over the lifted field value (Python pops
        // the kwargs copy over the field).
        let mut body = serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 0.5,
            "chat_template_kwargs": {"reasoning_effort": "high"}
        });
        let mut kwargs = body
            .as_object_mut()
            .and_then(|fields| fields.remove("chat_template_kwargs"))
            .and_then(|value| value.as_object().cloned());
        apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs).unwrap();
        let request: CreateChatCompletionRequest = serde_json::from_value(body).unwrap();
        // The lifted field left the body before the parse, so the typed enum
        // stays unset; the kwargs effort — the one Python assigns to the
        // field — carries into the context regardless.
        assert_eq!(request.reasoning_effort, None);
        let merged =
            resolve_chat_template_kwargs(&request, kwargs, Some(&penny_defaults())).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("high"))
        );
        // A boolean effort stays for the typed parse, which rejects it (both
        // sides 400, as Python's before-validator does).
        let mut body = serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": true
        });
        let mut kwargs = None;
        apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs).unwrap();
        assert!(serde_json::from_value::<CreateChatCompletionRequest>(body).is_err());
    }

    #[test]
    fn froggeric_explicit_effort_none_disables_thinking() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "Hello."}],
                "reasoning_effort": "none"
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>user
Hello.<|im_end|>
<|im_start|>assistant
<think>

</think>

"
        );
    }

    /// `xhigh` (and `max`) survive the Dynamo request type: the locked
    /// `dynamo-protocols` parses and re-serializes them lowercased — no
    /// drop, no reject, no silent fall-back to `medium`.
    #[test]
    fn resolved_kwargs_keep_xhigh_effort_verbatim() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh"
        }))
        .unwrap();
        let merged = resolve_chat_template_kwargs(&request, None, Some(&penny_defaults())).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("xhigh"))
        );
        // An explicit effort sets the thinking toggles; unrelated defaults
        // still fill the gaps.
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(true)));
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );
        assert_eq!(
            merged.get("preserve_thinking"),
            Some(&serde_json::json!(true))
        );
    }

    /// The full precedence chain against the pinned defaults.
    #[test]
    fn resolved_kwargs_follow_python_precedence() {
        let defaults = penny_defaults();
        let base = serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        });

        // No request input at all → defaults verbatim (the pinned medium).
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let merged = resolve_chat_template_kwargs(&request, None, Some(&defaults)).unwrap();
        assert_eq!(merged, defaults);

        // A request kwarg overrides its default key-for-key.
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"preserve_thinking": false})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("preserve_thinking"),
            Some(&serde_json::json!(false))
        );
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );

        // `reasoning_effort` in the kwargs wins over the explicit field
        // (`_convert_to_internal_request` pops it first).
        let mut with_effort_field = base.clone();
        with_effort_field
            .as_object_mut()
            .unwrap()
            .insert("reasoning_effort".into(), serde_json::json!("low"));
        let request: CreateChatCompletionRequest =
            serde_json::from_value(with_effort_field).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"reasoning_effort": "high"})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("high"))
        );

        // An explicit field beats the default effort (request-first), and
        // sets the thinking toggles.
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "minimal"
        }))
        .unwrap();
        let merged = resolve_chat_template_kwargs(&request, None, Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("minimal"))
        );
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );

        // A JSON-null effort is "not set" → the default fills it.
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"reasoning_effort": null})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("medium"))
        );

        // A lone bool toggle mirrors to its sibling key and the default
        // cannot override the mirrored value.
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"thinking": false})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(false)));
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(false))
        );

        // Normalization never overwrites a toggle the request chose: effort
        // "none" leaves an explicit enable_thinking=true in place (the
        // template's own effort gate still turns thinking off).
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": true}
        }))
        .unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"enable_thinking": true})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(false)));
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("none"))
        );
    }

    /// Without a server default (no `--default-chat-template-kwargs`) the
    /// request kwargs pass through untouched apart from the effort
    /// normalization the Python request type itself applies.
    #[test]
    fn resolved_kwargs_without_server_defaults() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh"
        }))
        .unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"tool_call_format": "json"})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), None).unwrap();
        assert_eq!(
            merged.get("tool_call_format"),
            Some(&serde_json::json!("json"))
        );
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("xhigh"))
        );
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(true)));
    }

    /// A `reasoning` dict drives the effort/toggles exactly like
    /// `protocol.normalize_reasoning_inputs` before the typed parse.
    #[test]
    fn reasoning_dict_matches_python_before_parse() {
        let apply = |body: Value| {
            let mut body = body;
            let mut kwargs = body
                .as_object_mut()
                .and_then(|fields| fields.remove("chat_template_kwargs"))
                .and_then(|value| value.as_object().cloned());
            let outcome = apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs);
            let effort = body
                .as_object_mut()
                .and_then(|fields| fields.remove("reasoning_effort"));
            (outcome, effort, kwargs)
        };
        // Nested effort overrides the top-level field; nested "none" beats a
        // sibling "xhigh" and disables thinking (review 1 point 3).
        let (outcome, effort, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh",
            "reasoning": {"effort": "none"}
        }));
        assert!(outcome.is_ok());
        assert_eq!(effort, Some(serde_json::json!("none")));
        assert_eq!(
            kwargs.unwrap().get("thinking"),
            Some(&serde_json::json!(false))
        );
        // An alias key and a numeric-string effort coerce like Python
        // (`float(effort)`) and then lift: the fine-grained value leaves the
        // body for the template kwargs (the typed enum cannot hold it, and
        // Python carries floats to the template), with thinking armed.
        let (outcome, effort, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"reasoning_effort": "0.5"}
        }));
        assert!(outcome.is_ok());
        assert_eq!(effort, None);
        let kwargs = kwargs.unwrap();
        assert_eq!(
            kwargs.get("reasoning_effort"),
            Some(&serde_json::json!(0.5))
        );
        assert_eq!(kwargs.get("thinking"), Some(&serde_json::json!(true)));
        // Out of the `[0.0, 0.99]` range (pydantic `confloat`) rejects.
        let (outcome, _, _) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 1.5
        }));
        assert!(outcome.unwrap_err().contains("[0.0, 0.99]"));
        // No effort anywhere, but `enabled` (string coercion) arms thinking.
        let (outcome, effort, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"enabled": "yes"}
        }));
        assert!(outcome.is_ok());
        assert_eq!(effort, None);
        assert_eq!(
            kwargs.unwrap().get("enable_thinking"),
            Some(&serde_json::json!(true))
        );
        // A request-supplied toggle keeps precedence over the derived one
        // (`ctk.setdefault` in Python).
        let (outcome, _, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "none"},
            "chat_template_kwargs": {"thinking": true}
        }));
        assert!(outcome.is_ok());
        assert_eq!(
            kwargs.unwrap().get("thinking"),
            Some(&serde_json::json!(true))
        );
        // Non-dict `reasoning` is ignored; a present-but-unknown effort is
        // the Python ValueError.
        let (outcome, _, _) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": "xhigh"
        }));
        assert!(outcome.is_ok());
        let (outcome, _, _) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "sideways"}
        }));
        assert!(outcome.unwrap_err().contains("invalid reasoning effort"));
    }

    /// A renderer-owned key in either side of the merge is a 400 naming it —
    /// never a silent override of the real history or tool schemas.
    #[test]
    fn renderer_owned_kwargs_are_rejected() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        for key in [
            "messages",
            "tools",
            "chat_template",
            "add_generation_prompt",
        ] {
            let kwargs: Map<String, Value> =
                serde_json::from_value(serde_json::json!({ (key): [] })).unwrap();
            let error = resolve_chat_template_kwargs(&request, Some(kwargs), None)
                .unwrap_err()
                .to_string();
            assert!(error.contains(key) && error.contains("reserved"), "{error}");
        }
        // A pinned default smuggling one in is refused too (the launch config,
        // not the caller, gets the 400).
        let mut defaults = penny_defaults();
        defaults.insert("messages".to_string(), serde_json::json!([]));
        let error = resolve_chat_template_kwargs(&request, None, Some(&defaults))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("messages") && error.contains("reserved"),
            "{error}"
        );
    }

    /// Python's strict `normalize_assistant_tool_call_arguments`: a string
    /// holding a JSON object is replaced by that object (so the template
    /// renders per-key parameter elements like the Python serving path),
    /// invalid JSON and a parsed non-object are 400s, and a non-string value
    /// passes through untouched.
    #[test]
    fn assistant_history_tool_call_arguments_are_normalized_or_rejected() {
        let history = |arguments: Value| {
            let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calc", "arguments": arguments}
                    }]}
                ]
            }))
            .unwrap();
            normalized_chat_messages(&request)
        };
        let arguments_of =
            |normalized: Value| normalized[1]["tool_calls"][0]["function"]["arguments"].clone();
        assert_eq!(
            arguments_of(history(serde_json::json!("{\"a\": 1}")).unwrap()),
            serde_json::json!({"a": 1})
        );
        assert!(
            history(serde_json::json!("[1, 2]"))
                .unwrap_err()
                .contains("JSON object")
        );
        assert!(
            history(serde_json::json!("nope"))
                .unwrap_err()
                .contains("valid JSON")
        );
        // The Dynamo request type already re-serializes an object sent over
        // the wire back into its canonical string; normalization parses it
        // again, so the template still sees an object.
        assert_eq!(
            arguments_of(history(serde_json::json!({"a": 1})).unwrap()),
            serde_json::json!({"a": 1})
        );
    }
}
