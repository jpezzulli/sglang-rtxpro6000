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
    ChatCompletionResponseMessage, ChatCompletionTokenLogprob, ChatCompletionToolChoiceOption,
    CreateChatCompletionRequest, CreateChatCompletionResponse, CreateChatCompletionStreamResponse,
    FinishReason as OpenAIFinishReason, ResponseFormat, Role, ServiceTier as ChatServiceTier, Stop,
    TopLogprobs,
};
use futures::StreamExt;
use sglang_mm::driver::MAX_ITEMS_PER_REQUEST;
use tokio::sync::{mpsc, oneshot};

use super::super::guard::AbortGuard;
use super::completions::completion_usage;
use super::reasoning::{ReasoningStreamSplitter, split_reasoning_unary};
use super::tools::{
    apply_tool_constraint, chat_delta, chat_finish_reason, dynamo_parser_name, dynamo_tool_choice,
    parse_chat_tool_calls,
};
use super::{
    AppState, ChatFormatter, collect_output, contains_media, error_payload, indexed_decode_stream,
    openai_error, submit_generation, unix_seconds_u32,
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

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<CreateChatCompletionRequest>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(rejection) => {
            return openai_error(StatusCode::BAD_REQUEST, rejection.body_text(), false);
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
    // Python gates the split on `request.separate_reasoning` (default true);
    // the Dynamo request type has no such field, so it is always on when the
    // server was launched with `--reasoning-parser`.
    let reasoning_parser = state.server_args.reasoning_parser.clone();
    let tools = chat_tools(&request);
    let tools_slice = tools.as_deref().unwrap_or_default();

    let (request, prompt) = match prepare_chat_request(&state, request).await {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    let sampling = match chat_sampling(
        &request,
        SamplingDefaults::CHAT,
        parser.as_deref(),
        &tool_choice,
        tools_slice,
        request.parallel_tool_calls,
        &state.server_args,
    ) {
        Ok(sampling) => sampling,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, false);
        }
    };

    let stream = request.stream.unwrap_or(false);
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
    let mut guard = AbortGuard::new_empty(state.senders.clone());
    let mut submitted = Vec::with_capacity(n);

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
        let native = GenerateRequest {
            rid: rid.clone(),
            text: Some(choice_prompt),
            // Rendered templates own their special tokens — the pool must not
            // add another BOS/EOS (Python's `add_special_tokens=False`).
            skip_special_tokens: true,
            // The same `image_data` a native `/generate` call would carry, so the
            // request enters the pipeline through the one door that exists.
            mm: image_data.as_ref().map(chat_mm),
            sampling_params: sampling.clone(),
            stream,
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
            parser,
            reasoning_parser,
            tools,
            stream_tool_choice,
            uses_tool_call_structural_tag,
            parallel_tool_calls,
            service_tier,
            None,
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
pub(super) fn chat_image_data(
    messages: &serde_json::Value,
) -> Result<Vec<String>, String> {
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
fn chat_mm(image_data: &rmpv::Value) -> Box<MmData> {
    Box::new(MmData {
        image_data: Some(image_data.clone()),
        ..Default::default()
    })
}

/// Render the chat template for an OpenAI request, mapping a missing
/// formatter or a render failure to the standard 400. The rendered prompt is
/// submitted as text — the tokenizer pool encodes it (with
/// `skip_special_tokens`, since the template owns its special tokens).
pub(super) async fn prepare_chat_request(
    state: &AppState,
    mut request: CreateChatCompletionRequest,
) -> Result<(CreateChatCompletionRequest, String), Response> {
    let Some(formatter) = state.chat_formatter.clone() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "this model has no usable chat template",
            false,
        ));
    };
    // Template stops first, then the request's own — Python
    // `_apply_conversation_template` (`conv.stop_str` + `request.stop`). A
    // token-id stop cannot be merged into the string list (Python has no such
    // field), so it is kept alone.
    merge_template_stops(&mut request, &formatter);
    let prompt = formatter.render(&request).map_err(|error| {
        openai_error(
            StatusCode::BAD_REQUEST,
            format!("chat template render failed: {error}"),
            false,
        )
    })?;
    Ok((request, prompt))
}

/// The request's function tools as Dynamo definitions — the shape the
/// tool-choice constraint, the unary parser and the streaming jail all take.
/// Shared with `/v1/responses`, which reaches the same parser through the
/// chat request it is translated into.
pub(super) fn chat_tools(request: &CreateChatCompletionRequest) -> Option<Vec<ToolDefinition>> {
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

/// Full sampling resolution for an OpenAI request, mirroring the Python
/// handler: endpoint defaults → tool-choice validation + constraint → clamp.
/// The tool-choice checks run regardless of whether a parser is configured
/// (see `apply_tool_constraint`).
pub(super) fn chat_sampling(
    request: &CreateChatCompletionRequest,
    defaults: SamplingDefaults,
    parser: Option<&str>,
    tool_choice: &DynamoToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
    server_args: &ServerArgs,
) -> Result<SamplingParams, String> {
    let mut sampling = chat_sampling_params(
        request,
        &defaults.with_model_defaults(&server_args.model_config.default_sampling_params),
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

/// Where an omitted `temperature` / `top_p` gets its value. Mirrors Python's
/// `to_sampling_params` priority: user value > model generation_config (when
/// `--sampling-defaults model`) > OpenAI terminal default
/// (`_DEFAULT_SAMPLING_PARAMS`: chat uses 1.0/1.0).
pub(super) struct SamplingDefaults {
    /// Model defaults; `None` when the model config doesn't set them or when
    /// `--sampling-defaults openai` (the Python dump is then empty).
    temperature: Option<f64>,
    top_p: Option<f64>,
    /// OpenAI terminal defaults for chat completions.
    fallback_temperature: f64,
    fallback_top_p: f64,
}

impl SamplingDefaults {
    /// `protocol.py` chat `_DEFAULT_SAMPLING_PARAMS`: temperature 1.0, top_p 1.0.
    pub(super) const CHAT: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        fallback_temperature: 1.0,
        fallback_top_p: 1.0,
    };
    /// `protocol.py` responses `_DEFAULT_SAMPLING_PARAMS`: temperature 0.7,
    /// top_p 1.0 — the terminal defaults `/v1/responses` falls back to.
    pub(super) const RESPONSES: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        fallback_temperature: 0.7,
        fallback_top_p: 1.0,
    };
    /// The resolved model defaults (empty in `--sampling-defaults openai`
    /// mode), which slot between the user's values and the OpenAI terminals.
    pub(super) fn with_model_defaults(mut self, model: &DefaultSamplingParams) -> SamplingDefaults {
        self.temperature = model.temperature;
        self.top_p = model.top_p;
        self
    }
}

#[allow(deprecated)]
pub(super) fn chat_sampling_params(
    request: &CreateChatCompletionRequest,
    defaults: &SamplingDefaults,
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
pub(super) async fn unary_chat(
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
) -> Response {
    let mut choices = Vec::with_capacity(submitted.len());
    let mut prompt_tokens = 0;
    let mut completion_tokens = 0u64;

    for (index, rid, rx) in submitted {
        let output = match collect_output(rx, &mut guard, &rid).await {
            Ok(output) => output,
            Err((status, message)) => {
                return openai_error(status, message, false);
            }
        };

        if prompt_tokens == 0 {
            prompt_tokens = output.prompt_tokens;
        }
        completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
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
        choices.push(ChatChoice {
            index: u32::try_from(index).unwrap_or(u32::MAX),
            message,
            finish_reason,
            logprobs,
        });
    }

    Json(CreateChatCompletionResponse {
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
        )),
    })
    .into_response()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn chat_event_stream(
    submitted: Vec<(usize, Rid, mpsc::Receiver<ResponseItem>)>,
    mut guard: AbortGuard,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    include_usage: bool,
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
) -> impl futures::Stream<Item = String> {
    let count = submitted.len();
    let raw = async_stream::stream! {
        let count = submitted.len();
        let mut rids = Vec::with_capacity(count);
        let mut streams = Vec::with_capacity(count);
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u64;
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
                yield Annotated {
                    data: None,
                    id: None,
                    event: None,
                    comment: None,
                    error: Some(error_payload(StatusCode::INTERNAL_SERVER_ERROR, "response truncated before completion").to_string()),
                };
                continue;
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
                    guard.disarm(&rids[index]);
                    yield Annotated {
                        data: None,
                        id: None,
                        event: None,
                        comment: None,
                        error: Some(error_payload(StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), error.to_string()).to_string()),
                    };
                    continue;
                }
                ResponseItem::Control(_) | ResponseItem::Data(_) => continue,
            };
            if let Some((code, message)) = output
                .finish_reason
                .as_ref()
                .and_then(|reason| reason.abort_status())
            {
                yield Annotated {
                    data: None,
                    id: None,
                    event: None,
                    comment: None,
                    error: Some(error_payload(StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), message).to_string()),
                };
                continue;
            }

            if prompt_tokens == 0 {
                prompt_tokens = output.prompt_tokens;
            }
            completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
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
            for choice in emitted {
                yield Annotated {
                    data: Some(CreateChatCompletionStreamResponse {
                        id: response_id.clone(),
                        choices: vec![choice],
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
        }

        if include_usage {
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
        futures::pin_mut!(parsed);
        while let Some(mut item) = parsed.next().await {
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
                yield error;
            }
        }
        yield "[DONE]".to_string();
    }
}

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

#[cfg(test)]
mod tests {
    use super::super::AppState;
    use super::super::template::ChatFormatter;
    use super::super::test_utils::{
        body_json, chat_submitted, chunk, post_json, senders, server_args,
    };
    use super::{
        SamplingDefaults, chat_event_stream, chat_image_data, chat_image_payload, chat_logprobs,
        chat_sampling_params, merge_template_stops, routes, unary_chat,
    };
    use crate::message::config::{ModelConfig, ServerArgs};
    use crate::message::request::RequestKind;
    use crate::message::request::{MAX_BROADCAST_CLONE_BYTES, HeapBytes, check_broadcast_budget};

    /// Exactly what the route does with the packed payload before submitting.
    fn chat_over_budget(per_choice: usize, choices: usize) -> Option<String> {
        check_broadcast_budget(per_choice, choices, "image_data")
            .err()
            .map(|error| error.to_string())
    }
    use crate::tokenizer_manager::wiring::{Senders, TmEvent};
    use std::sync::Arc;
    use sglang_mm::driver::MAX_ITEMS_PER_REQUEST;
    use crate::api_server::guard::AbortGuard;
    use crate::message::config::DefaultSamplingParams;
    use crate::message::response::ChunkExtras;
    use axum::http::StatusCode;
    use dynamo_protocols::types::{CreateChatCompletionRequest, Stop};
    use futures::StreamExt;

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
            ..Default::default()
        };
        // Omitted → model defaults, not the 1.0 OpenAI terminals.
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&model),
        )
        .unwrap();
        assert_eq!(sampling.temperature, 0.6);
        assert_eq!(sampling.top_p, 0.9);
        // Explicit request values win. `Option<f32>` loses precision in f64 —
        // compare with tolerance.
        let mut request = request();
        request.temperature = Some(0.2);
        request.top_p = Some(0.5);
        let sampling = chat_sampling_params(
            &request,
            &SamplingDefaults::CHAT.with_model_defaults(&model),
        )
        .unwrap();
        assert!((sampling.temperature - 0.2).abs() < 1e-6);
        assert!((sampling.top_p - 0.5).abs() < 1e-6);
    }

    /// `--sampling-defaults openai` resolves an empty model-config slice, so the
    /// conversion falls back to the OpenAI terminal defaults.
    #[test]
    fn sampling_defaults_fall_back_to_openai_terminals_in_openai_mode() {
        let openai_mode = DefaultSamplingParams::default();
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&openai_mode),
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
            chat_sampling_params(&request, &SamplingDefaults::CHAT)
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
        let with = |part: serde_json::Value| {
            serde_json::json!([{"role": "user", "content": [part]}])
        };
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
        let config = std::env::temp_dir()
            .join(format!("sglang-chat-image-{}.json", uuid::Uuid::new_v4()));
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

    /// The route lowering of a real typed Chat request: the rendered prompt
    /// keeps the template's image placeholders — interleaved with the text
    /// parts, in order, one per image — and the scheduler payload carries the
    /// same sources in `image_data`, exactly as a native `/generate` body would
    /// (not a text-only stand-in), with the earlier tool turn intact.
    #[tokio::test]
    async fn chat_route_submits_images_through_the_native_mm_path() {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let jpeg = concat!(
            "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQN",
            "DAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEB",
            "AREA/8QAFAABAAAAAAAAAAAAAAAAAAAAAv/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q==",
        );
        let png = PNG_1X1;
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
            response_activity: Default::default(),
        });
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

    #[tokio::test]
    async fn unary_chat_fans_in_choices_and_usage() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(chunk("r0", "Paris", true)).await.unwrap();
        tx1.send(chunk("r1", "Paris", true)).await.unwrap();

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
            None,
            Some("deepseek-r1".into()),
            None,
            None,
            false,
            true,
            None,
            None,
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
        tx.send(chunk("r0", "Par", false)).await.unwrap();
        tx.send(chunk("r0", "is", true)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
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
        assert_eq!(frames[4], "[DONE]");
    }
}
