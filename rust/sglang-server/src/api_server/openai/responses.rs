//! OpenAI Responses endpoint (`POST /v1/responses`) — stateless, over the
//! chat path.
//!
//! The request is translated into the chat-completions request this same
//! server would answer (`plan`), then runs through the *same* pipeline the
//! chat route uses: [`prepare_chat_request`] for the template render, the
//! shared [`chat_sampling`] resolution (tool-choice constraint included), one
//! [`submit_generation`] per turn, and the chat route's own pieces after that —
//! [`chat_event_stream`] (tool-call jail included) for a stream, and for a
//! unary turn the same fold plus the same reasoning split and
//! [`parse_chat_tool_calls`], so none of those are a second copy. The
//! abort-on-disconnect guard is chat's, so a dropped Responses stream aborts
//! like a dropped chat stream. What is added here is the wire translation
//! (Responses input items → chat messages, the reply / chunk stream →
//! Responses output items / event sequence) and the termination status: the
//! chat wire maps a scheduler abort onto `stop` and lets a parsed call hide
//! `length`, so the raw kind crosses on a side channel instead and decides
//! `completed` / `incomplete` / `failed`. The chat reply itself is unchanged.
//!
//! # Statelessness
//!
//! There is no response store, so the sequence is complete on return: `store`
//! must read as false, and every option that only means something with a
//! store (`previous_response_id`, `background`, `truncation: "auto"`,
//! `include`, `prompt`) is refused with a 400 rather than ignored — as is any
//! parameter this layer does not implement, so a request can never quietly
//! mean something other than what it said. `GET /v1/responses/{id}` and
//! `POST /v1/responses/{id}/cancel` therefore do not exist here. Two places
//! follow the client library rather than the local model: `reasoning.effort`
//! stays effective on the model request for every value this build accepts but
//! only echoes the four the SDK's enum knows (a reply carrying `xhigh` fails
//! client-side response validation), and a tool result carrying media is refused
//! where a content part with media is, since a `tool` message has nowhere to
//! put it.
//!
//! # Coverage
//!
//! Implemented: string and text-part input, message / `function_call` /
//! `function_call_output` input items, a replayed `reasoning` item (its trace
//! returns as the assistant turn's reasoning content), `instructions` and
//! interleaved `developer` entries (coalesced into one leading system turn),
//! `max_output_tokens`, `reasoning.effort` / `summary`, `text.format` (text,
//! json_object, json_schema), and the callable tool inventory the chat path can
//! actually run: `function`, `custom` and `namespace` tools (see the `tools`
//! submodule), `tool_choice` naming a tool or a namespace member,
//! `parallel_tool_calls`, replayed `function_call` / `custom_tool_call` and their
//! outputs, and unary or streamed text / reasoning / function-call /
//! custom-tool-input output with usage — with the scheduler's own termination as
//! `completed` / `incomplete` / `failed`. Not implemented (all refused by name,
//! never ignored): media content, `include`, logprobs, hosted tools
//! (`web_search`, …), an inline `additional_tools` inventory, and multiple
//! outputs.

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
use dynamo_parsers::{ToolChoice as DynamoToolChoice, ToolDefinition};
use dynamo_protocols::types::CreateChatCompletionRequest;
use futures::{Stream, StreamExt};
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, oneshot};

use self::tools::{
    ToolIdentities, custom_input_is_truncated, declared_tools, decode_custom_tool_input,
    decode_custom_tool_input_prefix, encode_custom_tool_input, replayed_identities,
};
use super::chat::{
    SamplingDefaults, chat_event_stream, chat_sampling, chat_tools, prepare_chat_request,
};
use super::reasoning::split_reasoning_unary;
use super::tools::{dynamo_tool_choice, parse_chat_tool_calls};
use super::{AppState, error_payload, openai_error, submit_generation, unix_seconds_u32};
use crate::api_server::frame::OutputAccumulator;
use crate::api_server::guard::AbortGuard;
use crate::message::ids::Rid;
use crate::message::request::GenerateRequest;
use crate::message::response::{ChunkEvent, ResponseItem};

mod tools;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new().route("/v1/responses", post(create_response))
}

/// Every Responses parameter this route reads. Anything else is a 400 (see the
/// module docs): an ignored parameter is a silently changed request.
const SUPPORTED: [&str; 25] = [
    "background",
    "include",
    "input",
    "instructions",
    "max_output_tokens",
    "metadata",
    "model",
    "parallel_tool_calls",
    "previous_response_id",
    "prompt",
    "prompt_cache_key",
    "reasoning",
    "safety_identifier",
    "service_tier",
    "store",
    "stream",
    "stream_options",
    "temperature",
    "text",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
];

/// A request this layer cannot honour, in the OpenAI error envelope the chat
/// route already answers with (`error_payload`, plus the offending `param`).
struct Failure {
    message: String,
    param: Option<String>,
}

impl Failure {
    fn bad(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            message: message.into(),
            param: param.map(str::to_owned),
        }
    }

    fn respond(self) -> Response {
        let mut payload = error_payload(StatusCode::BAD_REQUEST, self.message);
        payload["error"]["param"] = match &self.param {
            Some(param) => json!(param),
            None => Value::Null,
        };
        (StatusCode::BAD_REQUEST, Json(payload)).into_response()
    }
}

/// The translated turn: the chat request to submit, and everything the
/// response has to echo back on the response object (which every lifecycle
/// event repeats, so it is kept whole) along with the tool bindings that decide
/// how a model-emitted name comes back to the client.
#[derive(Clone)]
struct Plan {
    chat: CreateChatCompletionRequest,
    response_id: String,
    created: u32,
    reasoning_summary: bool,
    echo: Value,
    identities: ToolIdentities,
}

impl Plan {
    /// The `Response` object with its live fields filled in — Python's
    /// `ResponsesResponse` shape.
    fn response(
        &self,
        output: Vec<Value>,
        status: &str,
        usage: Option<&Value>,
        error: Value,
    ) -> Value {
        let mut response = self.echo.clone();
        response["id"] = json!(self.response_id);
        response["object"] = json!("response");
        response["created_at"] = json!(self.created);
        response["output"] = json!(output);
        response["status"] = json!(status);
        response["usage"] = usage.cloned().unwrap_or(Value::Null);
        response["error"] = error;
        response["incomplete_details"] = if status == "incomplete" {
            json!({"reason": "max_output_tokens"})
        } else {
            Value::Null
        };
        response
    }
}

async fn create_response(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(body) => body,
        Err(rejection) => {
            return openai_error(StatusCode::BAD_REQUEST, rejection.body_text(), false);
        }
    };
    let stream = flag(&request, "stream");
    let plan = match plan(&state, &request) {
        Ok(plan) => plan,
        Err(failure) => return failure.respond(),
    };
    create(state, plan, stream).await
}

/// Run one planned turn. `Ok` also carries the refusals this route does not
/// form itself — the chat template gate and the submit 503, which arrive as
/// finished responses and keep their (identical) error envelope.
async fn create(state: Arc<AppState>, plan: Plan, stream: bool) -> Response {
    let mut chat = plan.chat.clone();
    chat.stream = Some(stream);
    let tools = chat_tools(&chat);
    let tool_choice = dynamo_tool_choice(&chat.tool_choice);
    let tools_enabled = tools.as_ref().is_some_and(|tools| !tools.is_empty())
        && tool_choice != DynamoToolChoice::None;
    let parser = tools_enabled
        .then(|| state.server_args.tool_call_parser.clone())
        .flatten();
    if tools_enabled && parser.is_none() {
        return Failure::bad("tool calls require --tool-call-parser", Some("tools")).respond();
    }
    let tools_slice = tools.as_deref().unwrap_or_default();

    let (chat, prompt) = match prepare_chat_request(&state, chat).await {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };
    // Read after the render, so the template layer stays the seam for which
    // reasoning parser a composed prompt asks for.
    let reasoning_parser = super::chat::reasoning_parser_for_prompt(
        state.server_args.reasoning_parser.as_deref(),
        &prompt,
    );
    let sampling = match chat_sampling(
        &chat,
        SamplingDefaults::RESPONSES,
        parser.as_deref(),
        &tool_choice,
        tools_slice,
        chat.parallel_tool_calls,
        None,
        &state.server_args,
    ) {
        Ok(sampling) => sampling,
        Err(message) => return Failure::bad(message, None).respond(),
    };

    let created = plan.created;
    let model = chat.model.clone();
    let parallel_tool_calls = chat.parallel_tool_calls.unwrap_or(true);
    let stream_tool_choice = chat.tool_choice.clone();
    let uses_tool_call_structural_tag = sampling.structural_tag.is_some();
    // One turn, one request: Responses has no `n`, and the store-free
    // sequence has nothing to fan out over.
    let rid = Rid::from_client(&format!("{}-0", plan.response_id));
    let native = GenerateRequest {
        rid: rid.clone(),
        text: Some(prompt),
        // The rendered template owns its special tokens (chat's rule).
        skip_special_tokens: true,
        sampling_params: sampling,
        stream,
        ..Default::default()
    };
    let mut guard = AbortGuard::new_empty(state.senders.clone());
    // `stream: false` here picks only the *error shape*: nothing is committed
    // until the SSE body starts, so a shutdown-state inbox must answer as a
    // plain HTTP 503 rather than the chat route's 200-plus-error-frame rule for
    // a stream already in progress. The submitted request keeps its own stream
    // flag.
    let rx = match submit_generation(&state, native, false, &mut guard).await {
        Ok(rx) => rx,
        Err(response) => return response,
    };
    let turn = (0usize, rid, rx);

    if stream {
        // The chat stream maps the termination onto OpenAI wire values (an abort
        // reads as `stop`, a parsed call hides `length`), so the raw kind rides
        // this side channel instead — read after the stream ends, never waited
        // on: no terminal at all is exactly what a cut stream looks like.
        let (termination_tx, termination_rx) = oneshot::channel();
        let chunks = chat_event_stream(
            vec![turn],
            guard,
            plan.response_id.clone(),
            model,
            created,
            false,
            // The terminal event always carries usage, so the chat stream is
            // asked for it; the Responses reply has no usage-less form.
            true,
            false,
            parser,
            reasoning_parser,
            tools,
            stream_tool_choice,
            uses_tool_call_structural_tag,
            parallel_tool_calls,
            None,
            Some(termination_tx),
            // Responses reports the prompt-cache hit whatever the launcher asked:
            // Python mounts this route with `enable_prompt_tokens_details=True`
            // (`http_server.py`), a separate decision from chat's
            // `--enable-cache-report`. `continuous_usage_stats` is a chat request
            // option this route never forwards.
            true,
        );
        let events = response_events(plan, chunks, Some(termination_rx)).map(|(kind, payload)| {
            Ok::<_, Infallible>(Event::default().event(kind).data(payload.to_string()))
        });
        return Sse::new(events).into_response();
    }

    // Unary: the chat route's own fold, which keeps the *scheduler's* termination
    // — `chat_finish_reason` reports an abort as `stop` and a parsed tool call
    // overwrites `length`, and Responses has a vocabulary for both (`failed`,
    // `incomplete`) that a chat reply has nowhere to carry.
    let (_index, rid, rx) = turn;
    let output = match collect_turn(rx, &mut guard, &rid).await {
        Ok(output) => output,
        Err((status, message)) => {
            return (status, Json(error_payload(status, message))).into_response();
        }
    };
    unary_response(
        &plan,
        output,
        parser,
        reasoning_parser,
        tools,
        parallel_tool_calls,
    )
    .await
}

/// Fold one submitted turn to its terminal output, disarming `guard` on a
/// natural terminal (so a dropped stream still aborts) and leaving an abort in
/// the finish reason rather than converting it to an HTTP error.
async fn collect_turn(
    mut rx: mpsc::Receiver<ResponseItem>,
    guard: &mut AbortGuard,
    rid: &Rid,
) -> Result<ChunkEvent, (StatusCode, String)> {
    let mut accumulator = OutputAccumulator::default();
    let output = loop {
        match rx.recv().await {
            Some(ResponseItem::Frame(output)) => accumulator.fold(&output),
            Some(ResponseItem::Done(output)) => {
                accumulator.fold(&output);
                break accumulator.into_output();
            }
            Some(ResponseItem::Error(error)) => {
                guard.disarm(rid);
                let status = StatusCode::from_u16(error.http_status())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                return Err((status, error.to_string()));
            }
            Some(ResponseItem::Control(_) | ResponseItem::Data(_)) => {}
            None => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "response truncated before completion".into(),
                ));
            }
        }
    };
    guard.disarm(rid);
    Ok(output)
}

/// Translate a Responses request into the chat request that answers it.
fn plan(state: &AppState, request: &Value) -> Result<Plan, Failure> {
    let Some(object) = request.as_object() else {
        return Err(Failure::bad("the request body must be a JSON object", None));
    };
    for key in object.keys() {
        if !SUPPORTED.contains(&key.as_str()) {
            return Err(Failure::bad(
                format!("unsupported Responses API parameter: {key}"),
                Some(key),
            ));
        }
    }
    let model = match request.get("model") {
        None | Some(Value::Null) => state.server_args.served_model_name.clone(),
        Some(Value::String(model)) if model.is_empty() => {
            state.server_args.served_model_name.clone()
        }
        Some(Value::String(model)) if model == &state.server_args.served_model_name => {
            model.clone()
        }
        Some(Value::String(model)) => {
            return Err(Failure::bad(
                format!("The model `{model}` does not exist"),
                Some("model"),
            ));
        }
        Some(_) => return Err(Failure::bad("model must be a string", Some("model"))),
    };

    // Everything below is a store / server-side-state option: with nothing
    // stored, each would silently drop half the request.
    if flag(request, "store") {
        return Err(Failure::bad(
            "the response store is disabled, so responses are not retained: pass store=false",
            Some("store"),
        ));
    }
    if filled(request, "previous_response_id") {
        return Err(Failure::bad(
            "the response store is disabled: pass the whole conversation in `input` instead of previous_response_id",
            Some("previous_response_id"),
        ));
    }
    if flag(request, "background") {
        return Err(Failure::bad(
            "background responses need the response store, which is disabled",
            Some("background"),
        ));
    }
    if filled(request, "prompt") {
        return Err(Failure::bad(
            "stored prompt templates are not supported: send the rendered `input`",
            Some("prompt"),
        ));
    }
    match request.get("truncation") {
        None | Some(Value::Null) | Some(Value::String(_)) => {}
        Some(_) => {
            return Err(Failure::bad(
                "truncation must be a string",
                Some("truncation"),
            ));
        }
    }
    if request
        .get("truncation")
        .and_then(Value::as_str)
        .is_some_and(|truncation| truncation != "disabled")
    {
        return Err(Failure::bad(
            "truncation needs the response store: only \"disabled\" is supported",
            Some("truncation"),
        ));
    }
    match request.get("include") {
        None | Some(Value::Null) => {}
        Some(Value::Array(extra)) if extra.is_empty() => {}
        Some(Value::Array(extra)) => {
            return Err(Failure::bad(
                format!(
                    "include is not supported by the stateless route: {:?}",
                    extra.iter().filter_map(Value::as_str).collect::<Vec<_>>()
                ),
                Some("include"),
            ));
        }
        Some(_) => {
            return Err(Failure::bad(
                "include must be an array of strings",
                Some("include"),
            ));
        }
    }
    if request
        .get("top_logprobs")
        .is_some_and(|value| !value.is_null() && value.as_u64().is_none_or(|count| count != 0))
    {
        return Err(Failure::bad(
            "logprobs are not emitted by the stateless route: omit top_logprobs",
            Some("top_logprobs"),
        ));
    }

    // The tool table is built before the history is translated: a replayed call
    // renders under the same bindings the model is shown, so prompt, named
    // choice, parsed calls and history never disagree on a spelling (Python's
    // `_tool_identities`).
    let declarations = declared_tools(request.get("tools"))?;
    let identities = ToolIdentities::new(&declarations, replayed_identities(request.get("input")));
    let messages = chat_messages(request, &identities)?;
    let max_output_tokens = match request.get("max_output_tokens") {
        None | Some(Value::Null) => None,
        Some(Value::Number(limit)) => match limit.as_u64() {
            Some(0) | None => {
                return Err(Failure::bad(
                    "max_output_tokens must be a positive integer",
                    Some("max_output_tokens"),
                ));
            }
            Some(limit) => Some(limit),
        },
        Some(_) => {
            return Err(Failure::bad(
                "max_output_tokens must be an integer",
                Some("max_output_tokens"),
            ));
        }
    };

    let mut chat = Map::new();
    chat.insert("model".into(), json!(model));
    chat.insert("messages".into(), Value::Array(messages));
    chat.insert("n".into(), json!(1));
    for key in ["temperature", "top_p"] {
        if let Some(value) = request.get(key) {
            chat.insert(key.into(), value.clone());
        }
    }
    if let Some(limit) = max_output_tokens {
        chat.insert("max_completion_tokens".into(), json!(limit));
    }

    // `reasoning.effort` rides the chat request's own reasoning hint;
    // `summary` only changes which Responses events the trace streams as.
    let mut effort = None;
    let mut summary = None;
    let mut reasoning_summary = false;
    if filled(request, "reasoning") {
        let Value::Object(reasoning) = &request["reasoning"] else {
            return Err(Failure::bad(
                "reasoning must be an object",
                Some("reasoning"),
            ));
        };
        for key in reasoning.keys() {
            if !["effort", "summary"].contains(&key.as_str()) {
                return Err(Failure::bad(
                    format!("unsupported reasoning option: {key}"),
                    Some("reasoning"),
                ));
            }
        }
        effort = reasoning
            .get("effort")
            .cloned()
            .filter(|value| !value.is_null());
        summary = reasoning
            .get("summary")
            .cloned()
            .filter(|value| !value.is_null());
        reasoning_summary = summary.is_some();
        if let Some(effort) = &effort {
            // The chat request's own effort vocabulary; a value outside it is
            // refused here so the 400 names `reasoning`, not the whole body.
            const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
            let name = effort.as_str().ok_or_else(|| {
                Failure::bad("reasoning.effort must be a string", Some("reasoning"))
            })?;
            if !EFFORTS.contains(&name) {
                return Err(Failure::bad(
                    format!(
                        "unsupported reasoning.effort {name:?}, expected one of {}",
                        EFFORTS.join(", ")
                    ),
                    Some("reasoning"),
                ));
            }
            chat.insert("reasoning_effort".into(), effort.clone());
        }
    }

    // `text.format` is the chat `response_format` under another shape.
    let mut text = json!({"format": {"type": "text"}});
    if filled(request, "text") {
        let Value::Object(fields) = &request["text"] else {
            return Err(Failure::bad("text must be an object", Some("text")));
        };
        for key in fields.keys() {
            if !["format", "verbosity"].contains(&key.as_str()) {
                return Err(Failure::bad(
                    format!("unsupported text option: {key}"),
                    Some("text"),
                ));
            }
        }
        if fields.get("verbosity").is_some_and(|v| !v.is_null()) {
            return Err(Failure::bad(
                "text.verbosity is not supported",
                Some("text"),
            ));
        }
        let format = fields
            .get("format")
            .cloned()
            .unwrap_or(json!({"type": "text"}));
        let kind = format.get("type").and_then(Value::as_str);
        match kind {
            Some("text") | None => {}
            Some("json_object") => {
                chat.insert("response_format".into(), json!({"type": "json_object"}));
            }
            Some("json_schema") => {
                let schema = format.get("schema").cloned().unwrap_or(json!({}));
                let mut json_schema = Map::new();
                json_schema.insert(
                    "name".into(),
                    format
                        .get("name")
                        .cloned()
                        .unwrap_or_else(|| json!("response")),
                );
                json_schema.insert("schema".into(), schema);
                if let Some(strict) = format.get("strict").cloned().filter(|v| !v.is_null()) {
                    json_schema.insert("strict".into(), strict);
                }
                chat.insert(
                    "response_format".into(),
                    json!({"type": "json_schema", "json_schema": Value::Object(json_schema)}),
                );
            }
            Some(other) => {
                return Err(Failure::bad(
                    format!("text.format type {other:?} is not supported"),
                    Some("text"),
                ));
            }
        }
        text = json!({"format": format});
    }

    let chat_tools = Value::Array(identities.chat_tools(&declarations));
    let mut tool_choice = json!("auto");
    let mut echoed_tool_choice = json!("auto");
    if filled(request, "tool_choice") {
        let (choice, echoed) = chat_tool_choice(&request["tool_choice"], &identities)?;
        tool_choice = choice;
        echoed_tool_choice = echoed;
        // Named before the shared validation sees it, so the refusal names the
        // parameter (`chat_sampling` checks this too, as the backstop).
        chat.insert("tool_choice".into(), tool_choice.clone());
    }
    if filled(request, "tools") {
        chat.insert("tools".into(), chat_tools);
    }
    let parallel_tool_calls = match request.get("parallel_tool_calls") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(parallel)) => *parallel,
        Some(_) => {
            return Err(Failure::bad(
                "parallel_tool_calls must be a boolean",
                Some("parallel_tool_calls"),
            ));
        }
    };
    chat.insert("parallel_tool_calls".into(), json!(parallel_tool_calls));

    let chat: CreateChatCompletionRequest = serde_json::from_value(Value::Object(chat))
        .map_err(|error| Failure::bad(format!("invalid request: {error}"), None))?;

    let echo = json!({
        "model": model,
        "instructions": request
            .get("instructions")
            .filter(|value| !value.is_null())
            .cloned()
            .unwrap_or(Value::Null),
        "max_output_tokens": max_output_tokens,
        "previous_response_id": null,
        // Only the four efforts the OpenAI SDK's `reasoning.effort` enum knows
        // echo back; the rest stay effective on the model request and echo null
        // rather than failing client-side response validation.
        "reasoning": {
            "effort": effort.filter(|effort| {
                ["minimal", "low", "medium", "high"].contains(&effort.as_str().unwrap_or_default())
            }),
            "summary": summary
        },
        "store": false,
        "temperature": chat.temperature,
        "top_p": chat.top_p,
        "text": text,
        "truncation": "disabled",
        "user": request.get("user").cloned().unwrap_or(Value::Null),
        "metadata": request.get("metadata").cloned().unwrap_or(json!({})),
        "parallel_tool_calls": parallel_tool_calls,
        // The Responses form of the choice the client sent (a named call keeps
        // its wire name and namespace), not the flattened chat name the parser
        // was constrained with.
        "tool_choice": echoed_tool_choice,
        "tools": request.get("tools").cloned().unwrap_or_else(|| json!([])),
    });
    Ok(Plan {
        chat,
        response_id: format!("resp_{}", uuid::Uuid::new_v4().simple()),
        created: unix_seconds_u32(),
        reasoning_summary,
        echo,
        identities,
    })
}

fn flag(request: &Value, key: &str) -> bool {
    request.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// A key the request actually carries a value for — an explicit `null` reads
/// as absent, matching an omitted option.
fn filled(request: &Value, key: &str) -> bool {
    request.get(key).is_some_and(|value| !value.is_null())
}

/// Responses input items → chat messages, one turn at a time. Reasoning items
/// are dropped (the trace is not an input to a chat template), a `developer`
/// instruction becomes a system one, and consecutive assistant contributions
/// merge into the single chat message the template expects. A replayed call
/// renders under `identities`, the same table the model's own inventory uses.
fn chat_messages(request: &Value, identities: &ToolIdentities) -> Result<Vec<Value>, Failure> {
    let mut messages = Vec::new();
    match request.get("instructions") {
        None | Some(Value::Null) => {}
        Some(Value::String(instructions)) if instructions.is_empty() => {}
        Some(Value::String(instructions)) => {
            messages.push(json!({"role": "system", "content": instructions}))
        }
        Some(_) => {
            return Err(Failure::bad(
                "instructions must be a string",
                Some("instructions"),
            ));
        }
    }
    match request.get("input") {
        None | Some(Value::Null) => {
            return Err(Failure::bad("input cannot be empty", Some("input")));
        }
        Some(Value::String(text)) if text.is_empty() => {
            return Err(Failure::bad("input cannot be empty", Some("input")));
        }
        Some(Value::String(text)) => messages.push(json!({"role": "user", "content": text})),
        Some(Value::Array(items)) if items.is_empty() => {
            return Err(Failure::bad("input cannot be empty", Some("input")));
        }
        Some(Value::Array(items)) => {
            for item in items {
                messages.extend(input_item(item, identities)?);
            }
        }
        Some(_) => {
            return Err(Failure::bad(
                "input must be a string or a list of input items",
                Some("input"),
            ));
        }
    }
    if messages.is_empty() {
        return Err(Failure::bad("input cannot be empty", Some("input")));
    }
    Ok(coalesce_system_turns(merge_assistant_turns(messages)))
}

/// Most chat templates expect a single leading system turn, and the legacy ones
/// keep only the last system block they see, so `instructions` and every
/// `developer` / `system` item join — in request order — into one system turn at
/// the front while the remaining turns keep their order (Python's
/// `_response_input_history` tail).
fn coalesce_system_turns(messages: Vec<Value>) -> Vec<Value> {
    let mut chunks: Vec<String> = Vec::new();
    let mut turns = Vec::with_capacity(messages.len());
    for message in messages {
        if message.get("role").and_then(Value::as_str) != Some("system") {
            turns.push(message);
            continue;
        }
        let texts = match message.get("content") {
            Some(Value::String(text)) => vec![text.clone()],
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .map(str::to_owned)
                .collect(),
            _ => vec![],
        };
        chunks.extend(texts.into_iter().filter(|text| !text.is_empty()));
    }
    if chunks.is_empty() {
        return turns;
    }
    let mut system = vec![json!({"role": "system", "content": chunks.join("\n\n")})];
    system.append(&mut turns);
    system
}

fn input_item(item: &Value, identities: &ToolIdentities) -> Result<Vec<Value>, Failure> {
    let Value::Object(item) = item else {
        return match item {
            Value::String(text) => Ok(vec![json!({"role": "user", "content": text})]),
            _ => Err(Failure::bad(
                "input items must be objects or strings",
                Some("input"),
            )),
        };
    };
    let kind = item.get("type").and_then(Value::as_str);
    match kind {
        // A replayed trace is not dropped: it rides back as the assistant
        // turn's reasoning content (Python
        // `_normalize_response_message_for_chat`) — summary text when the item
        // carries a summary, else its content text.
        Some("reasoning") => {
            let texts = |field: &str| -> Vec<String> {
                item.get(field)
                    .and_then(Value::as_array)
                    .map(|parts| {
                        parts
                            .iter()
                            .filter_map(|part| part.get("text").and_then(Value::as_str))
                            .filter(|text| !text.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let mut trace = texts("summary");
            if trace.is_empty() {
                trace = texts("content");
            }
            if trace.is_empty() {
                return Ok(vec![]);
            }
            Ok(vec![json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": trace.join("\n"),
            })])
        }
        // A replayed call of either kind is one assistant tool call: the names
        // come back through the same table that advertised them, and a custom
        // tool's freeform input rides as the shim's `input` argument (Python's
        // `_normalize_response_message_for_chat`).
        Some(kind @ ("function_call" | "custom_tool_call")) => {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| {
                    Failure::bad(
                        format!("{kind} must include a non-empty string name."),
                        Some("input"),
                    )
                })?;
            let namespace = match item.get("namespace") {
                None | Some(Value::Null) => None,
                Some(Value::String(namespace)) => Some(namespace.as_str()),
                Some(_) => {
                    return Err(Failure::bad(
                        format!("{kind} namespace must be a string or null."),
                        Some("input"),
                    ));
                }
            };
            // Python's `message.get("call_id") or message.get("id")`: a missing,
            // null or empty `call_id` falls back to the item's own id, and a
            // present one is kept as the call identity its output refers to.
            let call_id = item
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .or_else(|| {
                    item.get("id")
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                })
                .ok_or_else(|| {
                    Failure::bad(format!("{kind} must include a call_id."), Some("input"))
                })?;
            let arguments = if kind == "custom_tool_call" {
                item.get("input")
                    .and_then(Value::as_str)
                    .map(encode_custom_tool_input)
                    .ok_or_else(|| {
                        Failure::bad(
                            "custom_tool_call must include a string input.",
                            Some("input"),
                        )
                    })?
            } else {
                match item.get("arguments") {
                    Some(Value::String(arguments))
                        if matches!(
                            serde_json::from_str::<Value>(arguments),
                            Ok(Value::Object(_))
                        ) =>
                    {
                        arguments.clone()
                    }
                    Some(Value::Object(arguments)) => Value::Object(arguments.clone()).to_string(),
                    _ => "{}".to_owned(),
                }
            };
            Ok(vec![json!({
                "role": "assistant",
                "tool_calls": [{"id": call_id, "type": "function", "function": {
                    "name": identities.model_name(name, namespace), "arguments": arguments,
                }}],
            })])
        }
        Some("function_call_output") | Some("custom_tool_call_output") => {
            let call_id = item
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| {
                    Failure::bad("a tool call output item needs a call_id", Some("input"))
                })?;
            let content = tool_output(item.get("output"))?;
            Ok(vec![json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": content,
            })])
        }
        Some("message") | None => {
            let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
            let role = match role {
                "developer" => "system",
                other => other,
            };
            let content = chat_content(item.get("content"))?;
            let mut message = Map::new();
            message.insert("role".into(), json!(role));
            message.insert("content".into(), content);
            if let Some(name) = item.get("name").cloned().filter(|v| !v.is_null()) {
                message.insert("name".into(), name);
            }
            Ok(vec![Value::Object(message)])
        }
        Some(other) => Err(Failure::bad(
            format!("Unsupported Responses API input item type: {other}"),
            Some("input"),
        )),
    }
}

/// A tool result flattened to the text a chat `tool` message carries (Python's
/// `_flatten_tool_output`). This prototype is text-only, and the tool output has
/// nowhere for media to go, so a media part is refused here rather than dropped
/// on the way to the scheduler.
fn tool_output(output: Option<&Value>) -> Result<Value, Failure> {
    match output {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(text)) => Ok(json!(text)),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str).unwrap_or_default();
                match kind {
                    "input_text" | "output_text" | "text" => {
                        text.push_str(part.get("text").and_then(Value::as_str).unwrap_or_default());
                    }
                    "refusal" => {}
                    "input_image" | "image_url" | "input_audio" | "audio_url" | "video_url"
                    | "input_file" | "file" => {
                        return Err(Failure::bad(
                            "image, audio, video, and file tool output is not supported",
                            Some("input"),
                        ));
                    }
                    other => {
                        return Err(Failure::bad(
                            format!("Unsupported tool output part type: {other}"),
                            Some("input"),
                        ));
                    }
                }
            }
            Ok(json!(text))
        }
        Some(other) => Ok(json!(other.to_string())),
    }
}

fn chat_content(content: Option<&Value>) -> Result<Value, Failure> {
    match content {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(text)) => Ok(json!(text)),
        Some(Value::Array(parts)) => {
            let mut converted = Vec::with_capacity(parts.len());
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str).unwrap_or_default();
                match kind {
                    "input_text" | "output_text" | "text" => converted.push(json!({
                        "type": "text",
                        "text": part.get("text").and_then(Value::as_str).unwrap_or_default(),
                    })),
                    // No refusal channel in a chat request part.
                    "refusal" => {}
                    "input_image" | "image_url" | "input_audio" | "audio_url" | "video_url"
                    | "input_file" | "file" => {
                        return Err(Failure::bad(
                            "image, audio, video, and file message content is not supported",
                            Some("input"),
                        ));
                    }
                    other => {
                        return Err(Failure::bad(
                            format!("Unsupported Responses API content part type: {other}"),
                            Some("input"),
                        ));
                    }
                }
            }
            Ok(Value::Array(converted))
        }
        Some(_) => Err(Failure::bad(
            "message content must be a string or a list of content parts",
            Some("input"),
        )),
    }
}

/// Two assistant contributions of one turn (a commentary message and the calls
/// that follow it) are one chat message, so the template sees a single turn.
fn merge_assistant_turns(messages: Vec<Value>) -> Vec<Value> {
    let mut turns: Vec<Value> = Vec::with_capacity(messages.len());
    for message in messages {
        let assistant = message.get("role").and_then(Value::as_str) == Some("assistant");
        let previous_assistant = turns
            .last()
            .is_some_and(|last| last.get("role").and_then(Value::as_str) == Some("assistant"));
        if !(assistant && previous_assistant) {
            turns.push(message);
            continue;
        }
        let Some(previous) = turns.last_mut().and_then(Value::as_object_mut) else {
            turns.push(message);
            continue;
        };
        let Value::Object(incoming) = message else {
            continue;
        };
        merge_assistant_content(previous, &incoming);
    }
    turns
}

/// Python's `_merge_consecutive_assistant_messages`: one turn's text joins with
/// a blank line (parts concatenate as parts), the trace likewise, and the calls
/// append.
fn merge_assistant_content(previous: &mut Map<String, Value>, incoming: &Map<String, Value>) {
    for key in ["content", "reasoning_content"] {
        let Some(text) = incoming.get(key).filter(|value| !value.is_null()) else {
            continue;
        };
        match previous.get_mut(key) {
            Some(existing @ (Value::String(_) | Value::Array(_))) => {
                *existing = join_content(existing, text);
            }
            _ => {
                previous.insert(key.into(), text.clone());
            }
        }
    }
    if let Some(Value::Array(calls)) = incoming.get("tool_calls") {
        match previous.get_mut("tool_calls") {
            Some(Value::Array(existing)) => existing.extend(calls.iter().cloned()),
            _ => {
                previous.insert("tool_calls".into(), Value::Array(calls.clone()));
            }
        }
    }
}

/// Two assistant contributions of one turn: two strings join with a blank line,
/// anything else keeps its parts and concatenates them.
fn join_content(existing: &Value, incoming: &Value) -> Value {
    let parts = |value: &Value| -> Vec<Value> {
        match value {
            Value::String(text) => vec![json!({"type": "text", "text": text})],
            Value::Array(parts) => parts.clone(),
            _ => vec![],
        }
    };
    let flat = |value: &Value| -> String {
        parts(value)
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("")
    };
    let (left, right) = (flat(existing), flat(incoming));
    if matches!(existing, Value::String(_)) && matches!(incoming, Value::String(_)) {
        return json!(match (left.is_empty(), right.is_empty()) {
            (true, _) => right,
            (_, true) => left,
            _ => format!("{left}\n\n{right}"),
        });
    }
    let mut joined = parts(existing);
    joined.extend(parts(incoming));
    Value::Array(joined)
}

/// Responses `tool_choice` → the chat request's constraint and the Responses
/// form to echo. A named function or namespace-member choice keeps the client's
/// own identity outward and takes the flat spelling the parser is constrained
/// with inward; any other object (a hosted-tool choice) has no chat meaning here.
fn chat_tool_choice(
    choice: &Value,
    identities: &ToolIdentities,
) -> Result<(Value, Value), Failure> {
    match choice {
        Value::String(choice) if ["auto", "required", "none"].contains(&choice.as_str()) => {
            Ok((json!(choice), json!(choice)))
        }
        Value::String(choice) => Err(Failure::bad(
            format!(
                "tool_choice must be \"auto\", \"required\", \"none\", or an object, got {choice:?}"
            ),
            Some("tool_choice"),
        )),
        Value::Object(object)
            if matches!(
                object.get("type").and_then(Value::as_str),
                Some("function") | Some("custom")
            ) =>
        {
            let kind = object["type"].as_str().unwrap_or("function");
            let name = object
                .get("name")
                .or_else(|| {
                    object
                        .get("function")
                        .and_then(|function| function.get("name"))
                })
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| {
                    Failure::bad(
                        "a named tool_choice needs the function name",
                        Some("tool_choice"),
                    )
                })?;
            let namespace = match object.get("namespace") {
                None | Some(Value::Null) => None,
                Some(Value::String(namespace)) => Some(namespace.as_str()),
                Some(_) => {
                    return Err(Failure::bad(
                        "a named tool_choice namespace must be a string or null",
                        Some("tool_choice"),
                    ));
                }
            };
            // Replayed history can name a tool the request no longer declares, and
            // forcing a call to one has nothing to constrain: refused here, rather
            // than routed by an identity guessed out of the name.
            if !identities.declares(name, namespace) {
                return Err(Failure::bad(
                    match namespace {
                        Some(namespace) => format!(
                            "tool {name:?} in namespace {namespace:?} in tool_choice is not a declared callable tool"
                        ),
                        None => {
                            format!("tool {name:?} in tool_choice is not a declared callable tool")
                        }
                    },
                    Some("tool_choice"),
                ));
            }
            let mut echoed = Map::new();
            echoed.insert("type".into(), json!(kind));
            echoed.insert("name".into(), json!(name));
            if let Some(namespace) = namespace {
                echoed.insert("namespace".into(), json!(namespace));
            }
            Ok((
                json!({
                    "type": "function",
                    "function": {"name": identities.model_name(name, namespace)},
                }),
                Value::Object(echoed),
            ))
        }
        Value::Object(object) => Err(Failure::bad(
            format!(
                "tool_choice of type {:?} is not supported; only function and custom tools are",
                object.get("type").cloned().unwrap_or(Value::Null)
            ),
            Some("tool_choice"),
        )),
        _ => Err(Failure::bad(
            "tool_choice must be a string or an object",
            Some("tool_choice"),
        )),
    }
}

/// The unary reply: the scheduler's finished output becomes Responses output
/// items — trace, then commentary, then calls — with Responses usage and the
/// scheduler's own termination.
async fn unary_response(
    plan: &Plan,
    output: ChunkEvent,
    parser: Option<String>,
    reasoning_parser: Option<String>,
    tools: Option<Vec<ToolDefinition>>,
    parallel_tool_calls: bool,
) -> Response {
    // The chat route's order: the trace splits out first, then calls parse from
    // the clean text (both shared with chat, not re-implemented here).
    let (trace, text) =
        split_reasoning_unary(reasoning_parser.as_deref(), &output.text, &output.token_ids);
    let (content, calls) = parse_chat_tool_calls(
        text,
        parser.as_deref(),
        tools.as_deref(),
        parallel_tool_calls,
    )
    .await;
    let mut items = Vec::new();
    if !trace.is_empty() {
        items.push(reasoning_item(
            &new_item_id("rs"),
            &trace,
            plan.reasoning_summary,
        ));
    }
    if !content.is_empty() {
        items.push(message_item(&new_item_id("msg"), &content));
    }
    for call in calls.iter().flatten() {
        items.push(tool_call_item(
            &plan.identities,
            &new_item_id("fc"),
            &call.id,
            &call.function.name,
            &call.function.arguments,
            "completed",
        ));
    }
    // The scheduler's verdict, not the chat wire's (which reports an abort as
    // `stop` and lets a parsed call hide `length`): an abort fails the response,
    // and a length stop is incomplete even when a call parsed out of the text.
    let aborted = output
        .finish_reason
        .as_ref()
        .and_then(|reason| reason.abort_status());
    let (status, error) = match output
        .finish_reason
        .as_ref()
        .and_then(|reason| reason.kind_name())
    {
        Some("abort") => (
            "failed",
            json!({
                "code": "server_error",
                "message": aborted.map_or("request aborted", |(_, message)| message),
            }),
        ),
        Some("length") => ("incomplete", Value::Null),
        _ => ("completed", Value::Null),
    };
    let usage = usage_value(
        u64::from(output.prompt_tokens),
        u64::from(output.completion_tokens),
        // Ungated, as `enable_prompt_tokens_details=True` mounts this route — see
        // the streaming path's `report_prompt_cache` above.
        u64::from(output.cached_tokens),
        u64::from(output.reasoning_tokens),
    );
    Json(plan.response(items, status, Some(&usage), error)).into_response()
}

/// A chat `content` value as text — plain, or the text parts joined (the
/// multimodal forms never reach this route, media being refused).
fn text_of(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => Some(
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<String>(),
        ),
        _ => None,
    }
}

/// Chat usage → Responses usage.
fn chat_usage(usage: &Value) -> Value {
    let read = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    // The counters the chat route put in its own detail objects — always present
    // for this route, which asks for them (`report_prompt_cache`) independently of
    // `--enable-cache-report`. An absent detail is a zero, as Python's serializer
    // leaves it when `prompt_tokens_details` is null.
    let detail = |parent: &str, key: &str| {
        usage
            .get(parent)
            .and_then(|details| details.get(key))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    usage_value(
        read("prompt_tokens"),
        read("completion_tokens"),
        detail("prompt_tokens_details", "cached_tokens"),
        detail("completion_tokens_details", "reasoning_tokens"),
    )
}

/// Responses usage, with the scheduler's real cache-hit and reasoning counts.
///
/// Both arrive UNGATED here: this route is mounted with
/// `enable_prompt_tokens_details=True`, so `--enable-cache-report` decides what
/// CHAT reports and nothing else. The fields themselves are required by the SDK's
/// `InputTokensDetails` / `OutputTokensDetails`, so a zero is spelled, not omitted.
fn usage_value(prompt: u64, completion: u64, cached: u64, reasoning: u64) -> Value {
    json!({
        "input_tokens": prompt,
        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
        "output_tokens": completion,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": prompt.saturating_add(completion),
    })
}

fn reasoning_item(id: &str, trace: &str, summary: bool) -> Value {
    json!({
        "id": id,
        "type": "reasoning",
        "summary": if summary { json!([{"type": "summary_text", "text": trace}]) } else { json!([]) },
        "content": if summary { json!([]) } else { json!([{"type": "reasoning_text", "text": trace}]) },
        "status": "completed",
    })
}

fn message_item(id: &str, text: &str) -> Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
}

/// One model-emitted call as the client-facing item it becomes: a `function_call`
/// holding the arguments verbatim, or, for a custom tool's shim, a
/// `custom_tool_call` whose freeform `input` is unwrapped out of them. The name
/// and namespace are the ones the client declared (Python's `wire_identity(...)
/// or {"name": name}`): a name this request never advertised is passed through
/// rather than guessed apart.
fn tool_call_item(
    identities: &ToolIdentities,
    id: &str,
    call_id: &str,
    model_name: &str,
    arguments: &str,
    status: &str,
) -> Value {
    let (name, namespace) = wire_identity(identities, model_name);
    let mut item = Map::new();
    item.insert("id".into(), json!(id));
    item.insert("call_id".into(), json!(call_id));
    item.insert("name".into(), json!(name));
    if let Some(namespace) = namespace {
        item.insert("namespace".into(), json!(namespace));
    }
    if identities.is_custom(model_name) {
        // A custom call item has no status field to carry.
        item.insert("type".into(), json!("custom_tool_call"));
        item.insert("input".into(), json!(decode_custom_tool_input(arguments)));
        return Value::Object(item);
    }
    item.insert("type".into(), json!("function_call"));
    item.insert("arguments".into(), json!(arguments));
    item.insert("status".into(), json!(status));
    Value::Object(item)
}

/// The client-facing identity behind a model-emitted name.
fn wire_identity(identities: &ToolIdentities, model_name: &str) -> (String, Option<String>) {
    match identities.wire_identity(model_name) {
        Some(identity) => (identity.name.clone(), identity.namespace.clone()),
        None => (model_name.to_owned(), None),
    }
}

fn new_item_id(prefix: &str) -> String {
    format!(
        "{prefix}_{}",
        &uuid::Uuid::new_v4().simple().to_string()[..8]
    )
}

type ResponsesEvent = (String, Value);

/// The Responses event sequence over the chat chunk stream: Python's
/// `_responses_stream_generator`. The chat stream is consumed as it is
/// produced — one chunk in, its events out — so the reply stays progressive,
/// and dropping this stream drops the chat stream with it, which is what
/// aborts the generation.
fn response_events(
    plan: Plan,
    chunks: impl Stream<Item = String> + Send + 'static,
    mut termination: Option<oneshot::Receiver<String>>,
) -> impl Stream<Item = ResponsesEvent> + Send + 'static {
    async_stream::stream! {
        let mut state = StreamState {
            plan,
            sequence: 0,
            output_index: -1,
            text: None,
            calls: Vec::new(),
            done: Vec::new(),
            usage: None,
            failed: None,
        };
        yield state.lifecycle("response.created", "in_progress", None, Value::Null);
        yield state.lifecycle("response.in_progress", "in_progress", None, Value::Null);
        futures::pin_mut!(chunks);
        while let Some(frame) = chunks.next().await {
            if frame == "[DONE]" {
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(&frame) else {
                // An unreadable frame is a broken stream, not a gap to step
                // over: reporting `completed` here would call partial output a
                // finished answer.
                let message = format!("unreadable chat chunk: {frame}");
                for event in state.close_broken() {
                    yield event;
                }
                let usage = state.usage.take();
                yield state.lifecycle(
                    "response.failed",
                    "failed",
                    usage.as_ref(),
                    json!({"code": "server_error", "message": message}),
                );
                return;
            };
            if let Some(error) = chunk.get("error") {
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("generation failed")
                    .to_owned();
                for event in state.close_broken() {
                    yield event;
                }
                // A scheduler abort is terminal for the chat stream, but the route
                // still reports what the turn billed in the ONE frame right after the
                // error — the producer suppresses everything else once it has failed,
                // so a single look-ahead is enough and it cannot wait on a trailing
                // frame: `[DONE]` or the end of the stream ends the search, and a turn
                // that produced no output sends no usage frame at all, so nothing is
                // invented here. A later content frame is dropped, never re-emitted.
                if let Some(frame) = chunks.next().await {
                    if frame != "[DONE]" {
                        if let Ok(frame) = serde_json::from_str::<Value>(&frame) {
                            let empty_choices = frame
                                .get("choices")
                                .and_then(Value::as_array)
                                .is_none_or(|choices| choices.is_empty());
                            if let Some(usage) = frame.get("usage").filter(|_| empty_choices) {
                                state.usage = Some(chat_usage(usage));
                            }
                        }
                    }
                }
                let usage = state.usage.take();
                yield state.lifecycle(
                    "response.failed",
                    "failed",
                    usage.as_ref(),
                    json!({"code": "server_error", "message": message}),
                );
                return;
            }
            for event in state.chunk(&chunk) {
                yield event;
            }
            if state.failed.is_some() {
                // A contradicted custom input is decided the moment its finished
                // payload is read, so the chat stream is dropped here rather than
                // polled on: nothing later — an unrelated backend error, the
                // terminal — can replace the conflict as why this turn failed.
                break;
            }
        }
        // The scheduler's own kind, from the side channel, read before anything is
        // finalized: `length` is incomplete even when a parsed call made the chat
        // wire say `tool_calls`, a bare abort fails, and a stream that never
        // reached a terminal at all is a failure, never a `completed` partial
        // answer. A stop at the token cap is still just completed, and a length
        // stop finalizes what finished and omits only what the cap cut in half.
        let terminal = termination
            .as_mut()
            .and_then(|receiver| receiver.try_recv().ok());
        if state.failed.is_none() {
            let events = match terminal.as_deref() {
                Some("abort") | None => state.close_broken(),
                Some("length") => state.close_all(true),
                _ => state.close_all(false),
            };
            for event in events {
                yield event;
            }
        }
        // A custom call whose finished input contradicts the text already
        // streamed cannot be reported as a finished answer: the client acted on
        // what it displayed (Python raises out of the generator here).
        if let Some(message) = state.failed.take() {
            let usage = state.usage.take();
            yield state.lifecycle(
                "response.failed",
                "failed",
                usage.as_ref(),
                json!({"code": "server_error", "message": message}),
            );
            return;
        }
        let (status, error) = match terminal.as_deref() {
            Some("abort") => (
                "failed",
                json!({"code": "server_error", "message": "Generation aborted"}),
            ),
            Some("length") => ("incomplete", Value::Null),
            None => (
                "failed",
                json!({"code": "server_error", "message": "response truncated before completion"}),
            ),
            _ => ("completed", Value::Null),
        };
        let kind = match status {
            "incomplete" => "response.incomplete",
            "failed" => "response.failed",
            _ => "response.completed",
        };
        let usage = state.usage.take();
        yield state.lifecycle(kind, status, usage.as_ref(), error);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum TextKind {
    Reasoning,
    Message,
}

/// One open text item: its id, its output index, and the text so far (the
/// `*.done` events report the whole item, not just the last delta).
struct OpenText {
    id: String,
    index: i64,
    kind: TextKind,
    text: String,
}

/// One open tool call, keyed by the chat delta's own `index` so interleaved
/// calls keep accumulating into the right item. A custom call also keeps the
/// payload it has already streamed, since streamed input cannot be taken back.
struct OpenCall {
    id: String,
    call_id: String,
    index: i64,
    chat_index: u64,
    name: String,
    arguments: String,
    custom: bool,
    payload: String,
}

struct StreamState {
    plan: Plan,
    sequence: i64,
    output_index: i64,
    text: Option<OpenText>,
    calls: Vec<OpenCall>,
    /// Closed output items, in the order they closed (the response's `output`).
    done: Vec<Value>,
    usage: Option<Value>,
    /// A turn this stream can no longer report honestly. Nothing further is
    /// emitted or read once it is set; the sequence ends in `response.failed`
    /// carrying the items that had already closed.
    failed: Option<String>,
}

impl StreamState {
    fn event(&mut self, kind: &str, mut payload: Value) -> ResponsesEvent {
        payload["type"] = json!(kind);
        payload["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        (kind.to_owned(), payload)
    }

    fn lifecycle(
        &mut self,
        kind: &str,
        status: &str,
        usage: Option<&Value>,
        error: Value,
    ) -> ResponsesEvent {
        let response = self.plan.response(self.done.clone(), status, usage, error);
        self.event(kind, json!({"response": response}))
    }

    fn next_index(&mut self) -> i64 {
        self.output_index += 1;
        self.output_index
    }

    fn chunk(&mut self, chunk: &Value) -> Vec<ResponsesEvent> {
        let mut events = Vec::new();
        // A turn already broken by a contradicted custom input has nothing left
        // to report: no further item completes and no further text leaks.
        if self.failed.is_some() {
            return events;
        }
        if let Some(usage) = chunk.get("usage").filter(|usage| !usage.is_null()) {
            self.usage = Some(chat_usage(usage));
        }
        let Some(choice) = chunk.get("choices").and_then(Value::as_array) else {
            return events;
        };
        for choice in choice {
            let delta = choice.get("delta").cloned().unwrap_or(Value::Null);
            if let Some(trace) = delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|trace| !trace.is_empty())
            {
                self.reasoning_delta(trace, &mut events);
            }
            // The chat parser's (text, calls) pair is unordered, but the positions
            // are recoverable, and they have to be read before anything mutates:
            // a call this delta continues takes its arguments first (otherwise the
            // text alongside it closes the call and strands the rest of its
            // payload), the text follows, and a call this delta opens comes last,
            // after the commentary it follows in the generated text (Python's
            // `_is_continuing` split).
            let tool_calls: Vec<Value> = delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let opening: Vec<bool> = tool_calls
                .iter()
                .map(|call| {
                    let chat_index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
                    !self.calls.iter().any(|open| open.chat_index == chat_index)
                })
                .collect();
            let text = delta
                .get("content")
                .and_then(text_of)
                .filter(|text| !text.is_empty());
            for (call, opening) in tool_calls.iter().zip(&opening) {
                if !opening {
                    self.call_chunk(call, &mut events);
                }
            }
            if let Some(text) = text {
                // Python's `_should_emit_normal_text_as_message`: whitespace that
                // arrives while a call is still open is the separator some
                // detectors put between call blocks, not commentary. Emitting it
                // would close the call mid-arguments, strand the rest of its
                // payload, and read back as a contradicted prefix; the same text
                // with nothing pending is ordinary content.
                if !(text.trim().is_empty() && !self.calls.is_empty()) {
                    self.text_delta(&text, &mut events);
                }
            }
            for (call, opening) in tool_calls.iter().zip(&opening) {
                if *opening {
                    self.call_chunk(call, &mut events);
                }
            }
        }
        events
    }

    fn reasoning_delta(&mut self, trace: &str, events: &mut Vec<ResponsesEvent>) {
        if self.failed.is_some() {
            return;
        }
        if self
            .text
            .as_ref()
            .is_some_and(|open| open.kind == TextKind::Message)
        {
            self.close_text(events);
        }
        if self.text.is_none() {
            events.extend(self.open_text(TextKind::Reasoning));
        }
        let (id, index) = match &self.text {
            Some(open) => (open.id.clone(), open.index),
            None => return,
        };
        let kind = if self.plan.reasoning_summary {
            "response.reasoning_summary_text.delta"
        } else {
            "response.reasoning_text.delta"
        };
        let mut payload = json!({"item_id": id, "output_index": index, "delta": trace});
        if self.plan.reasoning_summary {
            payload["summary_index"] = json!(0);
        } else {
            payload["content_index"] = json!(0);
        }
        events.push(self.event(kind, payload));
        if let Some(open) = self.text.as_mut() {
            open.text.push_str(trace);
        }
    }

    fn text_delta(&mut self, text: &str, events: &mut Vec<ResponsesEvent>) {
        if self.failed.is_some() {
            return;
        }
        self.close_calls(events, false);
        // Closing the calls is what can break the turn, and text that arrives in
        // the same delta after that is not text the client can be shown.
        if self.failed.is_some() {
            return;
        }
        if self
            .text
            .as_ref()
            .is_some_and(|open| open.kind == TextKind::Reasoning)
        {
            self.close_text(events);
        }
        if self.text.is_none() {
            events.extend(self.open_text(TextKind::Message));
        }
        let Some(open) = self.text.as_mut() else {
            return;
        };
        let (id, index) = (open.id.clone(), open.index);
        open.text.push_str(text);
        events.push(self.event(
            "response.output_text.delta",
            json!({
                "item_id": id, "output_index": index, "content_index": 0, "delta": text,
                // No per-token logprobs on this route: an empty list, as the API
                // reports them when none were asked for.
                "logprobs": [],
            }),
        ));
    }

    fn call_chunk(&mut self, call: &Value, events: &mut Vec<ResponsesEvent>) {
        if self.failed.is_some() {
            return;
        }
        let chat_index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
        let position = self
            .calls
            .iter()
            .position(|open| open.chat_index == chat_index);
        let position = match position {
            Some(position) => position,
            None => {
                self.close_text(events);
                let name = call
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let call_id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("call_{}", &new_item_id("x")[4..]));
                let open = OpenCall {
                    id: new_item_id("fc"),
                    call_id,
                    index: self.next_index(),
                    chat_index,
                    custom: self.plan.identities.is_custom(&name),
                    name,
                    arguments: String::new(),
                    payload: String::new(),
                };
                let added = tool_call_item(
                    &self.plan.identities,
                    &open.id,
                    &open.call_id,
                    &open.name,
                    "",
                    "in_progress",
                );
                events.push(self.event(
                    "response.output_item.added",
                    json!({"output_index": open.index, "item": added}),
                ));
                self.calls.push(open);
                self.calls.len() - 1
            }
        };
        let arguments = call
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if arguments.is_empty() {
            return;
        }
        let open = &mut self.calls[position];
        let (id, index) = (open.id.clone(), open.index);
        open.arguments.push_str(arguments);
        // A custom call's argument fragments are JSON, not the payload: un-escape
        // the payload so every delta is text the finished item reports (Python's
        // `decode_custom_tool_input_prefix`). A fragment that cannot decode yet
        // yields nothing here and arrives whole at the next one.
        let (kind, delta) = if open.custom {
            let decoded = decode_custom_tool_input_prefix(&open.arguments);
            let delta = decoded
                .strip_prefix(&open.payload)
                .unwrap_or_default()
                .to_owned();
            open.payload = decoded;
            ("response.custom_tool_call_input.delta", delta)
        } else {
            (
                "response.function_call_arguments.delta",
                arguments.to_owned(),
            )
        };
        if delta.is_empty() {
            return;
        }
        events.push(self.event(
            kind,
            json!({"item_id": id, "output_index": index, "delta": delta}),
        ));
    }

    /// Open a reasoning or message item: its `added` event plus its part's.
    fn open_text(&mut self, kind: TextKind) -> Vec<ResponsesEvent> {
        let id = new_item_id(if kind == TextKind::Reasoning {
            "rs"
        } else {
            "msg"
        });
        let index = self.next_index();
        let item = match kind {
            TextKind::Reasoning => json!({
                "id": id, "type": "reasoning", "summary": [], "content": [],
                "status": "in_progress",
            }),
            TextKind::Message => json!({
                "id": id, "type": "message", "role": "assistant", "content": [],
                "status": "in_progress",
            }),
        };
        let summary = kind == TextKind::Reasoning && self.plan.reasoning_summary;
        let part = match kind {
            TextKind::Reasoning if summary => json!({"type": "summary_text", "text": ""}),
            TextKind::Reasoning => json!({"type": "reasoning_text", "text": ""}),
            TextKind::Message => json!({"type": "output_text", "text": "", "annotations": []}),
        };
        let (part_kind, slot) = if summary {
            ("response.reasoning_summary_part.added", "summary_index")
        } else {
            ("response.content_part.added", "content_index")
        };
        let mut events = vec![self.event(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        )];
        let mut payload = json!({"item_id": id, "output_index": index, "part": part});
        payload[slot] = json!(0);
        events.push(self.event(part_kind, payload));
        self.text = Some(OpenText {
            id,
            index,
            kind,
            text: String::new(),
        });
        events
    }

    fn close_text(&mut self, events: &mut Vec<ResponsesEvent>) {
        let Some(open) = self.text.take() else {
            return;
        };
        match open.kind {
            TextKind::Message => {
                events.push(self.event(
                    "response.output_text.done",
                    json!({
                        "item_id": open.id, "output_index": open.index, "content_index": 0,
                        // The SDK's done event types `logprobs` as a list, not
                        // an option: empty, as Python emits.
                        "logprobs": [], "text": open.text,
                    }),
                ));
                events.push(self.event(
                    "response.content_part.done",
                    json!({
                        "item_id": open.id, "output_index": open.index, "content_index": 0,
                        "part": {"type": "output_text", "text": open.text, "annotations": []},
                    }),
                ));
                let item = message_item(&open.id, &open.text);
                events.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": open.index, "item": item}),
                ));
                self.done.push(item);
            }
            TextKind::Reasoning => {
                let (text_kind, part_kind, part) = if self.plan.reasoning_summary {
                    (
                        "response.reasoning_summary_text.done",
                        "response.reasoning_summary_part.done",
                        json!({"type": "summary_text", "text": open.text}),
                    )
                } else {
                    (
                        "response.reasoning_text.done",
                        "response.content_part.done",
                        json!({"type": "reasoning_text", "text": open.text}),
                    )
                };
                let slot = if self.plan.reasoning_summary {
                    "summary_index"
                } else {
                    "content_index"
                };
                events.push(self.event(
                    text_kind,
                    json!({
                        "item_id": open.id, "output_index": open.index,
                        slot: 0, "text": open.text,
                    }),
                ));
                events.push(self.event(
                    part_kind,
                    json!({
                        "item_id": open.id, "output_index": open.index,
                        slot: 0, "part": part,
                    }),
                ));
                let item = reasoning_item(&open.id, &open.text, self.plan.reasoning_summary);
                events.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": open.index, "item": item}),
                ));
                self.done.push(item);
            }
        }
    }

    /// Finish the calls the turn was writing. `capped` says the scheduler stopped
    /// the stream for running out of tokens, which can cut a custom call's shim
    /// envelope in half: a call that never finished reports no `done` and no item
    /// to execute, and takes no blame for the cap, while the calls behind it still
    /// close.
    fn close_calls(&mut self, events: &mut Vec<ResponsesEvent>, capped: bool) {
        for open in std::mem::take(&mut self.calls) {
            if capped && open.custom && custom_input_is_truncated(&open.arguments) {
                continue;
            }
            let item = tool_call_item(
                &self.plan.identities,
                &open.id,
                &open.call_id,
                &open.name,
                &open.arguments,
                "completed",
            );
            if open.custom {
                let payload = decode_custom_tool_input(&open.arguments);
                if !payload.starts_with(&open.payload) {
                    // Streamed input cannot be retracted, so an input that turns
                    // out to differ from the prefix already displayed fails the
                    // turn instead of quietly executing something else. Nothing
                    // after it completes: this call reports no `done`, the calls
                    // still open behind it are dropped rather than closed, and the
                    // turn ends in one terminal failure.
                    self.failed =
                        Some("Custom tool input conflicts with its streamed prefix.".to_owned());
                    break;
                }
                let remainder = &payload[open.payload.len()..];
                if !remainder.is_empty() {
                    events.push(self.event(
                        "response.custom_tool_call_input.delta",
                        json!({
                            "item_id": open.id, "output_index": open.index, "delta": remainder,
                        }),
                    ));
                }
                events.push(self.event(
                    "response.custom_tool_call_input.done",
                    json!({"item_id": open.id, "output_index": open.index, "input": payload}),
                ));
            } else {
                let (name, namespace) = wire_identity(&self.plan.identities, &open.name);
                let mut payload = json!({
                    "item_id": open.id, "output_index": open.index,
                    "name": name, "arguments": open.arguments,
                });
                if let Some(namespace) = namespace {
                    payload["namespace"] = json!(namespace);
                }
                events.push(self.event("response.function_call_arguments.done", payload));
            }
            events.push(self.event(
                "response.output_item.done",
                json!({"output_index": open.index, "item": item}),
            ));
            self.done.push(item);
        }
    }

    fn close_all(&mut self, capped: bool) -> Vec<ResponsesEvent> {
        let mut events = Vec::new();
        if self.failed.is_none() {
            self.close_text(&mut events);
            self.close_calls(&mut events, capped);
        }
        events
    }

    /// Close a stream that broke: the text written so far still finishes as an
    /// item, and whatever already completed stays in the response, but an open
    /// tool call is abandoned rather than finalized. Its `output_item.done` would
    /// hand the client a call to execute out of a turn that never finished it —
    /// and one that a later frame could still have changed.
    fn close_broken(&mut self) -> Vec<ResponsesEvent> {
        let mut events = Vec::new();
        if self.failed.is_none() {
            self.close_text(&mut events);
        }
        self.calls.clear();
        events
    }
}

#[cfg(test)]
mod tests;
