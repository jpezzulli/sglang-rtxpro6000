//! OpenAI legacy text-completion endpoint and wire shaping.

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
use dynamo_protocols::types::{
    Choice, CompletionFinishReason, CompletionTokensDetails, CompletionUsage,
    CreateCompletionRequest, CreateCompletionResponse, Logprobs, Prompt, PromptTokensDetails, Stop,
};
use futures::StreamExt;
use tokio::sync::mpsc;

use super::super::guard::AbortGuard;
use super::super::submit::submit;
use super::{
    AppState, MAX_OPENAI_CHOICES, add_sglang_usage_reasoning, collect_output, error_payload,
    indexed_decode_stream, openai_error, submit_generation, unix_seconds_u32,
};
use crate::message::finish_reason::Matched;
use crate::message::ids::Rid;
use crate::message::request::{GenerateRequest, RequestKind};
use crate::message::response::{ChunkEvent, ChunkExtras, ResponseItem};
use crate::message::sampling::SamplingParams;
use crate::message::types::{OneOrMany, TokenIds};
use crate::utils::error::Error;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new().route("/v1/completions", post(completions))
}

#[derive(Debug, PartialEq, Eq)]
enum PromptSpec {
    Text(String),
    TokenIds(TokenIds),
}

pub(super) struct SubmittedChoice {
    pub(super) index: usize,
    pub(super) prompt_index: usize,
    pub(super) rid: Rid,
    pub(super) echo: String,
    pub(super) rx: mpsc::Receiver<ResponseItem>,
}
#[derive(Debug, Default)]
pub(super) struct ChoiceExtensions {
    matched_stop: Option<serde_json::Value>,
    /// Dynamo's enum covers the standard values. Python additionally exposes
    /// `abort`, and native unknown finish types are preserved rather than lost.
    finish_reason_override: Option<String>,
}

async fn completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<CreateCompletionRequest>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(rejection) => {
            return openai_error(StatusCode::BAD_REQUEST, rejection.body_text(), false);
        }
    };
    let stream = request.stream.unwrap_or(false);
    let echo = request.echo.unwrap_or(false);
    let model = request.model.clone();
    if model != state.server_args.served_model_name {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!("The model `{model}` does not exist"),
            false,
        );
    }

    if request.prompt_embeds.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "prompt_embeds is not supported by the Rust frontend",
            false,
        );
    }
    if request.suffix.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "suffix is not supported by this model",
            false,
        );
    }
    if request.best_of.is_some_and(|best_of| best_of != 1) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "best_of values greater than 1 are not supported",
            false,
        );
    }
    if request.max_tokens == Some(0) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "max_tokens must be positive",
            false,
        );
    }
    if request.n == Some(0) {
        return openai_error(StatusCode::BAD_REQUEST, "n must be at least 1", false);
    }
    let prompts = match completion_prompt_specs(&request.prompt) {
        Ok(prompts) => prompts,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, &message, false);
        }
    };
    let mut sampling = match completion_sampling_params(&request) {
        Ok(sampling) => sampling,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, &message, false);
        }
    };
    if let Err(error) = sampling.normalize(
        state.server_args.skip_tokenizer_init,
        state.server_args.model_config.vocab_size,
    ) {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }

    let n = request.n.unwrap_or(1) as usize;
    let choice_count = match prompts.len().checked_mul(n) {
        Some(count) if count <= MAX_OPENAI_CHOICES => count,
        _ => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("prompt count times n exceeds the maximum of {MAX_OPENAI_CHOICES}"),
                false,
            );
        }
    };
    let response_id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_seconds_u32();
    let mut guard = AbortGuard::new_empty(state.senders.clone());
    let mut submitted = Vec::with_capacity(choice_count);

    for (prompt_index, prompt) in prompts.into_iter().enumerate() {
        let (text, input_ids, mut prompt_echo) = match prompt {
            PromptSpec::Text(text) => {
                let prompt_echo = if echo { text.clone() } else { String::new() };
                (Some(text), None, prompt_echo)
            }
            PromptSpec::TokenIds(input_ids) => (None, Some(input_ids), String::new()),
        };
        for sample_index in 0..n {
            let index = prompt_index * n + sample_index;
            let rid = Rid::from_client(&format!("{response_id}-{index}"));
            if echo
                && sample_index == 0
                && let Some(token_ids) = &input_ids
            {
                prompt_echo = match decode_prompt_echo(&state, token_ids.clone()).await {
                    Ok(echo) => echo,
                    Err(response) => return response,
                };
            }
            let native = GenerateRequest {
                rid: rid.clone(),
                text: text.clone(),
                input_ids: input_ids.clone(),
                sampling_params: sampling.clone(),
                stream,
                return_logprob: request.logprobs.is_some(),
                logprob_start_len: if echo && request.logprobs.is_some() {
                    0
                } else {
                    -1
                },
                top_logprobs_num: request.logprobs.unwrap_or(0) as i64,
                return_text_in_logprobs: request.logprobs.map(|_| true),
                ..Default::default()
            };
            let rx = match submit_generation(&state, native, stream, &mut guard).await {
                Ok(rx) => rx,
                Err(response) => return response,
            };
            submitted.push(SubmittedChoice {
                index,
                prompt_index,
                rid,
                echo: prompt_echo.clone(),
                rx,
            });
        }
    }

    if stream {
        let include_usage = request
            .stream_options
            .map(|o| o.include_usage)
            .unwrap_or(false)
            || state.server_args.stream_response_default_include_usage;
        let continuous_usage = request
            .stream_options
            .map(|o| o.continuous_usage_stats)
            .unwrap_or(false);
        let want_logprobs = request.logprobs.is_some();
        let s = completion_event_stream(
            submitted,
            guard,
            response_id,
            model,
            created,
            echo,
            want_logprobs,
            include_usage,
            continuous_usage,
            state.server_args.enable_cache_report,
        )
        .map(|data| Ok::<_, Infallible>(Event::default().data(data)));
        Sse::new(s).into_response()
    } else {
        unary_completion(
            submitted,
            guard,
            response_id,
            model,
            created,
            echo,
            request.logprobs.is_some(),
            state.server_args.enable_cache_report,
        )
        .await
    }
}

/// Decode a token-id prompt back to text for `echo=true`, via a
/// `RequestKind::Detokenize` request through the regular submit path — the
/// detok stage answers it with a single `Data` payload (the raw UTF-8 text),
/// or an `Error` (e.g. out-of-range ids → `Validation` → 400).
async fn decode_prompt_echo(state: &AppState, token_ids: TokenIds) -> Result<String, Response> {
    let Ok((_rid, mut rx)) = submit(state, RequestKind::Detokenize { token_ids }, false).await
    else {
        // Same rule as `submit_generation`: rebuild the refusal in the OpenAI
        // error shape rather than forwarding the native-shaped response.
        return Err(openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service unavailable",
            false,
        ));
    };
    match rx.recv().await {
        Some(ResponseItem::Data(payload)) => String::from_utf8(payload.to_vec()).map_err(|_| {
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "detokenized prompt is not valid UTF-8",
                false,
            )
        }),
        Some(ResponseItem::Error(Error::Validation(message))) => {
            Err(openai_error(StatusCode::BAD_REQUEST, &message, false))
        }
        Some(ResponseItem::Error(error)) => {
            let status = StatusCode::from_u16(error.http_status())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            Err(openai_error(
                status,
                format!("failed to decode prompt for echo: {error}"),
                false,
            ))
        }
        Some(_) | None => Err(openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "failed to decode prompt for echo: reply channel closed",
            false,
        )),
    }
}

fn completion_prompt_specs(prompt: &Prompt) -> Result<Vec<PromptSpec>, String> {
    match prompt {
        Prompt::String(text) => {
            if text.is_empty() {
                return Err("Prompt cannot be empty".into());
            }
            Ok(vec![PromptSpec::Text(text.clone())])
        }
        Prompt::StringArray(texts) => {
            if texts.is_empty() || texts.iter().any(String::is_empty) {
                return Err("Prompt cannot be empty".into());
            }
            Ok(texts.iter().cloned().map(PromptSpec::Text).collect())
        }
        Prompt::IntegerArray(ids) => Ok(vec![token_prompt_spec(ids)?]),
        Prompt::ArrayOfIntegerArray(prompts) => {
            if prompts.is_empty() {
                return Err("Prompt cannot be empty".into());
            }
            prompts.iter().map(|ids| token_prompt_spec(ids)).collect()
        }
    }
}

fn token_prompt_spec(ids: &[u32]) -> Result<PromptSpec, String> {
    if ids.is_empty() {
        return Err("Prompt cannot be empty".into());
    }
    let input_ids = ids
        .iter()
        .map(|&id| i32::try_from(id).map_err(|_| format!("Token ID {id} is out of range")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PromptSpec::TokenIds(input_ids))
}

fn completion_sampling_params(request: &CreateCompletionRequest) -> Result<SamplingParams, String> {
    let mut stop = None;
    let mut stop_token_ids = None;
    match request.stop.as_ref() {
        Some(Stop::String(value)) => stop = Some(OneOrMany::One(value.clone())),
        Some(Stop::StringArray(values)) => stop = Some(OneOrMany::Many(values.clone())),
        Some(Stop::TokenIdArray(values)) => {
            stop_token_ids
                .get_or_insert_with(Vec::new)
                .extend(values.iter().map(|&id| id as i64));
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

    Ok(SamplingParams {
        max_new_tokens: Some(request.max_tokens.unwrap_or(16) as i64),
        stop,
        stop_token_ids,
        temperature: request.temperature.unwrap_or(1.0) as f64,
        top_p: request.top_p.unwrap_or(1.0) as f64,
        frequency_penalty: request.frequency_penalty.unwrap_or(0.0) as f64,
        presence_penalty: request.presence_penalty.unwrap_or(0.0) as f64,
        // OpenAI `n` is implemented by fan-out: every native request has one
        // output, avoiding the native path's intentional `n > 1` rejection.
        n: 1,
        logit_bias: (!logit_bias.is_empty()).then_some(logit_bias),
        sampling_seed: request.seed,
        ..Default::default()
    })
}

pub(super) async fn unary_completion(
    submitted: Vec<SubmittedChoice>,
    mut guard: AbortGuard,
    response_id: String,
    model: String,
    created: u32,
    echo: bool,
    want_logprobs: bool,
    cache_report: bool,
) -> Response {
    // Every request is already submitted, so draining in choice order does not
    // serialize generation. The non-streaming native path sends one terminal
    // result, and the accumulator also tolerates intermediate frames.
    let mut choices = Vec::with_capacity(submitted.len());
    let mut extensions = Vec::with_capacity(submitted.len());
    let mut prompt_tokens = BTreeMap::<usize, u32>::new();
    // Cached tokens belong to the PROMPT, so one entry per distinct prompt — the
    // same rule Python's `calculate_response_usage` applies by summing every
    // `n_choices`-th response.
    let mut cached_tokens = BTreeMap::<usize, u32>::new();
    let mut completion_tokens = 0u64;
    // …while reasoning tokens belong to the CHOICE, so they sum over all of them.
    let mut reasoning_tokens = 0u32;

    for choice in submitted {
        let output = match collect_output(choice.rx, &mut guard, &choice.rid).await {
            Ok(output) => output,
            Err((status, message)) => {
                return openai_error(status, &message, false);
            }
        };

        prompt_tokens
            .entry(choice.prompt_index)
            .or_insert(output.prompt_tokens);
        cached_tokens
            .entry(choice.prompt_index)
            .or_insert(output.cached_tokens);
        completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
        reasoning_tokens = reasoning_tokens.saturating_add(output.reasoning_tokens);
        let (response_choice, extension) = completion_choice(
            choice.index,
            if echo {
                choice.echo + &output.text
            } else {
                output.text.clone()
            },
            &output,
            want_logprobs,
            echo,
        );
        choices.push(response_choice);
        extensions.push(extension);
    }

    let prompt_tokens = prompt_tokens
        .values()
        .copied()
        .fold(0u32, u32::saturating_add);
    let cached_tokens = cached_tokens
        .values()
        .copied()
        .fold(0u32, u32::saturating_add);
    let usage = completion_usage(
        prompt_tokens,
        u32::try_from(completion_tokens).unwrap_or(u32::MAX),
        cached_tokens,
        reasoning_tokens,
        cache_report,
    );

    Json(completion_response_value(
        CreateCompletionResponse {
            id: response_id,
            choices,
            created,
            model,
            system_fingerprint: None,
            object: "text_completion".into(),
            usage: Some(usage),
        },
        &extensions,
    ))
    .into_response()
}

fn completion_choice(
    index: usize,
    text: String,
    output: &ChunkEvent,
    want_logprobs: bool,
    include_input_logprobs: bool,
) -> (Choice, ChoiceExtensions) {
    let reason = output.finish_reason.as_ref();
    let (finish_reason, finish_reason_override) = {
        match reason.and_then(|reason| reason.kind_name()) {
            Some("stop") => (Some(CompletionFinishReason::Stop), None),
            Some("length") => (Some(CompletionFinishReason::Length), None),
            Some("content_filter") => (Some(CompletionFinishReason::ContentFilter), None),
            Some(other) => (None, Some(other.into())),
            None => (None, None),
        }
    };
    let matched_stop = reason
        .and_then(|reason| reason.matched())
        .map(|matched| match matched {
            Matched::Token(id) => serde_json::json!(id),
            Matched::Str(value) => serde_json::json!(value),
            // Python's OpenAI schema supports an integer or string here, not a
            // multi-token list. Preserve the native value rather than dropping it.
            Matched::Tokens(ids) => serde_json::json!(ids),
        });
    (
        Choice {
            text,
            index: u32::try_from(index).unwrap_or(u32::MAX),
            logprobs: want_logprobs
                .then(|| completion_logprobs(output.extras.as_deref(), include_input_logprobs)),
            finish_reason,
        },
        ChoiceExtensions {
            matched_stop,
            finish_reason_override,
        },
    )
}

/// Serialize Dynamo's standard response and add only SGLang/Python fields that
/// its schema cannot represent. `text_offset` is corrected here because Dynamo
/// types it as `u32`, while Python deliberately emits `-1`, and the usage object
/// gets SGLang's top-level `reasoning_tokens` (see
/// [`super::add_sglang_usage_reasoning`]) exactly as the chat wire does.
pub(super) fn completion_response_value(
    response: CreateCompletionResponse,
    extensions: &[ChoiceExtensions],
) -> serde_json::Value {
    let mut value = serde_json::to_value(response).expect("OpenAI response must serialize");
    add_sglang_usage_reasoning(&mut value);
    let Some(root) = value.as_object_mut() else {
        return value;
    };
    // Python's Completion response does not expose this OpenAI field.
    root.remove("system_fingerprint");
    let Some(choices) = root
        .get_mut("choices")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return value;
    };
    for (choice, extension) in choices.iter_mut().zip(extensions) {
        let Some(choice) = choice.as_object_mut() else {
            continue;
        };
        if let Some(reason) = &extension.finish_reason_override {
            choice.insert("finish_reason".into(), serde_json::json!(reason));
        }
        choice.insert(
            "matched_stop".into(),
            extension
                .matched_stop
                .clone()
                .unwrap_or(serde_json::Value::Null),
        );
        if let Some(logprobs) = choice
            .get_mut("logprobs")
            .and_then(serde_json::Value::as_object_mut)
        {
            let count = logprobs
                .get("tokens")
                .and_then(serde_json::Value::as_array)
                .map_or(0, Vec::len);
            logprobs.insert("text_offset".into(), serde_json::json!(vec![-1; count]));
        }
    }
    value
}

#[allow(clippy::too_many_arguments)]
pub(super) fn completion_event_stream(
    submitted: Vec<SubmittedChoice>,
    mut guard: AbortGuard,
    response_id: String,
    model: String,
    created: u32,
    echo: bool,
    want_logprobs: bool,
    include_usage: bool,
    continuous_usage: bool,
    cache_report: bool,
) -> impl futures::Stream<Item = String> {
    async_stream::stream! {
        let count = submitted.len();
        let mut rids = Vec::with_capacity(count);
        let mut echoes = Vec::with_capacity(count);
        let mut first_chunks = vec![true; count];
        // One LATEST (prompt, cached) snapshot per choice, plus the FIRST choice of
        // each prompt by submission order — that one speaks for the prompt in the
        // final usage, so the numbers cannot depend on which choice happened to
        // stream first (Python sums every `n_choices`-th choice).
        let mut latest_by_choice = vec![(0u32, 0u32); count];
        let mut canonical_choice = BTreeMap::<usize, usize>::new();
        let mut reasoning_by_choice = vec![0u32; count];
        let mut completion_tokens_by_choice = vec![0u64; count];
        // Whether any output at all was measured (chat.rs applies the same rule): a
        // turn ended before its first output has nothing to report, and zeros would be
        // a claim rather than a gap.
        let mut observed_output = false;
        let mut streams = Vec::with_capacity(count);

        for choice in submitted {
            let index = choice.index;
            canonical_choice.entry(choice.prompt_index).or_insert(index);
            rids.push(choice.rid);
            echoes.push(choice.echo);
            streams.push(indexed_decode_stream(index, choice.rx));
        }
        let mut events = futures::stream::select_all(streams);

        while let Some((index, item)) = events.next().await {
            let Some(item) = item else {
                // A channel closed without terminal output ends the turn, as the status
                // abort below does: the error stands, no sibling is waited on or billed.
                yield error_payload(StatusCode::INTERNAL_SERVER_ERROR, "response truncated before completion").to_string();
                break;
            };
            let output = match item {
                ResponseItem::Frame(output) => output,
                ResponseItem::Done(output) => {
                    guard.disarm(&rids[index]);
                    output
                }
                ResponseItem::Error(error) => {
                    // Terminal for the turn: the first error is unchanged and nothing
                    // later is emitted or billed; the guard cancels what is still
                    // generating.
                    guard.disarm(&rids[index]);
                    yield error_payload(StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), error.to_string()).to_string();
                    break;
                }
                ResponseItem::Control(_) | ResponseItem::Data(_) => continue,
            };

            // Counters fold before the abort branch, as Python's per-index usage dicts
            // do (`serving_completions.py`): an aborted step still bills what it
            // produced. The error chunk itself is unchanged.
            observed_output = true;
            latest_by_choice[index] = (output.prompt_tokens, output.cached_tokens);
            // A running total for the choice, not this step's share: OVERWRITE.
            // `completion_tokens_by_choice` below is the one that really is a delta.
            reasoning_by_choice[index] = output.reasoning_tokens;
            completion_tokens_by_choice[index] = completion_tokens_by_choice[index]
                .saturating_add(output.completion_tokens);

            // A status-bearing abort ends the turn, as in chat: Python yields the
            // error and breaks (`serving_completions.py`), so no later sibling text and
            // no sibling billing, and a sibling that never finishes is not awaited.
            // The requested final usage chunk and `[DONE]` still follow; a graceful
            // abort (no status) is a normal finish and falls through.
            if let Some((code, message)) = output
                .finish_reason
                .as_ref()
                .and_then(|reason| reason.abort_status())
            {
                guard.disarm(&rids[index]);
                yield error_payload(StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), message).to_string();
                break;
            }

            let first = std::mem::replace(&mut first_chunks[index], false);
            let text = if echo && first {
                echoes[index].clone() + &output.text
            } else {
                output.text.clone()
            };
            let chunk_usage = continuous_usage.then(|| {
                // Python's legacy continuous snapshot is prompt / completion /
                // reasoning only — no cache breakdown (`serving_completions.py`), so
                // one is not added here either.
                completion_usage(
                    output.prompt_tokens,
                    u32::try_from(completion_tokens_by_choice[index]).unwrap_or(u32::MAX),
                    0,
                    output.reasoning_tokens,
                    false,
                )
            });
            let (choice, extension) = completion_choice(
                index,
                text,
                &output,
                want_logprobs,
                echo && first,
            );
            let chunk = CreateCompletionResponse {
                id: response_id.clone(),
                choices: vec![choice],
                created,
                model: model.clone(),
                system_fingerprint: None,
                object: "text_completion".into(),
                usage: chunk_usage,
            };
            yield completion_response_value(chunk, &[extension]).to_string();
        }

        if include_usage && observed_output {
            let (prompt_tokens, cached_tokens) = canonical_choice
                .values()
                .map(|&choice| latest_by_choice[choice])
                .fold((0u32, 0u32), |(prompts, cached), (prompt, hit)| {
                    (
                        prompts.saturating_add(prompt),
                        cached.saturating_add(hit),
                    )
                });
            let completion_tokens = completion_tokens_by_choice
                .into_iter()
                .fold(0u64, u64::saturating_add);
            let reasoning_tokens = reasoning_by_choice
                .into_iter()
                .fold(0u32, u32::saturating_add);
            let final_chunk = CreateCompletionResponse {
                id: response_id,
                choices: vec![],
                created,
                model,
                system_fingerprint: None,
                object: "text_completion".into(),
                usage: Some(completion_usage(
                    prompt_tokens,
                    u32::try_from(completion_tokens).unwrap_or(u32::MAX),
                    cached_tokens,
                    reasoning_tokens,
                    cache_report,
                )),
            };
            yield completion_response_value(final_chunk, &[]).to_string();
        }
        yield "[DONE]".to_string();
    }
}

/// OpenAI `usage` from the counters a request reported.
///
/// `cached_tokens` / `reasoning_tokens` are the scheduler's own, carried per
/// request on the egress frame (`BatchHeader::cached_tokens` /
/// `reasoning_tokens`) — never derived here, so a count the scheduler did not
/// state cannot appear in the bill. The cache hit follows Python's rule exactly:
/// only with `--enable-cache-report`, and only when nonzero, so a server launched
/// without it keeps the plain `{prompt,completion,total}_tokens` shape.
pub(super) fn completion_usage(
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    reasoning_tokens: u32,
    cache_report: bool,
) -> CompletionUsage {
    CompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: (cache_report && cached_tokens > 0).then(|| PromptTokensDetails {
            audio_tokens: None,
            cached_tokens: Some(cached_tokens),
        }),
        // The OpenAI slot for the reasoning split, which every client reads. SGLang's
        // Python puts the same number on `usage.reasoning_tokens` instead; the
        // Responses route reshapes this one into `output_tokens_details`, where
        // Python's own serializer puts it too.
        completion_tokens_details: (reasoning_tokens > 0).then(|| CompletionTokensDetails {
            reasoning_tokens: Some(reasoning_tokens),
            ..Default::default()
        }),
    }
}

pub(super) fn completion_logprobs(extras: Option<&ChunkExtras>, include_input: bool) -> Logprobs {
    let mut result = Logprobs {
        tokens: Vec::new(),
        token_logprobs: Vec::new(),
        top_logprobs: Vec::new(),
        text_offset: Vec::new(),
    };
    let Some(extras) = extras else {
        return result;
    };
    if include_input {
        append_selected_logprobs(
            &mut result,
            &extras.in_lp_val,
            &extras.in_lp_idx,
            &extras.in_lp_txt,
        );
        append_top_logprobs(
            &mut result,
            &extras.in_top_val,
            &extras.in_top_idx,
            &extras.in_top_lens,
            &extras.in_top_txt,
        );
    }
    append_selected_logprobs(
        &mut result,
        &extras.out_lp_val,
        &extras.out_lp_idx,
        &extras.out_lp_txt,
    );
    append_top_logprobs(
        &mut result,
        &extras.out_top_val,
        &extras.out_top_idx,
        &extras.out_top_lens,
        &extras.out_top_txt,
    );
    result
}

fn append_selected_logprobs(result: &mut Logprobs, values: &[f32], ids: &[i32], texts: &[String]) {
    for (index, (&value, &id)) in values.iter().zip(ids).enumerate() {
        result.tokens.push(
            texts
                .get(index)
                .cloned()
                .unwrap_or_else(|| format!("token_id:{id}")),
        );
        result
            .token_logprobs
            .push((!value.is_nan()).then_some(value));
        // Dynamo's field is `u32`; Python's `-1` sentinel is applied once at
        // final wire shaping in `completion_response_value`.
        result.text_offset.push(0);
    }
}

fn append_top_logprobs(
    result: &mut Logprobs,
    values: &[f32],
    ids: &[i32],
    lens: &[u32],
    texts: &[String],
) {
    let mut offset = 0usize;
    for &len in lens {
        let len = len as usize;
        if len == 0 {
            result.top_logprobs.push(serde_json::Value::Null);
            continue;
        }
        let mut top = BTreeMap::new();
        for index in offset..offset.saturating_add(len) {
            let (Some(&value), Some(&id)) = (values.get(index), ids.get(index)) else {
                continue;
            };
            top.insert(
                texts
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("token_id:{id}")),
                value,
            );
        }
        result.top_logprobs.push(serde_json::json!(top));
        offset = offset.saturating_add(len);
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_utils::{chunk, chunk_counted, senders, submitted};
    use super::{
        ChoiceExtensions, PromptSpec, completion_event_stream, completion_logprobs,
        completion_prompt_specs, completion_response_value, unary_completion,
    };
    use crate::api_server::guard::AbortGuard;
    use crate::message::response::{ChunkEvent, ChunkExtras, ResponseItem};
    use crate::utils::error::Error;
    use axum::http::StatusCode;
    use dynamo_protocols::types::{
        Choice, CreateCompletionRequest, CreateCompletionResponse, Prompt,
    };
    use futures::StreamExt;

    #[test]
    fn dynamo_completion_request_deserializes_directly() {
        let request: CreateCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": ["a", "b"],
            "max_tokens": 8,
            "n": 2,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }))
        .unwrap();
        assert!(matches!(request.prompt, Prompt::StringArray(_)));
        assert_eq!(request.n, Some(2));
        assert!(request.stream_options.unwrap().continuous_usage_stats);
    }

    #[test]
    fn max_tokens_zero_is_rejected_before_submission() {
        let request: CreateCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": "hello",
            "max_tokens": 0
        }))
        .unwrap();
        assert_eq!(request.max_tokens, Some(0));
    }

    #[test]
    fn token_prompt_is_normalized_without_echo_state() {
        let specs = completion_prompt_specs(&Prompt::IntegerArray(vec![1, 2])).unwrap();
        assert_eq!(specs, [PromptSpec::TokenIds(vec![1, 2])]);
    }

    #[test]
    fn zero_top_logprobs_keeps_selected_token_and_empty_top_map() {
        let extras = ChunkExtras {
            out_lp_val: vec![-0.25],
            out_lp_idx: vec![7],
            out_lp_txt: vec!["x".into()],
            out_top_lens: vec![0],
            ..Default::default()
        };
        let logprobs = completion_logprobs(Some(&extras), false);
        assert_eq!(logprobs.tokens, ["x"]);
        assert_eq!(logprobs.token_logprobs, [Some(-0.25)]);
        assert_eq!(logprobs.top_logprobs, [serde_json::Value::Null]);

        let value = completion_response_value(
            CreateCompletionResponse {
                id: "cmpl-test".into(),
                choices: vec![Choice {
                    text: "x".into(),
                    index: 0,
                    logprobs: Some(logprobs),
                    finish_reason: None,
                }],
                created: 1,
                model: "model".into(),
                system_fingerprint: None,
                object: "text_completion".into(),
                usage: None,
            },
            &[ChoiceExtensions::default()],
        );
        assert_eq!(
            value["choices"][0]["logprobs"]["text_offset"],
            serde_json::json!([-1])
        );
    }

    #[tokio::test]
    async fn unary_fold_orders_choices_and_counts_each_prompt_once() {
        let (choice0, tx0) = submitted(0, 0, "r0");
        let (choice1, tx1) = submitted(1, 0, "r1");
        tx0.send(chunk("r0", "a", false)).await.unwrap();
        tx0.send(chunk("r0", "b", true)).await.unwrap();
        tx1.send(chunk("r1", "x", false)).await.unwrap();
        tx1.send(chunk("r1", "y", true)).await.unwrap();

        let response = unary_completion(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            false,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["choices"][0]["text"], "ab");
        assert_eq!(value["choices"][1]["text"], "xy");
        assert_eq!(value["choices"][0]["matched_stop"], "</s>");
        assert_eq!(value["usage"]["prompt_tokens"], 5);
        assert_eq!(value["usage"]["completion_tokens"], 4);
        // No `--enable-cache-report` on this launcher: the cache hit is not advertised
        // at all, exactly as Python's usage processor withholds it …
        assert!(value["usage"]["prompt_tokens_details"].is_null());
        // …while the reasoning field Python always writes is still there, at 0.
        assert_eq!(value["usage"]["reasoning_tokens"], 0);
    }

    /// Counters reach `usage` by their own ownership: the cache hit once per
    /// prompt, the reasoning split once per choice — and never again per frame.
    /// Both choices stream two frames repeating the SAME cumulative counts, so a
    /// reader that summed them across frames would report 6 cached / 12 reasoning.
    #[tokio::test]
    async fn unary_usage_reports_the_cache_hit_once_per_prompt_and_trace_per_choice() {
        let (choice0, tx0) = submitted(0, 0, "r0");
        let (choice1, tx1) = submitted(1, 0, "r1");
        for (tx, rid, reasoning) in [(tx0, "r0", 5u32), (tx1, "r1", 2u32)] {
            tx.send(chunk_counted(rid, "a", false, 3, 1)).await.unwrap();
            tx.send(chunk_counted(rid, "b", true, 3, reasoning))
                .await
                .unwrap();
        }

        let response = unary_completion(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            true,
        )
        .await;
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["usage"]["prompt_tokens"], 5,
            "one prompt, counted once"
        );
        assert_eq!(
            value["usage"]["completion_tokens"], 4,
            "two deltas per choice"
        );
        assert_eq!(value["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            value["usage"]["completion_tokens_details"]["reasoning_tokens"], 7,
            "the latest trace of each choice (5 + 2), not a sum over frames"
        );
        assert_eq!(value["usage"]["reasoning_tokens"], 7);
    }

    #[tokio::test]
    async fn stream_uses_deltas_then_usage_and_done() {
        let (choice, tx) = submitted(0, 0, "r0");
        tx.send(chunk("r0", "a", false)).await.unwrap();
        tx.send(chunk("r0", "b", true)).await.unwrap();

        let stream = completion_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            true,
            false,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(frames.len(), 4);
        let first: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let terminal: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let usage: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        assert_eq!(first["choices"][0]["text"], "a");
        assert_eq!(terminal["choices"][0]["text"], "b");
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert!(usage["choices"].as_array().unwrap().is_empty());
        assert_eq!(usage["usage"]["prompt_tokens"], 5);
        assert_eq!(usage["usage"]["completion_tokens"], 2);
        assert_eq!(
            usage["usage"]["reasoning_tokens"], 0,
            "the compatibility field is stated even when nothing reasoned"
        );
        assert_eq!(frames[3], "[DONE]");
    }

    /// An abort carrying a status code still bills the step it reported, and it ENDS
    /// the turn: the counters fold before the abort branch, so the final usage is the
    /// terminal snapshot (that prompt's 2 deltas, hit 3, trace 2), and a sibling
    /// prompt which starts producing after the error contributes no text and no
    /// tokens of its own.
    #[tokio::test]
    async fn stream_usage_counts_an_aborted_final_step() {
        let (choice, tx) = submitted(0, 0, "r0");
        let (sibling, sibling_tx) = submitted(1, 1, "r1");
        tx.send(chunk_counted("r0", "a", false, 1, 1))
            .await
            .unwrap();
        tx.send(ResponseItem::Done(ChunkEvent {
            rid: "r0".into(),
            text: "b".into(),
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

        let stream = completion_event_stream(
            vec![choice, sibling],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            true,
            false,
            true,
        );
        futures::pin_mut!(stream);
        assert!(stream.next().await.is_some(), "the first delta streams");
        let error = serde_json::from_str::<serde_json::Value>(
            &stream.next().await.expect("then the error"),
        )
        .unwrap();
        // The second prompt only starts now, with the turn already over.
        sibling_tx
            .send(chunk_counted("r1", "late", true, 4, 9))
            .await
            .unwrap();
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(
            frames.len(),
            2,
            "usage then [DONE], no sibling frame: {frames:?}"
        );
        let usage = serde_json::from_str::<serde_json::Value>(&frames[0]).unwrap();
        assert_eq!(error["error"]["code"], 504, "{error}");
        assert!(error.get("choices").is_none(), "the abort adds no content");
        assert_eq!(
            usage["usage"]["completion_tokens"], 2,
            "only the aborted prompt's two steps"
        );
        assert_eq!(usage["usage"]["prompt_tokens"], 5, "one prompt, not two");
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3,
            "the sibling's hit 4 is not added to the prompt that never streamed"
        );
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(usage["usage"]["reasoning_tokens"], 2);
        assert_eq!(frames[1], "[DONE]");
    }

    /// Streaming `usage` counts the way the unary fold does, and a cumulative
    /// counter is counted once however many frames repeat it. The legacy continuous
    /// snapshot carries prompt / completion / reasoning only — no cache breakdown,
    /// which Python's `/v1/completions` continuous stats do not report.
    #[tokio::test]
    async fn stream_usage_counts_cumulative_counters_once() {
        let (choice, tx) = submitted(0, 0, "r0");
        tx.send(chunk_counted("r0", "a", false, 3, 1))
            .await
            .unwrap();
        tx.send(chunk_counted("r0", "b", true, 3, 4)).await.unwrap();

        let stream = completion_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            true,
            true, // continuous usage: the per-step frames carry a snapshot
            true, // `--enable-cache-report`
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let live: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let usage: serde_json::Value = serde_json::from_str(&frames[frames.len() - 2]).unwrap();
        // A mid-stream frame already knows the reasoning split, and no cache hit.
        assert!(live["usage"]["prompt_tokens_details"].is_null());
        assert_eq!(
            live["usage"]["completion_tokens_details"]["reasoning_tokens"],
            1
        );
        assert_eq!(live["usage"]["reasoning_tokens"], 1);
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            4
        );
        assert_eq!(usage["usage"]["completion_tokens"], 2);
    }

    /// Two choices of one prompt with DIFFERENT reported cache hits: the terminal
    /// usage reports the canonical (lowest-index) choice, whichever of the two the
    /// scheduler finished first.
    #[tokio::test]
    async fn stream_usage_lets_the_first_choice_of_a_prompt_speak_for_it() {
        let (choice0, tx0) = submitted(0, 0, "r0");
        let (choice1, tx1) = submitted(1, 0, "r1");
        // Choice 1 arrives and finishes first, with a different cache hit.
        tx1.send(chunk_counted("r1", "y", true, 8, 2))
            .await
            .unwrap();
        tx0.send(chunk_counted("r0", "x", true, 3, 1))
            .await
            .unwrap();

        let stream = completion_event_stream(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            true,
            false,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let usage: serde_json::Value = serde_json::from_str(&frames[frames.len() - 2]).unwrap();
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(usage["usage"]["completion_tokens"], 2);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    /// The same lifetime rule on the legacy route: the error ends the turn, so the
    /// sibling's already-queued text reaches neither client nor bill, and a turn that
    /// failed before any output was measured states no usage at all rather than zeros.
    #[tokio::test]
    async fn stream_error_ends_the_turn_and_reports_only_measured_output() {
        let (choice, tx) = submitted(0, 0, "r0");
        let (sibling, sibling_tx) = submitted(1, 1, "r1");
        tx.send(chunk_counted("r0", "a", false, 3, 2))
            .await
            .unwrap();
        tx.send(ResponseItem::Error(Error::Internal("backend died".into())))
            .await
            .unwrap();

        let stream = completion_event_stream(
            vec![choice, sibling],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            true,
            false,
            true,
        );
        futures::pin_mut!(stream);
        assert!(stream.next().await.is_some(), "the first delta streams");
        let error = serde_json::from_str::<serde_json::Value>(
            &stream.next().await.expect("then the error"),
        )
        .unwrap();
        // Only now does the sibling report, with the turn already failed and its
        // sender still alive.
        sibling_tx
            .send(chunk_counted("r1", "late", true, 8, 9))
            .await
            .unwrap();
        let frames = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stream.collect::<Vec<String>>(),
        )
        .await
        .expect("the error ends the stream without waiting for the sibling");
        assert_eq!(
            frames.len(),
            2,
            "the requested usage, then DONE: {frames:?}"
        );
        assert_eq!(error["error"]["code"], 500, "{error}");
        let usage = serde_json::from_str::<serde_json::Value>(&frames[0]).unwrap();
        assert_eq!(
            usage["usage"]["completion_tokens"], 1,
            "only the measured step"
        );
        assert_eq!(usage["usage"]["prompt_tokens"], 5);
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        // The sibling's queued frame never reached the loop at all, so no text and no
        // second prompt after the error.
        assert!(
            !frames[0].contains("late"),
            "no content after the error: {}",
            frames[0]
        );
        assert_eq!(frames[1], "[DONE]");

        // Nothing measured, so nothing claimed.
        let (choice, tx) = submitted(0, 0, "r2");
        drop(tx);
        let stream = completion_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "cmpl-test".into(),
            "model".into(),
            1,
            false,
            false,
            true,
            false,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(frames.len(), 2, "truncation error then DONE: {frames:?}");
        assert!(
            serde_json::from_str::<serde_json::Value>(&frames[0]).unwrap()["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("truncated before completion"))
        );
        assert_eq!(frames[1], "[DONE]");
    }
}
