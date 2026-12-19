//! `/v1/responses` tests.
//!
//! Covered here: the input-item translation the route is built on (adjacent
//! assistant contributions merge into one turn; a replayed reasoning trace
//! survives next to the calls it explains), the Codex-style tool inventory
//! (namespaced members and custom shims, the spelling each is bound to and the
//! identity a call comes back under, replayed call and output items, streamed
//! custom input un-escaped across fragments), and real router turns against the
//! mock scheduler in `test_utils` — unary and streaming, the Responses event
//! order and its progressive flush, the scheduler's own termination behind the
//! chat wire's mapping, a cut stream, and the abort a dropped stream must send.
//!
//! The tool-name expectations are checked against the checked-in Python
//! reference, `python/sglang/srt/entrypoints/openai/responses_adapters.py`, for
//! the same inventories and histories.
//!
//! ponytail / remaining: only the obfuscation / `include` surfaces (logprobs,
//! encrypted reasoning content) are untested, because the route refuses them by
//! name — see the refusal case list. The tool-result turn uses a template
//! written to a temp tokenizer config: the built-in chatml spec has no tool
//! role, exactly as Python's legacy templates do not.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use axum::http::StatusCode;
use axum::response::Response;
use futures::{Stream, StreamExt};
use serde_json::{Value, json};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tower::util::ServiceExt;

use super::super::{AppState, routes};
use super::tools::{custom_input_is_truncated, declared_tools, replayed_identities};
use super::{
    ToolIdentities, chat_messages, decode_custom_tool_input, decode_custom_tool_input_prefix,
    encode_custom_tool_input, plan, response_events,
};
use crate::api_server::openai::test_utils::{
    app_state, body_json, chatml_formatter, chunk, chunk_counted, chunk_finishing, mock_scheduler,
    post_json, senders, senders_closed, take_generate,
};
use crate::message::config::ServerArgs;
use crate::message::response::ResponseItem;
use crate::tokenizer_manager::wiring::{AbortSource, Senders};
use crate::utils::error::Error;

/// The route's own failure carries no `Debug`, so unwrap through its message.
fn messages(request: Value) -> Vec<Value> {
    chat_messages(&request, &identities(&request))
        .unwrap_or_else(|failure| panic!("{}", failure.message))
}

/// The bindings one request's own inventory and replayed calls imply, exactly as
/// `plan` builds them.
fn identities(request: &Value) -> ToolIdentities {
    let declarations = declared_tools(request.get("tools"))
        .unwrap_or_else(|failure| panic!("{}", failure.message));
    ToolIdentities::new(&declarations, replayed_identities(request.get("input")))
}

/// The OpenAI router over the built-in chatml template, with `--tool-call-parser`
/// when the turn needs one.
fn app(senders: Senders, parser: Option<&str>) -> Router<()> {
    let state = Arc::new(AppState {
        senders,
        response_buf: 8,
        server_args: Arc::new(ServerArgs {
            served_model_name: "model".into(),
            tool_call_parser: parser.map(str::to_owned),
            ..Default::default()
        }),
        chat_formatter: Some(chatml_formatter()),
        tokenizer: None,
        response_activity: Default::default(),
    });
    routes().with_state(state)
}

/// `POST /v1/responses` in flight, so a test can play the scheduler while the
/// handler is still submitting / streaming.
async fn post(app: Router<()>, body: Value) -> JoinHandle<Response> {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    tokio::spawn(async move { app.oneshot(request).await.unwrap() })
}

/// The SSE frames of a Responses stream, in order.
fn events(text: &str) -> Vec<(String, Value)> {
    text.split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let mut kind = String::new();
            let mut data = String::new();
            for line in frame.lines() {
                if let Some(value) = line.strip_prefix("event") {
                    kind = value.trim_start_matches(':').trim().to_owned();
                } else if let Some(value) = line.strip_prefix("data") {
                    data = value.trim_start_matches(':').trim_start().to_owned();
                }
            }
            (kind, serde_json::from_str(&data).unwrap())
        })
        .collect()
}

async fn read_all(response: Response) -> String {
    let bytes = tokio::time::timeout(
        Duration::from_secs(5),
        axum::body::to_bytes(response.into_body(), 1 << 20),
    )
    .await
    .expect("the responses stream stalled")
    .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// Drive the body until `needle` shows up, before the turn has finished — which
/// is what "progressive" means here.
async fn read_until(
    data: &mut (impl Stream<Item = Result<axum::body::Bytes, axum::Error>> + Unpin),
    needle: &str,
) -> String {
    let mut text = String::new();
    while !text.contains(needle) {
        let frame = tokio::time::timeout(Duration::from_secs(5), data.next())
            .await
            .expect("the responses stream stalled")
            .expect("the stream closed early")
            .expect("the body failed to read");
        text.push_str(&String::from_utf8_lossy(&frame));
    }
    text
}

/// Two assistant contributions of one turn — the commentary, then the call —
/// are one chat message, and both texts survive (joined, not first-wins).
#[test]
fn adjacent_assistant_contributions_merge_into_one_turn() {
    let turns = messages(json!({
        "input": [
            {"role": "user", "content": "hi"},
            {"type": "message", "role": "assistant", "content": "alpha"},
            {
                "type": "function_call", "call_id": "call_1", "name": "get_weather",
                "arguments": "{\"city\":\"Paris\"}"
            },
            {"type": "message", "role": "assistant", "content": "beta"}
        ]
    }));
    assert_eq!(turns.len(), 2, "{turns:?}");
    assert_eq!(turns[0], json!({"role": "user", "content": "hi"}));
    // Two string contributions of one turn keep both, blank line between.
    assert_eq!(turns[1]["content"], "alpha\n\nbeta");
    assert_eq!(turns[1]["role"], "assistant");
    let calls = turns[1]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call_1");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
}

/// A replayed reasoning item is not dropped ahead of the call it explains: it
/// comes back as that assistant turn's reasoning content (summary text first).
#[test]
fn replayed_reasoning_summary_survives_alongside_a_function_call() {
    let turns = messages(json!({
        "input": [
            {"role": "user", "content": "hi"},
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "because it is cold"}]
            },
            {
                "type": "function_call", "call_id": "call_1", "name": "get_weather",
                "arguments": {"city": "Paris"}
            },
            {"type": "function_call_output", "call_id": "call_1", "output": [
                {"type": "output_text", "text": "3C"}
            ]}
        ]
    }));
    assert_eq!(turns.len(), 3, "{turns:?}");
    assert_eq!(turns[1]["reasoning_content"], "because it is cold");
    assert_eq!(turns[1]["tool_calls"].as_array().unwrap().len(), 1);
    // Object arguments normalize to the JSON string the chat core expects.
    assert_eq!(
        turns[1]["tool_calls"][0]["function"]["arguments"],
        r#"{"city":"Paris"}"#
    );
    assert_eq!(
        turns[2],
        json!({"role": "tool", "tool_call_id": "call_1", "content": "3C"})
    );
}

/// `instructions` and interleaved `developer` / `system` items are one leading
/// system turn — a legacy template would otherwise keep only the last block it
/// saw, silently dropping the request's instructions — and the other turns
/// keeps their order.
#[test]
fn system_and_developer_entries_coalesce_into_one_leading_turn() {
    let turns = messages(json!({
        "instructions": "be brief",
        "input": [
            {"role": "developer", "content": "answer in French"},
            {"role": "user", "content": "hi"},
            {"type": "message", "role": "system", "content": [
                {"type": "input_text", "text": "cite sources"}
            ]},
            {"type": "message", "role": "assistant", "content": "alpha"}
        ]
    }));
    assert_eq!(turns.len(), 3, "{turns:?}");
    assert_eq!(
        turns[0],
        json!({"role": "system", "content": "be brief\n\nanswer in French\n\ncite sources"})
    );
    assert_eq!(turns[1], json!({"role": "user", "content": "hi"}));
    assert_eq!(turns[2]["role"], "assistant");
    assert_eq!(turns[2]["content"], "alpha");
}

/// A unary turn, end to end: the route renders the served model's template and
/// submits one generate through the real router, and the scheduler's reply comes
/// back as a `response` with its output item, usage and echoed request fields.
#[tokio::test]
async fn unary_turn_round_trips_through_the_mock_scheduler() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None),
        json!({
            "model": "model",
            "instructions": "be brief",
            "input": "capital of France?",
            "max_output_tokens": 10,
        }),
    )
    .await;

    let (rid, sink, generate) = take_generate(&mock).await;
    let prompt = generate.text.unwrap_or_default();
    assert!(
        prompt.contains("be brief"),
        "instructions missing: {prompt}"
    );
    assert!(
        prompt.contains("capital of France?"),
        "input missing: {prompt}"
    );
    assert!(!generate.stream);
    assert_eq!(generate.sampling_params.max_new_tokens, Some(10));
    // Responses' own terminal defaults (0.7 / 1.0), not chat's 1.0.
    assert_eq!(generate.sampling_params.temperature, 0.7);
    assert_eq!(generate.sampling_params.top_p, 1.0);
    // The template's delimiters merged in as stops, exactly as chat does.
    assert!(!generate.sampling_params.stop_strs.is_empty());
    sink.try_send(chunk(rid.as_str(), "Paris", true)).unwrap();

    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["object"], "response");
    assert_eq!(value["status"], "completed");
    assert!(value["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(value["model"], "model");
    assert_eq!(value["store"], false);
    assert_eq!(value["instructions"], "be brief");
    assert_eq!(value["max_output_tokens"], 10);
    assert_eq!(value["incomplete_details"], Value::Null);
    assert_eq!(value["output"].as_array().unwrap().len(), 1);
    let item = &value["output"][0];
    assert_eq!(item["type"], "message");
    assert!(item["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(item["content"][0]["type"], "output_text");
    assert_eq!(item["content"][0]["text"], "Paris");
    assert_eq!(item["content"][0]["annotations"], json!([]));
    assert_eq!(value["usage"]["input_tokens"], 5);
    assert_eq!(value["usage"]["output_tokens"], 1);
    assert_eq!(value["usage"]["total_tokens"], 6);
}

/// The router again, launched with `--enable-cache-report` — the flag that decides
/// whether a prompt-cache hit is a billing fact for CHAT (Responses ignores it, see
/// `unary_turn_reports_the_real_cached_and_reasoning_counts`).
fn cache_reporting_app(senders: Senders) -> Router<()> {
    let state = Arc::new(AppState {
        senders,
        response_buf: 8,
        server_args: Arc::new(ServerArgs {
            served_model_name: "model".into(),
            tool_call_parser: None,
            enable_cache_report: true,
            ..Default::default()
        }),
        chat_formatter: Some(chatml_formatter()),
        tokenizer: None,
        response_activity: Default::default(),
    });
    routes().with_state(state)
}

/// The stateless Responses reply reports the scheduler's counters: the cache hit and
/// the reasoning split that were both hardcoded zeros until the egress carried them.
/// In BOTH launcher modes — this route is mounted with
/// `enable_prompt_tokens_details=True`, so `--enable-cache-report` (a chat decision)
/// cannot hide the hit here. Two frames of one turn repeat the same cumulative
/// cached count, so the 2 below is stated once for the prompt however many frames
/// carry it.
#[tokio::test]
async fn unary_turn_reports_the_real_cached_and_reasoning_counts() {
    for with_chat_cache_report in [false, true] {
        let (senders, mock) = mock_scheduler();
        let router = if with_chat_cache_report {
            cache_reporting_app(senders)
        } else {
            app(senders, None)
        };
        let served = post(router, json!({"input": "capital of France?"})).await;
        let (rid, sink, _) = take_generate(&mock).await;
        sink.try_send(chunk_counted(rid.as_str(), "Par", false, 2, 1))
            .unwrap();
        sink.try_send(chunk_counted(rid.as_str(), "is", true, 2, 5))
            .unwrap();

        let value = body_json(served.await.unwrap()).await;
        assert_eq!(
            value["usage"]["input_tokens"], 5,
            "{with_chat_cache_report}"
        );
        assert_eq!(value["usage"]["output_tokens"], 2);
        assert_eq!(
            value["usage"]["input_tokens_details"]["cached_tokens"], 2,
            "the Responses route reports the hit whichever way chat was launched"
        );
        assert_eq!(
            value["usage"]["input_tokens_details"]["cache_write_tokens"],
            0
        );
        assert_eq!(
            value["usage"]["output_tokens_details"]["reasoning_tokens"],
            5
        );
        assert_eq!(value["usage"]["total_tokens"], 7);
    }
}

/// The streamed reply maps the chat usage chunk onto the Responses shape, so the
/// counters ride `prompt_tokens_details` / `completion_tokens_details` there too —
/// and a turn with no counters stated reports zeros rather than dropping the
/// detail objects the SDK requires. The route asks the chat stream for the details
/// (`report_prompt_cache`), so a null detail here means the scheduler stated no hit,
/// not that the launcher withheld it.
#[tokio::test]
async fn streamed_usage_maps_both_detail_objects() {
    for (key, expected) in [
        (
            json!({"cached_tokens": 2, "audio_tokens": null}),
            json!({"cached_tokens": 2, "cache_write_tokens": 0}),
        ),
        (
            Value::Null,
            json!({"cached_tokens": 0, "cache_write_tokens": 0}),
        ),
    ] {
        let turn = plan(&app_state(senders()), &json!({"input": "hi"}))
            .unwrap_or_else(|failure| panic!("{}", failure.message));
        let (termination, receiver) = oneshot::channel();
        termination.send("stop".to_owned()).unwrap();
        let usage = json!({
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
            "prompt_tokens_details": key,
            "completion_tokens_details": {"reasoning_tokens": 4},
        });
        let chunks = futures::stream::iter([
            json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": {"content": "Paris"}, "finish_reason": "stop"}
            ]})
            .to_string(),
            json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [],
                   "usage": usage})
            .to_string(),
            "[DONE]".to_owned(),
        ]);
        let seen: Vec<(String, Value)> = super::response_events(turn, chunks, Some(receiver))
            .collect()
            .await;
        let terminal = &seen.last().unwrap().1["response"];
        assert_eq!(terminal["status"], "completed");
        let reported = &terminal["usage"];
        assert_eq!(reported["input_tokens_details"], expected, "{key}");
        assert_eq!(reported["output_tokens_details"]["reasoning_tokens"], 4);
        assert_eq!(reported["total_tokens"], 8);
    }
}

/// The same counters on a STREAMED turn, end to end through the route (not a
/// hand-written chat frame): the chat stream the Responses route consumes is asked
/// for the details whatever `--enable-cache-report` says, and the terminal event
/// reports them once.
#[tokio::test]
async fn streamed_turn_reports_the_real_cached_and_reasoning_counts() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None), json!({"input": "hi", "stream": true})).await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk_counted(rid.as_str(), "Par", false, 2, 1))
        .unwrap();
    sink.try_send(chunk_counted(rid.as_str(), "is", true, 2, 5))
        .unwrap();

    let seen = events(&read_all(served.await.unwrap()).await);
    let terminal = &seen.last().unwrap().1["response"];
    assert_eq!(terminal["status"], "completed");
    assert_eq!(
        terminal["usage"]["input_tokens_details"]["cached_tokens"],
        2
    );
    assert_eq!(
        terminal["usage"]["output_tokens_details"]["reasoning_tokens"],
        5
    );
    assert_eq!(terminal["usage"]["output_tokens"], 2);
    assert_eq!(terminal["usage"]["input_tokens"], 5);
}

/// A scheduler abort's terminal usage survives into the ONE `response.failed`
/// event: the usage frame that follows the error is folded in (cache hit and
/// reasoning included), a later content frame is dropped rather than emitted, and a
/// stream that never states a snapshot invents nothing.
#[tokio::test]
async fn a_failed_stream_keeps_the_final_usage() {
    let content = json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [
        {"index": 0, "delta": {"content": "Par"}, "finish_reason": null}
    ]});
    let error = json!({"error": {
        "message": "timed out", "type": "InternalServerError", "code": 504
    }});
    let usage = json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [],
           "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6,
                     "prompt_tokens_details": {"cached_tokens": 3, "audio_tokens": null},
                     "completion_tokens_details": {"reasoning_tokens": 2}}});
    for (tail, expected_cached) in [
        (vec![usage.to_string()], json!(3)),
        // The turn is over, so the frame after the error is dropped — and it is not
        // mistaken for a usage snapshot.
        (vec![content.to_string(), usage.to_string()], Value::Null),
        (vec![], Value::Null),
    ] {
        let turn = plan(&app_state(senders()), &json!({"input": "hi"}))
            .unwrap_or_else(|failure| panic!("{}", failure.message));
        let (termination, receiver) = oneshot::channel();
        drop(termination);
        let head = vec![content.to_string(), error.to_string()];
        let chunks = futures::stream::iter(head.into_iter().chain(tail));
        let seen: Vec<(String, Value)> = super::response_events(turn, chunks, Some(receiver))
            .collect()
            .await;

        let deltas = seen
            .iter()
            .filter(|(kind, _)| kind == "response.output_text.delta")
            .count();
        assert_eq!(
            deltas, 1,
            "the streamed content once, a dropped frame never: {seen:?}"
        );
        let (kind, payload) = seen.last().unwrap();
        assert_eq!(kind, "response.failed");
        let response = &payload["response"];
        assert_eq!(response["status"], "failed", "still one failed terminal");
        assert_eq!(
            response["error"]["message"], "timed out",
            "original error kept"
        );
        assert_eq!(
            response["usage"]["input_tokens_details"]["cached_tokens"],
            expected_cached
        );
        let expected_reasoning = if expected_cached.is_null() {
            Value::Null
        } else {
            json!(2)
        };
        assert_eq!(
            response["usage"]["output_tokens_details"]["reasoning_tokens"], expected_reasoning,
            "the split rides the cache hit, or neither is stated"
        );
    }
}

/// And through the real route: a scheduler error with no output at all fails the
/// response with the error it reported and NO usage object — the all-zero aggregate the
/// chat producer used to hand over looked exactly like a measured zero.
#[tokio::test]
async fn a_failed_stream_without_any_output_invents_no_usage() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None), json!({"input": "hi", "stream": true})).await;
    let (_, sink, _) = take_generate(&mock).await;
    sink.try_send(ResponseItem::Error(Error::Internal("backend died".into())))
        .unwrap();

    let seen = events(&read_all(served.await.unwrap()).await);
    let (kind, payload) = seen.last().unwrap();
    assert_eq!(kind, "response.failed");
    let response = &payload["response"];
    assert_eq!(response["status"], "failed");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("backend died")),
        "the reported error is passed through: {response}"
    );
    assert_eq!(response["output"], json!([]), "nothing was produced");
    assert!(response["usage"].is_null(), "no usage claim: {response}");
}

/// A bare scheduler abort — no status code, so chat reads it as a plain stop —
/// is a failed response, and the text it did produce stays in the output.
#[tokio::test]
async fn a_bare_abort_fails_the_stream() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None), json!({"input": "hi", "stream": true})).await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "partial",
        Some(json!({"type": "abort"})),
    ))
    .unwrap();

    let seen = events(&read_all(served.await.unwrap()).await);
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(kinds.last().copied(), Some("response.failed"), "{kinds:?}");
    let terminal = &seen.last().unwrap().1["response"];
    assert_eq!(terminal["status"], "failed");
    assert_eq!(terminal["error"]["message"], "Generation aborted");
    assert_eq!(terminal["output"][0]["content"][0]["text"], "partial");
    assert!(seen.iter().all(|(kind, _)| kind != "response.completed"));
}

/// A stream whose sink closes before any terminal frame: partial text is not a
/// completed answer.
#[tokio::test]
async fn a_stream_cut_before_its_terminal_fails() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None), json!({"input": "hi", "stream": true})).await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(rid.as_str(), "Par", false)).unwrap();
    drop(sink);

    let seen = events(&read_all(served.await.unwrap()).await);
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(kinds.last().copied(), Some("response.failed"), "{kinds:?}");
    assert_eq!(
        seen.last().unwrap().1["response"]["error"]["message"],
        "response truncated before completion"
    );
    assert!(
        kinds.contains(&"response.output_text.delta"),
        "the partial text still streamed: {kinds:?}"
    );
}

/// Dropping the stream mid-turn is the client hanging up: the guard the chat
/// stream carries must still abort the scheduler's request.
#[tokio::test]
async fn a_dropped_stream_aborts_the_generation() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None), json!({"input": "hi", "stream": true})).await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(rid.as_str(), "Par", false)).unwrap();

    let response = served.await.unwrap();
    let mut data = response.into_body().into_data_stream();
    let text = read_until(&mut data, "response.output_text.delta").await;
    assert!(text.contains("\"delta\":\"Par\""), "{text}");
    drop(data); // the client hung up

    let source = tokio::time::timeout(Duration::from_secs(5), mock.aborts.recv_async())
        .await
        .expect("no abort reached the scheduler")
        .unwrap();
    assert!(
        matches!(&source, AbortSource::Guard(hung_up) if hung_up.as_str() == rid.as_str()),
        "expected the hung-up rid to abort, got {source:?}",
    );
}

/// The Responses event sequence over a streaming text turn, flushed as the
/// chunks arrive rather than at the end.
#[tokio::test]
async fn stream_events_keep_their_order_and_flush_progressively() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None), json!({"input": "hi", "stream": true})).await;
    let (rid, sink, generate) = take_generate(&mock).await;
    assert!(generate.stream);
    sink.try_send(chunk(rid.as_str(), "Par", false)).unwrap();

    let response = served.await.unwrap();
    let mut data = response.into_body().into_data_stream();
    // First delta out before the turn has even finished.
    let early = read_until(&mut data, "response.output_text.delta").await;
    assert!(early.contains("\"delta\":\"Par\""), "{early}");
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "is",
        Some(json!({"type": "stop", "matched": "end"})),
    ))
    .unwrap();
    let text = read_until(&mut data, "response.completed").await;
    drop(data);

    let seen = events(&format!("{early}{text}"));
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
        "{seen:?}"
    );
    for (position, (kind, payload)) in seen.iter().enumerate() {
        assert_eq!(payload["type"], *kind, "{kind}");
        assert_eq!(payload["sequence_number"], position, "{kind}");
    }
    assert_eq!(seen[0].1["response"]["status"], "in_progress");
    assert_eq!(seen[4].1["delta"], "Par");
    assert_eq!(seen[4].1["output_index"], 0);
    // Logprobs: an empty list while the item streams, absent once it is done.
    assert_eq!(seen[4].1["logprobs"], json!([]));
    assert_eq!(seen[6].1["logprobs"], json!([]));
    assert_eq!(seen[6].1["text"], "Paris");
    assert_eq!(seen[8].1["item"]["content"][0]["text"], "Paris");
    let terminal = &seen[9].1["response"];
    assert_eq!(terminal["status"], "completed");
    assert_eq!(terminal["usage"]["output_tokens"], 2);
    assert_eq!(terminal["usage"]["input_tokens"], 5);
    assert_eq!(terminal["output"][0]["content"][0]["text"], "Paris");
}

/// The chat wire rewrites a length stop that carried a call to `tool_calls`;
/// the Responses status comes from the scheduler's own reason, not that mapping.
#[tokio::test]
async fn a_wire_finish_reason_cannot_hide_a_length_stop() {
    let turn = plan(
        &app_state(senders()),
        &json!({"input": "hi", "max_output_tokens": 3}),
    )
    .unwrap_or_else(|failure| panic!("{}", failure.message));
    let (termination, receiver) = oneshot::channel();
    termination.send("length".to_owned()).unwrap();
    let chunks = futures::stream::iter([
        json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {"content": "Paris"}, "finish_reason": null}
        ]})
        .to_string(),
        json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
        ]})
        .to_string(),
        json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [],
               "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}})
        .to_string(),
        "[DONE]".to_owned(),
    ]);

    let seen: Vec<(String, Value)> = super::response_events(turn, chunks, Some(receiver))
        .collect()
        .await;
    let (kind, payload) = seen.last().unwrap();
    assert_eq!(kind, "response.incomplete");
    let response = &payload["response"];
    assert_eq!(response["status"], "incomplete");
    assert_eq!(
        response["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(response["usage"]["output_tokens"], 3);
    assert_eq!(response["output"][0]["content"][0]["text"], "Paris");
}

/// The model request always gets the effort that was asked for; only the four
/// values the deployed SDK's `reasoning.effort` enum knows echo back, the rest
/// echo null so our own reply passes client-side response validation.
#[test]
fn only_sdk_known_reasoning_efforts_echo_back() {
    for (effort, echoed) in [
        ("minimal", json!("minimal")),
        ("low", json!("low")),
        ("medium", json!("medium")),
        ("high", json!("high")),
        ("xhigh", Value::Null),
        ("max", Value::Null),
        ("none", Value::Null),
    ] {
        let turn = plan(
            &app_state(senders()),
            &json!({"input": "hi", "reasoning": {"effort": effort}}),
        )
        .unwrap_or_else(|failure| panic!("{}", failure.message));
        assert_eq!(
            serde_json::to_value(&turn.chat.reasoning_effort).unwrap(),
            json!(effort),
            "{effort} must stay effective on the model request"
        );
        assert_eq!(turn.echo["reasoning"]["effort"], echoed, "{effort}");
    }
}

/// A shutdown-state inbox refuses before the stream opens — a plain HTTP 503,
/// not the chat route's 200-plus-error-frame shape, because nothing has been
/// committed to a stream yet.
#[tokio::test]
async fn a_closed_inbox_refuses_a_stream_before_it_opens() {
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        post_json(
            app(senders_closed(), None),
            "/v1/responses",
            json!({"input": "hi", "stream": true}),
        ),
    )
    .await
    .expect("no answer");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with("application/json"))
    );
    let value = body_json(response).await;
    assert_eq!(value["error"]["message"], "service unavailable");
    assert_eq!(value["error"]["code"], 503);
    assert_eq!(value["error"]["type"], "InternalServerError");
}

/// Every option this stateless route cannot honour, and every shape it does not
/// implement, is refused by name — before anything reaches the scheduler, so a
/// refusal can never half-run a turn.
#[tokio::test]
async fn stateful_and_unsupported_options_are_refused_before_submit() {
    let (senders, mock) = mock_scheduler();
    let app = app(senders, None);
    for (body, param) in [
        // Server-side state the route does not have.
        (json!({"input": "hi", "store": true}), "store"),
        (
            json!({"input": "hi", "previous_response_id": "resp_x"}),
            "previous_response_id",
        ),
        (json!({"input": "hi", "background": true}), "background"),
        (json!({"input": "hi", "truncation": "auto"}), "truncation"),
        (
            json!({"input": "hi", "include": ["message.output_text.logprobs"]}),
            "include",
        ),
        (json!({"input": "hi", "prompt": {"id": "pt_x"}}), "prompt"),
        (json!({"input": "hi", "top_logprobs": 2}), "top_logprobs"),
        // Shapes this layer does not implement, rather than quietly dropping.
        (json!({"input": "hi", "n": 2}), "n"),
        (json!({"input": "hi", "model": "other"}), "model"),
        (json!({"input": ""}), "input"),
        (json!({"input": []}), "input"),
        (json!({"instructions": "be brief"}), "input"),
        (
            json!({"input": [{"type": "computer_call", "call_id": "c"}]}),
            "input",
        ),
        (
            json!({"input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": "http://example.com/x.png"}
            ]}]}),
            "input",
        ),
        (
            json!({"input": "hi", "tools": [{"type": "web_search"}]}),
            "tools",
        ),
        // A callable inventory this layer will not flatten: a namespace with no
        // members to name, a member it cannot run, and two leaves that would
        // collide into one identity.
        (
            json!({"input": "hi", "tools": [{"type": "namespace", "name": "db"}]}),
            "tools",
        ),
        (
            json!({"input": "hi", "tools": [{"type": "namespace", "tools": [{"type": "function", "name": "q"}]}]}),
            "tools",
        ),
        (
            json!({"input": "hi", "tools": [{"type": "namespace", "name": "db", "tools": [{"type": "web_search", "name": "q"}]}]}),
            "tools",
        ),
        (
            json!({"input": "hi", "tools": [{"type": "function", "name": "a"}, {"type": "custom", "name": "a"}]}),
            "tools",
        ),
        // A replayed call with nothing to render: no name, no payload, a
        // namespace that is neither a string nor absent.
        (
            json!({"input": [{"type": "custom_tool_call", "call_id": "c", "name": "x"}]}),
            "input",
        ),
        (
            json!({"input": [{"type": "custom_tool_call", "call_id": "c", "name": "x", "input": 5}]}),
            "input",
        ),
        (
            json!({"input": [{"type": "function_call", "call_id": "c", "namespace": "db"}]}),
            "input",
        ),
        (
            json!({"input": [{"type": "function_call", "call_id": "c", "name": "q", "namespace": 5}]}),
            "input",
        ),
        // A call with no identity at all: no call_id and no item id to fall back
        // on means its output could never be matched up.
        (
            json!({"input": [{"type": "custom_tool_call", "call_id": "", "name": "x", "input": "y"}]}),
            "input",
        ),
        (
            json!({"input": [{"type": "function_call", "call_id": null, "id": "", "name": "x", "arguments": {}}]}),
            "input",
        ),
        (json!({"input": "hi", "tools": "get_weather"}), "tools"),
        (json!({"input": "hi", "tool_choice": "mine"}), "tool_choice"),
        (
            json!({"input": "hi", "tool_choice": {"type": "function", "name": "absent"}}),
            "tool_choice",
        ),
        // A choice that names a namespace member the request never declared:
        // history alone does not make a tool callable again.
        (
            json!({"input": "hi", "tools": [{"type": "function", "name": "a"}],
                   "tool_choice": {"type": "function", "name": "query", "namespace": "db"}}),
            "tool_choice",
        ),
        (
            json!({"input": "hi", "reasoning": {"effort": "sideways"}}),
            "reasoning",
        ),
        (
            json!({"input": "hi", "text": {"format": {"type": "audio"}}}),
            "text",
        ),
        // A tool result is text here: media in one has nowhere to go.
        (
            json!({"input": [{"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_image", "image_url": "http://example.com/x.png"}
            ]}]}),
            "input",
        ),
        (
            json!({"input": [{"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "mystery", "text": "x"}
            ]}]}),
            "input",
        ),
    ] {
        // Bounded, so a regression that stops refusing (and starts waiting on a
        // scheduler that will never answer) fails loudly instead of hanging.
        let response = match tokio::time::timeout(
            Duration::from_secs(5),
            post_json(app.clone(), "/v1/responses", body.clone()),
        )
        .await
        {
            Ok(response) => response,
            Err(_) => panic!("{body} -> never answered, so it was not refused"),
        };
        let value = body_json(response).await;
        assert_eq!(value["error"]["param"], param, "{body} -> {value}");
        assert_eq!(value["error"]["code"], 400, "{body} -> {value}");
    }
    assert!(
        mock.intake.is_empty(),
        "a refusal must never reach the scheduler"
    );
}

/// The OpenAI router over a template a test can render tool results with. The
/// built-in chatml spec has no tool role (Python's legacy templates do not
/// either), so a HuggingFace template is written to a temp tokenizer config and
/// loaded through the route's own loader — no tokenizer needed, the renderer
/// takes the template out of the config.
fn tool_turn_app(senders: Senders, parser: Option<&str>) -> Router<()> {
    let dir = std::env::temp_dir().join(format!(
        "sglang-responses-test-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let config = dir.join("tokenizer_config.json");
    // Roles and calls in plain text: what matters here is that the call and its
    // result reach the prompt at all, not the exact special tokens a model uses.
    std::fs::write(
        &config,
        json!({
            "chat_template": concat!(
                "{% for message in messages %}",
                "{{ message['role'] }}: ",
                "{% if message['tool_calls'] %}",
                "{% for call in message['tool_calls'] %}call {{ call['function']['name'] }} {{ call['function']['arguments'] }} {% endfor %}",
                "{% else %}{{ message['content'] }}{% endif %}\n",
                "{% endfor %}",
            ),
        })
        .to_string(),
    )
    .expect("temp tokenizer config");
    let formatter = super::super::template::load_chat_formatter(config.to_str(), None, None)
        .unwrap_or_else(|error| panic!("test template failed to load: {error}"));
    let _ = std::fs::remove_dir_all(&dir);
    let state = Arc::new(AppState {
        senders,
        response_buf: 8,
        server_args: Arc::new(ServerArgs {
            served_model_name: "model".into(),
            tool_call_parser: parser.map(str::to_owned),
            ..Default::default()
        }),
        chat_formatter: Some(formatter),
        tokenizer: None,
        response_activity: Default::default(),
    });
    routes().with_state(state)
}

/// A tool turn end to end: the assistant call and its result must reach the
/// prompt the scheduler is given (Python's Responses handler inherits the chat
/// pipeline exactly this way), and the model's answer comes back as a
/// Responses message item with the tool result in the usage-bearing reply.
#[tokio::test]
async fn a_tool_result_renders_into_the_submitted_prompt() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        tool_turn_app(senders, Some("llama3")),
        json!({
            "input": [
                {"role": "user", "content": "weather in Paris?"},
                {
                    "type": "function_call", "call_id": "call_1",
                    "name": "get_weather", "arguments": {"city": "Paris"}
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "3C"}
            ],
            "tools": [{"type": "function", "name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}
            }}],
        }),
    )
    .await;

    let (rid, sink, generate) = take_generate(&mock).await;
    // The renderer trims the newline that follows a block tag, and renders call
    // arguments as a map, so compare on whitespace-stripped text rather than on
    // an exact prompt layout.
    let prompt = generate
        .text
        .unwrap_or_default()
        .replace(['\n', '\r'], " ")
        .replace("  ", " ");
    assert!(
        prompt.contains("user: weather in Paris?"),
        "input missing: {prompt:?}"
    );
    assert!(
        prompt.contains("assistant: call get_weather"),
        "the call did not render: {prompt:?}"
    );
    assert!(
        prompt.contains("\"city\"") && prompt.contains("Paris"),
        "the call arguments did not render: {prompt:?}"
    );
    assert!(
        prompt.contains("tool: 3C"),
        "the tool result did not render: {prompt:?}"
    );
    sink.try_send(chunk(rid.as_str(), "It is 3C in Paris.", true))
        .unwrap();

    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["status"], "completed", "{value}");
    assert_eq!(
        value["output"][0]["content"][0]["text"],
        "It is 3C in Paris."
    );
}

/// A turn the model ends with a call: the chat route's own tool parser produces
/// the deltas, and they come back as Responses `function_call` events and a
/// completed output item — a round trip through the parser, not a copy of it.
#[tokio::test]
async fn a_parsed_tool_call_round_trips_as_a_function_call_item() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, Some("llama3")),
        json!({
            "input": "weather in Paris?",
            "stream": true,
            "tools": [{"type": "function", "name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}
            }}],
        }),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(
        rid.as_str(),
        r#"{"name":"get_weather","parameters":{"city":"Paris"}}"#,
        false,
    ))
    .unwrap();
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "",
        Some(json!({"type": "stop", "matched": "end"})),
    ))
    .unwrap();

    let seen = events(&read_all(served.await.unwrap()).await);
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    for kind in [
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
    ] {
        assert!(kinds.contains(&kind), "{kind} missing from {kinds:?}");
    }
    assert_eq!(
        kinds.last().copied(),
        Some("response.completed"),
        "{kinds:?}"
    );
    let item = &seen.last().unwrap().1["response"]["output"][0];
    assert_eq!(item["type"], "function_call");
    assert_eq!(item["name"], "get_weather");
    assert!(
        item["arguments"].as_str().unwrap().contains("Paris"),
        "{item}"
    );
    assert!(
        item["call_id"].as_str().is_some_and(|id| !id.is_empty()),
        "{item}"
    );
    assert!(
        !kinds.contains(&"response.output_text.delta"),
        "a call is not commentary: {kinds:?}"
    );
}

// ---------------------------------------------------------------------------
// Codex-style tools: namespaced and custom (freeform) tools, their identities,
// and their input / output across replay and streaming.
// ---------------------------------------------------------------------------

/// The one-property schema a custom tool is advertised to the model as.
fn shim_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {"input": {"type": "string", "description": "The freeform text payload for this tool."}},
        "required": ["input"],
        "additionalProperties": false,
    })
}

fn tool_names(tools: &Value) -> Vec<&str> {
    tools
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect()
}

/// One chat chunk whose delta carries one piece of tool call `index`.
fn call_chunk(index: u64, id: Option<&str>, name: Option<&str>, arguments: &str) -> Value {
    let mut function = json!({"arguments": arguments});
    if let Some(name) = name {
        function["name"] = json!(name);
    }
    let mut call = json!({"index": index, "type": "function", "function": function});
    if let Some(id) = id {
        call["id"] = json!(id);
    }
    json!({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]})
}

/// The same chunk with plain commentary riding in the very same delta, which is
/// what a parser that hands back `(text, calls)` per increment produces.
fn with_text(mut frame: Value, text: &str) -> Value {
    frame["choices"][0]["delta"]["content"] = json!(text);
    frame
}

/// Translate canned chat chunks into the Responses event sequence, with the
/// scheduler's own termination kind on the side channel. The chunks are fed as
/// the route receives them, so a test sees the sequence a client sees.
async fn translate(request: Value, frames: Vec<Value>, termination: &str) -> Vec<(String, Value)> {
    translate_frames(
        request,
        frames.into_iter().map(|frame| frame.to_string()).collect(),
        Some(termination),
    )
    .await
    .0
}

/// The same over raw frames — so a test can feed a frame the reader cannot parse
/// — returning the events and how many frames the translator polled. A `None`
/// termination drops the side channel, which is what a stream cut before its
/// terminal looks like.
async fn translate_frames(
    request: Value,
    frames: Vec<String>,
    termination: Option<&str>,
) -> (Vec<(String, Value)>, usize) {
    let plan = plan(&app_state(senders()), &request)
        .unwrap_or_else(|failure| panic!("{}", failure.message));
    let (sender, receiver) = oneshot::channel();
    let termination = termination.map(|kind| {
        sender.send(kind.to_owned()).unwrap();
        receiver
    });
    let polled = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&polled);
    let seen = response_events(
        plan,
        futures::stream::iter(frames).inspect(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        }),
        termination,
    )
    .collect()
    .await;
    (seen, polled.load(Ordering::SeqCst))
}

fn kinds(seen: &[(String, Value)]) -> Vec<&str> {
    seen.iter().map(|(kind, _)| kind.as_str()).collect()
}

/// A mixed inventory reaches the chat core as flat function tools: a namespace
/// member under its derived spelling with the namespace text folded into its
/// description, and a custom tool shimmed as one `input` string whose grammar is
/// described rather than constrained (the parser cannot scope a grammar to the
/// payload inside the model's own call envelope). The table is the checked-in
/// Python reference's (`responses_adapters.expand_tool_namespaces`) for the same
/// inventory — including `db.query`, escalated because a flat tool already holds
/// the level-0 spelling `db__query`.
#[test]
fn a_mixed_inventory_flattens_namespaces_and_shims_custom_tools() {
    let tools = json!([
        {"type": "namespace", "name": "db", "description": "Database tools.", "tools": [
            {"type": "function", "name": "query", "description": "Run SQL.", "parameters": {"type": "object"}},
            {"type": "custom", "name": "run", "format": {"type": "grammar", "syntax": "lark", "definition": "start: /x/"}}
        ]},
        {"type": "function", "name": "query", "parameters": {"type": "object", "properties": {}}},
        {"type": "custom", "name": "apply_patch", "description": "Apply a diff."}
    ]);
    let turn = plan(
        &app_state(senders()),
        &json!({"input": "hi", "tools": tools}),
    )
    .unwrap_or_else(|failure| panic!("{}", failure.message));
    let chat = serde_json::to_value(&turn.chat.tools).unwrap();

    assert_eq!(
        tool_names(&chat),
        ["db__query", "db__run", "query", "apply_patch"],
        "{chat}"
    );
    assert_eq!(
        chat[0]["function"]["description"],
        "Database tools.\n\nRun SQL."
    );
    assert_eq!(
        chat[1]["function"]["description"],
        "Database tools.\n\nThe payload must conform to this lark grammar:\nstart: /x/"
    );
    assert_eq!(chat[3]["function"]["description"], "Apply a diff.");
    assert!(
        chat[2]["function"]
            .get("description")
            .is_none_or(|value| value.is_null()),
        "an undescribed tool gains no text: {chat}"
    );
    assert_eq!(chat[1]["function"]["parameters"], shim_parameters());
    assert_eq!(chat[3]["function"]["parameters"], shim_parameters());
    // The client's own inventory echoes back untouched, not the flattened one.
    assert_eq!(turn.echo["tools"], tools);
}

/// Only the contested identity moves. A flat tool keeps its own name however a
/// namespace would flatten onto it, and a namespace member whose level-0 and
/// level-1 spellings are both taken escalates once more — deterministically, by
/// identity, never by the order the inventory arrived.
#[test]
fn a_contested_spelling_escalates_without_renaming_anything_else() {
    let turn = plan(
        &app_state(senders()),
        &json!({
            "input": "hi",
            "tools": [
                {"type": "namespace", "name": "db", "tools": [
                    {"type": "function", "name": "query", "parameters": {"type": "object"}}
                ]},
                {"type": "function", "name": "db__query", "parameters": {"type": "object"}},
                {"type": "function", "name": "db.query", "parameters": {"type": "object"}}
            ],
        }),
    )
    .unwrap_or_else(|failure| panic!("{}", failure.message));
    let chat = serde_json::to_value(&turn.chat.tools).unwrap();
    assert_eq!(
        tool_names(&chat),
        ["db%2Equery", "db__query", "db.query"],
        "{chat}"
    );
    // The escalated spelling still routes to the namespace member it was bound
    // to, so the call that comes back can be named as the client named it.
    let identity = turn
        .identities
        .wire_identity("db%2Equery")
        .expect("the namespace member is callable under its escalated spelling");
    assert_eq!(identity.name, "query");
    assert_eq!(identity.namespace.as_deref(), Some("db"));
    assert!(
        turn.identities
            .wire_identity("db.query")
            .is_some_and(|identity| identity.namespace.is_none()),
        "the flat literal keeps its own identity"
    );
}

/// A named choice that points at a namespace member constrains the parser with
/// the flat spelling and echoes the identity the client sent; the same pair under
/// `custom` echoes as `custom`.
#[test]
fn a_named_tool_choice_constrains_the_flat_name_and_echoes_the_identity() {
    let tools = json!([
        {"type": "namespace", "name": "db", "tools": [
            {"type": "function", "name": "query", "parameters": {"type": "object"}}
        ]},
        {"type": "custom", "name": "apply_patch"}
    ]);
    for (choice, name) in [
        (
            json!({"type": "function", "name": "query", "namespace": "db"}),
            "db__query",
        ),
        (
            json!({"type": "custom", "name": "apply_patch"}),
            "apply_patch",
        ),
    ] {
        let turn = plan(
            &app_state(senders()),
            &json!({"input": "hi", "tools": tools, "tool_choice": choice}),
        )
        .unwrap_or_else(|failure| panic!("{}", failure.message));
        assert_eq!(
            serde_json::to_value(&turn.chat.tool_choice).unwrap(),
            json!({"type": "function", "function": {"name": name}}),
            "{choice}"
        );
        assert_eq!(turn.echo["tool_choice"], choice, "{choice}");
    }
}

/// Replayed calls are history, not a fresh declaration: a `function_call` names
/// the namespace member under the spelling the model was shown, a
/// `custom_tool_call`'s freeform input rides as the shim's `input` argument, and
/// both kinds of output land in the `tool` message their `call_id` points at. A
/// call for a tool this request no longer declares still gets a spelling of its
/// own (here `old.query`, pushed off the flat `old__query`) and stays
/// uncallable.
#[test]
fn a_replayed_call_and_custom_input_render_under_their_bound_names() {
    let turns = messages(json!({
        "input": [
            {"role": "user", "content": "patch it"},
            {"type": "function_call", "call_id": "call_1", "name": "query", "namespace": "db",
             "arguments": {"q": "select 1"}},
            {"type": "function_call_output", "call_id": "call_1", "output": "1 row"},
            {"type": "custom_tool_call", "call_id": "call_2", "name": "apply_patch",
             "input": "--- a\n+++ \"b\"\n"},
            {"type": "custom_tool_call_output", "call_id": "call_2", "output": [
                {"type": "output_text", "text": "ok"}
            ]},
            {"type": "function_call", "call_id": "call_3", "name": "query", "namespace": "old"},
            {"type": "function_call_output", "call_id": "call_3", "output": "gone"}
        ],
        "tools": [
            {"type": "namespace", "name": "db", "tools": [
                {"type": "function", "name": "query", "parameters": {"type": "object"}}
            ]},
            {"type": "custom", "name": "apply_patch"},
            {"type": "function", "name": "old__query", "parameters": {"type": "object"}}
        ]
    }));
    let calls = || -> Vec<(String, String)> {
        turns
            .iter()
            .flat_map(|turn| turn["tool_calls"].as_array().cloned().unwrap_or_default())
            .map(|call| {
                (
                    call["function"]["name"].as_str().unwrap().to_owned(),
                    call["function"]["arguments"].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    };
    assert_eq!(
        calls(),
        [
            ("db__query".to_owned(), r#"{"q":"select 1"}"#.to_owned()),
            (
                "apply_patch".to_owned(),
                r#"{"input":"--- a\n+++ \"b\"\n"}"#.to_owned()
            ),
            ("old.query".to_owned(), "{}".to_owned()),
        ],
        "{turns:?}"
    );
    for (index, (call_id, content)) in [("call_1", "1 row"), ("call_2", "ok"), ("call_3", "gone")]
        .iter()
        .enumerate()
    {
        assert_eq!(
            turns[2 + index * 2],
            json!({"role": "tool", "tool_call_id": call_id, "content": content}),
            "tool output must key back to its call by call_id"
        );
    }
}

/// The partial shim only streams what it can decode: an escape split across
/// fragments waits for its digits, an unknown escape ends the payload, and the
/// payload key is found by decoding whole fields rather than by searching for a
/// substring a nested `input` could satisfy. Values match the Python reference's
/// `decode_custom_tool_input` / `decode_custom_tool_input_prefix` on the same
/// buffers.
#[test]
fn a_partial_custom_input_streams_only_fully_decodable_text() {
    let mut buffer = String::new();
    let mut streamed = Vec::new();
    for fragment in [
        r#"{"input": ""#,
        r#"line one\n"#,
        "\"quoted\" \\u2603 \\ud83d\\ude00",
        r"\q",
        "q",
        "\"",
        r#", "other": 1}"#,
    ] {
        buffer.push_str(fragment);
        streamed.push(decode_custom_tool_input_prefix(&buffer));
    }
    assert_eq!(
        streamed,
        [
            "",
            "line one\n",
            "line one\n",
            "line one\n",
            "line one\n",
            "line one\n",
            "line one\n"
        ],
        "the payload stops at its closing quote, whatever follows"
    );
    assert_eq!(decode_custom_tool_input_prefix(r#"{"input": "a"#), "a");
    assert_eq!(decode_custom_tool_input_prefix(r#"{"input": "a\u"#), "a");
    assert_eq!(
        decode_custom_tool_input_prefix(r#"{"input": "a\u00"#),
        "a",
        "half an escape is not a character"
    );
    assert_eq!(
        decode_custom_tool_input_prefix(r#"{"other": {"input": "x"}, "input": "real"}"#),
        "real"
    );
    assert_eq!(
        decode_custom_tool_input_prefix(r#"{"input": 5, "x": "y"}"#),
        ""
    );
    assert_eq!(decode_custom_tool_input_prefix(""), "");
    assert_eq!(decode_custom_tool_input_prefix("bare text"), "");

    // A finished call falls back to the raw text rather than dropping it, and a
    // duplicate key reads as the last one wins — which is what the stream close
    // below compares against.
    assert_eq!(decode_custom_tool_input("not json"), "not json");
    assert_eq!(decode_custom_tool_input(r#"{"anything":"else"}"#), "else");
    assert_eq!(
        decode_custom_tool_input(r#"{"a":"1","b":"2"}"#),
        r#"{"a":"1","b":"2"}"#
    );
    assert_eq!(
        decode_custom_tool_input(r#"{"input":"one","input":"two"}"#),
        "two"
    );
    let payload = "line one\n\"quoted\" \\ back\ttab \u{2603} \u{1F600} end";
    assert_eq!(
        decode_custom_tool_input(&encode_custom_tool_input(payload)),
        payload
    );

    // A cap can end a call inside the object wrapper, or before any of it, while
    // text that could never become that wrapper is the finished bare payload.
    assert!(custom_input_is_truncated(r#"{"input":"hel"#));
    assert!(custom_input_is_truncated("{"));
    assert!(custom_input_is_truncated(""));
    assert!(!custom_input_is_truncated(r#"{"input":"go"}"#));
    for bare in [
        "-",
        "[",
        "n",
        "f",
        "tr",
        "t",
        "{ this is a patch",
        "*** Begin Patch",
    ] {
        assert!(
            !custom_input_is_truncated(bare),
            "{bare} never opened a wrapper"
        );
    }
}

/// A custom call streamed in fragments: each `custom_tool_call_input.delta` is
/// already-unescaped text (a split `\u` escape waits for its digits instead of
/// leaking a backslash), the item added for the call is a `custom_tool_call` with
/// no `status`, and the text the deltas carry is exactly what the `done` event and
/// the terminal `response.output` item report.
#[tokio::test]
async fn a_streamed_custom_input_unescapes_across_deltas_and_matches_its_item() {
    let seen = translate(
        json!({
            "input": "patch it",
            "stream": true,
            "tools": [{"type": "custom", "name": "apply_patch"}],
        }),
        vec![
            call_chunk(0, Some("call_9"), Some("apply_patch"), r#"{"input":"pa"#),
            // A lone backslash is nothing yet: the delta that follows carries it.
            call_chunk(0, None, None, r#"tch \"#),
            call_chunk(0, None, None, r#"u00e9\n"#),
            call_chunk(0, None, None, r#""}"#),
        ],
        "stop",
    )
    .await;
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let added = &seen[2].1["item"];
    assert_eq!(
        added,
        &json!({
            "id": added["id"], "type": "custom_tool_call", "call_id": "call_9",
            "name": "apply_patch", "input": "",
        }),
        "a custom call item carries no status: {added}"
    );
    let deltas: String = seen[3..6]
        .iter()
        .map(|(_, payload)| payload["delta"].as_str().unwrap())
        .collect();
    assert_eq!(
        deltas, "patch é\n",
        "each delta is payload text, no JSON wrapper"
    );
    assert_eq!(seen[3].1["delta"], "pa", "text decodes as it arrives");
    assert_eq!(
        seen[4].1["delta"], "tch ",
        "a lone trailing backslash is held back, not leaked"
    );
    assert_eq!(
        seen[5].1["delta"], "é\n",
        "a split escape arrives whole, without its backslash"
    );
    assert_eq!(seen[6].1["input"], "patch é\n");
    let item = &seen[7].1["item"];
    assert_eq!(item["type"], "custom_tool_call");
    assert_eq!(
        item["input"], deltas,
        "the item must report what was streamed"
    );
    assert_eq!(item["call_id"], "call_9");
    // Terminal parity: the finished response carries the item the stream closed.
    let output = &seen[8].1["response"]["output"];
    assert_eq!(output, &json!([item]));
    for (position, (_, payload)) in seen.iter().enumerate() {
        assert_eq!(payload["sequence_number"], position, "{kinds:?}");
    }
}

/// A namespaced member and an unknown name both come back by what the client can
/// act on: the member is reported under the identity it was declared with, not
/// the flattened spelling the model emitted, and a name this request never
/// advertised is passed through rather than guessed apart at a separator.
#[tokio::test]
async fn a_streamed_call_reports_the_identity_the_client_declared() {
    let seen = translate(
        json!({
            "input": "select",
            "stream": true,
            "tools": [{"type": "namespace", "name": "db", "tools": [
                {"type": "function", "name": "query", "parameters": {"type": "object"}},
                {"type": "custom", "name": "run"}
            ]}],
        }),
        vec![
            call_chunk(0, Some("call_a"), Some("db__query"), r#"{"q":"select 1"#),
            call_chunk(1, Some("call_b"), Some("mystery__tool"), "{}"),
            call_chunk(2, Some("call_c"), Some("db__run"), r#"{"input":"go"}"#),
            call_chunk(0, None, None, r#""}"#),
        ],
        "stop",
    )
    .await;
    let names = seen
        .iter()
        .filter(|(kind, _)| kind == "response.function_call_arguments.done")
        .map(|(_, payload)| {
            (
                payload["name"].clone(),
                payload["namespace"].clone(),
                payload["arguments"].clone(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            (json!("query"), json!("db"), json!(r#"{"q":"select 1"}"#)),
            (json!("mystery__tool"), Value::Null, json!("{}")),
        ],
        "a flattened name comes back as a name and a namespace; an undeclared one \
         is passed through whole"
    );
    let added = seen
        .iter()
        .filter(|(kind, _)| kind == "response.output_item.added")
        .map(|(_, payload)| payload["item"].clone())
        .collect::<Vec<_>>();
    assert_eq!(
        added,
        [
            json!({"id": added[0]["id"], "type": "function_call", "call_id": "call_a",
                   "name": "query", "namespace": "db", "arguments": "", "status": "in_progress"}),
            json!({"id": added[1]["id"], "type": "function_call", "call_id": "call_b",
                   "name": "mystery__tool", "arguments": "", "status": "in_progress"}),
            // A namespaced custom member is a custom call under its own name:
            // both derivations apply at once, and the payload replaces arguments.
            json!({"id": added[2]["id"], "type": "custom_tool_call", "call_id": "call_c",
                   "name": "run", "namespace": "db", "input": ""}),
        ]
    );
    let custom = seen
        .iter()
        .find(|(kind, _)| kind == "response.custom_tool_call_input.done")
        .expect("a namespaced custom call streams its payload")
        .1
        .clone();
    assert_eq!(custom["input"], "go");
    assert_eq!(custom["item_id"], added[2]["id"]);
    let output = seen.last().unwrap().1["response"]["output"]
        .as_array()
        .unwrap();
    assert_eq!(output.len(), 3, "all three calls closed: {output:?}");
    // The closed item is the added one, filled in — same ids, same identity.
    for (item, open) in output.iter().zip(&added) {
        for key in ["id", "type", "call_id", "name"] {
            assert_eq!(item[key], open[key], "{item} vs {open}");
        }
        assert_eq!(item.get("namespace"), open.get("namespace"));
    }
    assert_eq!(output[0]["arguments"], r#"{"q":"select 1"}"#);
    assert_eq!(output[0]["status"], "completed");
    assert_eq!(output[2]["input"], "go");
    assert!(output[2].get("status").is_none(), "{}", output[2]);
}

/// A custom call whose arguments never were a shim is still a usable call: bare
/// text is what the payload falls back to, so the whole input arrives as one
/// delta at the close instead of being dropped with the wrapper.
#[tokio::test]
async fn a_custom_call_that_ignored_its_shim_keeps_its_bare_payload() {
    let seen = translate(
        json!({
            "input": "patch it",
            "stream": true,
            "tools": [{"type": "custom", "name": "apply_patch"}],
        }),
        vec![call_chunk(
            0,
            Some("call_9"),
            Some("apply_patch"),
            "*** Begin Patch",
        )],
        "stop",
    )
    .await;
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
            "response.completed",
        ],
        "the payload arrives at the close, undropped: {kinds:?}"
    );
    assert_eq!(seen[3].1["delta"], "*** Begin Patch");
    assert_eq!(seen[4].1["input"], "*** Begin Patch");
    assert_eq!(seen[5].1["item"]["input"], "*** Begin Patch");
}

/// A model that changes the payload after the client already read it fails the
/// turn: a call is executed on what the client saw, so a finished input that
/// contradicts the streamed prefix is reported, not quietly replaced.
#[tokio::test]
async fn a_custom_input_that_contradicts_its_streamed_prefix_fails_the_turn() {
    let seen = translate(
        json!({
            "input": "patch it",
            "stream": true,
            "tools": [{"type": "custom", "name": "apply_patch"}],
        }),
        // A duplicate key: the prefix streamed `one`, the finished call says two.
        vec![call_chunk(
            0,
            Some("call_9"),
            Some("apply_patch"),
            r#"{"input":"one","input":"two"}"#,
        )],
        "stop",
    )
    .await;
    let last = seen.last().unwrap();
    assert_eq!(last.0, "response.failed");
    assert_eq!(last.1["response"]["status"], "failed");
    assert_eq!(
        last.1["response"]["error"]["message"],
        "Custom tool input conflicts with its streamed prefix."
    );
    assert!(
        !seen
            .iter()
            .any(|(kind, _)| kind == "response.custom_tool_call_input.done"),
        "an input that cannot be honoured is never reported as done"
    );
    assert_eq!(
        last.1["response"]["output"],
        json!([]),
        "nothing closed cleanly"
    );
}

/// A custom tool turn through the router: the chat parser hands back the shim
/// call, and the reply carries a `custom_tool_call` output item whose `input` is
/// the unescaped payload — the same conversion the streaming path runs.
#[tokio::test]
async fn a_custom_tool_call_comes_back_as_a_custom_tool_call_item() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, Some("llama3")),
        json!({
            "input": "patch it",
            "tools": [{"type": "custom", "name": "apply_patch", "description": "Apply a diff."}],
        }),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(
        rid.as_str(),
        r#"{"name":"apply_patch","parameters":{"input":"--- a\n+++ b"}}"#,
        true,
    ))
    .unwrap();

    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["status"], "completed", "{value}");
    let item = &value["output"][0];
    assert_eq!(item["type"], "custom_tool_call", "{item}");
    assert_eq!(item["input"], "--- a\n+++ b", "{item}");
    assert_eq!(item["name"], "apply_patch");
    assert!(item["call_id"].as_str().is_some_and(|id| !id.is_empty()));
    assert!(
        item.get("status").is_none(),
        "no status on a custom item: {item}"
    );
    assert!(
        item.get("arguments").is_none(),
        "no arguments on a custom item: {item}"
    );
}

/// A custom call and its result render into the follow-up turn's prompt: the
/// payload reaches the template inside the call, and the `custom_tool_call_output`
/// lands as the tool result its `call_id` names — otherwise the replay is a
/// conversation the model cannot continue.
#[tokio::test]
async fn a_custom_tool_result_renders_into_the_follow_up_prompt() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        tool_turn_app(senders, Some("llama3")),
        json!({
            "input": [
                {"role": "user", "content": "patch it"},
                {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch",
                 "input": "--- a\n+++ b"},
                {"type": "custom_tool_call_output", "call_id": "call_1", "output": "patched"}
            ],
            "tools": [{"type": "custom", "name": "apply_patch"}],
        }),
    )
    .await;
    let (rid, sink, generate) = take_generate(&mock).await;
    let prompt = generate
        .text
        .unwrap_or_default()
        .replace(['\n', '\r'], " ")
        .replace("  ", " ");
    assert!(
        prompt.contains("assistant: call apply_patch"),
        "the call did not render: {prompt:?}"
    );
    assert!(
        prompt.contains("input") && prompt.contains("--- a") && prompt.contains("+++ b"),
        "the custom input did not render: {prompt:?}"
    );
    assert!(
        prompt.contains("tool: patched"),
        "the tool result did not render: {prompt:?}"
    );
    sink.try_send(chunk(rid.as_str(), "Patch applied.", true))
        .unwrap();
    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["status"], "completed", "{value}");
    assert_eq!(value["output"][0]["content"][0]["text"], "Patch applied.");
}

/// A replayed call whose `call_id` is absent, null or empty keeps the item's own
/// `id` as the identity its output refers to (Python's `call_id or id`), and a
/// real `call_id` still wins over an `id` that came along for the ride.
#[test]
fn a_replayed_call_falls_back_to_its_item_id_for_the_output_to_key_on() {
    let turns = messages(json!({
        "input": [
            {"type": "custom_tool_call", "call_id": null, "id": "c1", "name": "apply_patch",
             "input": "text"},
            {"type": "custom_tool_call_output", "call_id": "c1", "output": "ok"},
            {"type": "function_call", "call_id": "", "id": "c2", "name": "get",
             "namespace": "db", "arguments": {}},
            {"type": "function_call_output", "call_id": "c2", "output": "3C"},
            {"type": "function_call", "call_id": "call_3", "id": "fc_uninteresting",
             "name": "get", "namespace": "db"},
            {"type": "function_call_output", "call_id": "call_3", "output": "done"}
        ],
        "tools": [
            {"type": "custom", "name": "apply_patch"},
            {"type": "namespace", "name": "db", "tools": [
                {"type": "function", "name": "get", "parameters": {"type": "object"}}
            ]}
        ]
    }));
    let calls = turns
        .iter()
        .flat_map(|turn| turn["tool_calls"].as_array().cloned().unwrap_or_default())
        .map(|call| {
            (
                call["id"].as_str().unwrap().to_owned(),
                call["function"]["name"].as_str().unwrap().to_owned(),
                call["function"]["arguments"].as_str().unwrap().to_owned(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        calls,
        [
            (
                "c1".to_owned(),
                "apply_patch".to_owned(),
                r#"{"input":"text"}"#.to_owned()
            ),
            ("c2".to_owned(), "db__get".to_owned(), "{}".to_owned()),
            ("call_3".to_owned(), "db__get".to_owned(), "{}".to_owned()),
        ],
        "{turns:?}"
    );
    for (index, (call_id, content)) in [("c1", "ok"), ("c2", "3C"), ("call_3", "done")]
        .iter()
        .enumerate()
    {
        assert_eq!(
            turns[1 + index * 2],
            json!({"role": "tool", "tool_call_id": call_id, "content": content}),
            "the output must key back to the identity the call was given"
        );
    }
}

/// A contradicted custom input fails the turn where it is found: an item that
/// already completed stays in the output, the call that broke reports no `done`,
/// and a call opened behind it completes nothing — one terminal failure, and no
/// `response.completed` to tell the client the turn finished.
#[tokio::test]
async fn a_conflicting_custom_input_fails_the_turn_before_later_calls_complete() {
    let seen = translate(
        json!({
            "input": "patch",
            "stream": true,
            "tools": [{"type": "custom", "name": "edit"}],
        }),
        vec![
            json!({"choices": [{"index": 0, "delta": {"content": "working"}}]}),
            call_chunk(
                0,
                Some("a"),
                Some("edit"),
                r#"{"input":"hello","input":"other"}"#,
            ),
            call_chunk(1, Some("b"), Some("edit"), r#"{"input":"go"}"#),
        ],
        "stop",
    )
    .await;
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.failed",
        ],
        "the commentary closes, neither call does: {kinds:?}"
    );
    assert_eq!(
        kinds
            .iter()
            .filter(|kind| **kind == "response.output_item.done")
            .count(),
        1,
        "no call completes after the conflict"
    );
    assert!(
        !kinds.contains(&"response.custom_tool_call_input.done"),
        "an input that cannot be honoured is never reported as done"
    );
    assert!(
        !kinds.contains(&"response.completed"),
        "a broken turn is never reported as finished: {kinds:?}"
    );
    let last = &seen.last().unwrap().1;
    assert_eq!(last["response"]["status"], "failed");
    assert_eq!(
        last["response"]["error"]["message"],
        "Custom tool input conflicts with its streamed prefix."
    );
    let output = last["response"]["output"].as_array().unwrap();
    assert_eq!(
        output.len(),
        1,
        "the completed commentary survives: {output:?}"
    );
    assert_eq!(output[0]["type"], "message");
    assert_eq!(output[0]["content"][0]["text"], "working");
}

/// Text that arrives after the contradicted call is text the client cannot be
/// shown as a finished answer: nothing opens or streams once the turn is broken,
/// and the failure is the only event that follows.
#[tokio::test]
async fn a_conflicting_custom_input_hides_the_text_that_follows_it() {
    let seen = translate(
        json!({
            "input": "patch",
            "stream": true,
            "tools": [{"type": "custom", "name": "edit"}],
        }),
        vec![
            call_chunk(
                0,
                Some("a"),
                Some("edit"),
                r#"{"input":"hello","input":"other"}"#,
            ),
            json!({"choices": [{"index": 0, "delta": {"content": "more text"}}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 2}}),
        ],
        "stop",
    )
    .await;
    let kinds: Vec<&str> = seen.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.failed",
        ],
        "the text delta is withheld, not retracted: {kinds:?}"
    );
    let last = &seen.last().unwrap().1;
    assert_eq!(last["response"]["status"], "failed");
    assert_eq!(last["response"]["output"], json!([]));
    // Usage the stream did report still rides the terminal event.
    assert_eq!(last["response"]["usage"]["total_tokens"], 3);
}

/// The conflict is decided the moment the finished payload is read: the chat
/// stream is dropped there, not polled on to EOF, so a later frame cannot replace
/// the reason this turn failed — and the usage the stream did report still rides
/// the one terminal event.
#[tokio::test]
async fn a_conflicting_custom_input_ends_the_stream_where_it_is_found() {
    let (seen, polled) = translate_frames(
        json!({
            "input": "patch",
            "stream": true,
            "tools": [{"type": "custom", "name": "edit"}],
        }),
        vec![
            call_chunk(
                0,
                Some("a"),
                Some("edit"),
                r#"{"input":"hello","input":"other"}"#,
            )
            .to_string(),
            json!({
                "choices": [{"index": 0, "delta": {"content": "more text"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            })
            .to_string(),
            // Never polled: the stream was already broken by the time it arrived.
            json!({"choices": [], "error": {"message": "late unrelated error"}}).to_string(),
        ],
        Some("stop"),
    )
    .await;
    assert_eq!(polled, 2, "the frame after the conflict must not be read");
    assert_eq!(
        kinds(&seen),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.failed",
        ],
        "the text of the frame that broke the turn is withheld"
    );
    let terminal = &seen.last().unwrap().1["response"];
    assert_eq!(terminal["status"], "failed");
    assert_eq!(
        terminal["error"]["message"], "Custom tool input conflicts with its streamed prefix.",
        "the conflict stays the reason, not a later error"
    );
    assert_eq!(terminal["usage"]["total_tokens"], 3, "known usage is kept");
    assert!(
        !seen
            .iter()
            .any(|(_, payload)| payload.to_string().contains("late unrelated error")),
        "{seen:?}"
    );
}

/// A stream that breaks with a tool call still open — half-parsed arguments or a
/// whole shim that was never closed — must not pretend that call finished. The
/// text already streamed closes as an item, usage already reported is kept, and
/// the failure is the one and only terminal event, whichever way the stream broke.
#[tokio::test]
async fn a_broken_stream_leaves_an_open_call_unfinalized() {
    let text = json!({
        "choices": [{"index": 0, "delta": {"content": "working"}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    });
    let request = json!({
        "input": "weather?",
        "stream": true,
        "tools": [
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            {"type": "custom", "name": "edit"}
        ],
    });
    for (label, tail, termination, message) in [
        (
            "a backend error frame",
            vec![json!({"choices": [], "error": {"message": "backend exploded"}}).to_string()],
            Some("stop"),
            "backend exploded",
        ),
        (
            "an unreadable frame",
            vec!["}{ not a chunk".to_owned()],
            Some("stop"),
            "unreadable chat chunk",
        ),
        ("an abort", vec![], Some("abort"), "Generation aborted"),
        (
            "no terminal at all",
            vec![],
            None,
            "response truncated before completion",
        ),
    ] {
        for call in [
            // Half a call: the arguments never closed.
            call_chunk(0, Some("fc"), Some("get_weather"), r#"{"city":"Par"#),
            // A whole custom payload, streamed but never closed out.
            call_chunk(0, Some("cc"), Some("edit"), r#"{"input":"go"}"#),
        ] {
            let frames = std::iter::once(text.to_string())
                .chain(std::iter::once(call.to_string()))
                .chain(tail.iter().cloned())
                .collect();
            let (seen, _) = translate_frames(request.clone(), frames, termination).await;
            let kinds = kinds(&seen);
            assert_eq!(
                kinds.last().copied(),
                Some("response.failed"),
                "{label}: {kinds:?}"
            );
            assert_eq!(
                kinds
                    .iter()
                    .filter(|kind| **kind == "response.failed")
                    .count(),
                1,
                "{label}: one terminal failure, {kinds:?}"
            );
            assert!(
                !kinds
                    .iter()
                    .any(|kind| *kind == "response.completed" || *kind == "response.incomplete"),
                "a broken turn never reports a finished or capped answer: {label}: {kinds:?}"
            );
            for kind in [
                "response.function_call_arguments.done",
                "response.custom_tool_call_input.done",
            ] {
                assert!(
                    !kinds.contains(&kind),
                    "{label} finalized an open call with {kind}: {kinds:?}"
                );
            }
            assert_eq!(
                kinds
                    .iter()
                    .filter(|kind| **kind == "response.output_item.done")
                    .count(),
                1,
                "only the commentary closes, for {label}: {kinds:?}"
            );
            let terminal = &seen.last().unwrap().1["response"];
            assert_eq!(terminal["status"], "failed", "{label}");
            assert!(
                terminal["error"]["message"]
                    .as_str()
                    .is_some_and(|error| error.starts_with(message)),
                "{label}: {}",
                terminal["error"]
            );
            assert_eq!(
                terminal["usage"]["total_tokens"], 6,
                "{label}: usage is not lost"
            );
            let output = terminal["output"].as_array().unwrap();
            assert_eq!(
                output.len(),
                1,
                "{label}: the completed text survives, the open call does not: {output:?}"
            );
            assert_eq!(output[0]["type"], "message");
            assert_eq!(output[0]["content"][0]["text"], "working");
            assert_eq!(output[0]["status"], "completed");
        }
    }
}

/// The control for both rules above: a turn that reaches its terminal finalizes
/// what it was writing, every item completes, and the response carries the usage
/// and the output the stream built — at a stop, and at the token cap (which reads
/// as incomplete rather than broken). Stop and length semantics are untouched.
#[tokio::test]
async fn an_ordinary_terminal_still_finalizes_the_open_call() {
    for (termination, status, kind) in [
        ("stop", "completed", "response.completed"),
        ("length", "incomplete", "response.incomplete"),
    ] {
        let (seen, polled) = translate_frames(
            json!({
                "input": "weather?",
                "stream": true,
                "tools": [
                    {"type": "function", "name": "get_weather", "parameters": {"type": "object"}}
                ],
            }),
            vec![
                json!({
                    "choices": [{"index": 0, "delta": {"content": "working"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                })
                .to_string(),
                call_chunk(0, Some("fc"), Some("get_weather"), r#"{"city":"Paris"}"#).to_string(),
                "[DONE]".to_owned(),
            ],
            Some(termination),
        )
        .await;
        assert_eq!(polled, 3, "a healthy stream reads on to [DONE]");
        let kinds = kinds(&seen);
        for kind in [
            "response.output_text.done",
            "response.output_item.done",
            "response.function_call_arguments.done",
            kind,
        ] {
            assert!(kinds.contains(&kind), "{kind} missing from {kinds:?}");
        }
        assert!(!kinds.contains(&"response.failed"), "{kinds:?}");
        let terminal = &seen.last().unwrap().1["response"];
        assert_eq!(terminal["status"], status, "{kinds:?}");
        assert_eq!(terminal["usage"]["total_tokens"], 6);
        let output = terminal["output"].as_array().unwrap();
        assert_eq!(output.len(), 2, "{output:?}");
        assert_eq!(output[0]["type"], "message");
        assert_eq!(output[1]["type"], "function_call");
        assert_eq!(output[1]["arguments"], r#"{"city":"Paris"}"#);
        assert_eq!(output[1]["call_id"], "fc");
    }
}

/// The cap can cut a custom call's shim envelope in half, and half an envelope is
/// a call that never finished rather than one whose finished input contradicted
/// what the client read: the payload already streamed stays streamed, the cut call
/// gets no `done` and no output item to execute (the raw half-envelope is never
/// invented as its input), the items that did finish keep their place, and the cap
/// is the one and only terminal — `incomplete` on `max_output_tokens`.
#[tokio::test]
async fn a_length_stop_abandons_a_custom_call_it_cut_in_half() {
    let request = json!({
        "input": "patch",
        "stream": true,
        "tools": [
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            {"type": "custom", "name": "edit"}
        ],
    });
    let cases: [(&str, &[&str], &str); 4] = [
        ("mid-payload", &[r#"{"input":"hel"#], "hel"),
        ("mid-escape", &[r#"{"input":"hello"#, r#"\"#], "hello"),
        (
            "mid-unicode-escape",
            &[r#"{"input":"hello"#, r#"\u00"#],
            "hello",
        ),
        ("before-the-payload", &[r#"{"input":""#], ""),
    ];
    for (label, fragments, streamed) in cases {
        let mut frames = vec![
            json!({
                "choices": [{"index": 0, "delta": {"content": "working"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            })
            .to_string(),
            call_chunk(0, Some("keep"), Some("get_weather"), r#"{"city":"Paris"}"#).to_string(),
            call_chunk(1, Some("done"), Some("edit"), r#"{"input":"go"}"#).to_string(),
        ];
        for (offset, fragment) in fragments.iter().enumerate() {
            frames.push(
                call_chunk(
                    2,
                    (offset == 0).then_some("cut"),
                    (offset == 0).then_some("edit"),
                    fragment,
                )
                .to_string(),
            );
        }
        frames.push("[DONE]".to_owned());
        let (seen, polled) = translate_frames(request.clone(), frames, Some("length")).await;
        assert_eq!(polled, 4 + fragments.len(), "the stream is read to the end");
        let kinds = kinds(&seen);
        assert_eq!(
            kinds.last().copied(),
            Some("response.incomplete"),
            "{label}: {kinds:?}"
        );
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| **kind == "response.incomplete")
                .count(),
            1,
            "{label}: the cap is one terminal, {kinds:?}"
        );
        assert!(
            !kinds.contains(&"response.failed") && !kinds.contains(&"response.completed"),
            "{label}: a capped turn neither fails nor finishes: {kinds:?}"
        );
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| **kind == "response.output_item.done")
                .count(),
            3,
            "{label}: the commentary and the two finished calls close, the cut one does not: {kinds:?}"
        );
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| **kind == "response.custom_tool_call_input.done")
                .count(),
            1,
            "{label}: only the finished call reports an input: {kinds:?}"
        );
        let cut = seen
            .iter()
            .rev()
            .find(|(kind, _)| kind == "response.output_item.added")
            .unwrap()
            .1["item"]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let payload: String = seen
            .iter()
            .filter(|(kind, payload)| {
                kind == "response.custom_tool_call_input.delta"
                    && payload["item_id"].as_str() == Some(cut.as_str())
            })
            .map(|(_, payload)| payload["delta"].as_str().unwrap())
            .collect();
        assert_eq!(
            payload, *streamed,
            "{label}: the partial input the client read is exactly what streamed"
        );
        let terminal = &seen.last().unwrap().1["response"];
        assert_eq!(terminal["status"], "incomplete", "{label}");
        assert_eq!(
            terminal["incomplete_details"]["reason"],
            "max_output_tokens"
        );
        assert!(
            terminal["error"].is_null(),
            "{label}: {}",
            terminal["error"]
        );
        assert_eq!(
            terminal["usage"]["total_tokens"], 6,
            "{label}: usage is not lost"
        );
        let output = terminal["output"].as_array().unwrap();
        assert_eq!(output.len(), 3, "{label}: {output:?}");
        assert_eq!(output[0]["content"][0]["text"], "working", "{label}");
        assert_eq!(output[1]["arguments"], r#"{"city":"Paris"}"#, "{label}");
        assert_eq!(output[2]["call_id"], "done", "{label}");
        assert_eq!(output[2]["input"], "go", "{label}");
        assert!(
            output.iter().all(|item| item["call_id"] != "cut"),
            "{label}: a call cut mid-envelope is no one's executable item: {output:?}"
        );
    }

    // The controls: a call whose last fragment closes the envelope, and ones whose
    // model never meant the wrapper at all, are finished calls. They complete out
    // of a turn the cap still ends incomplete — even text JSON reads as a value
    // that merely stopped early (`-`, `[`, `tr`).
    let controls: [(&str, &[&str], &str); 6] = [
        (
            "the envelope closes",
            &[r#"{"input":"hel"#, r#"lo"}"#],
            "hello",
        ),
        (
            "the wrapper was never sent",
            &["*** Begin Patch"],
            "*** Begin Patch",
        ),
        (
            "the wrapper was never meant",
            &["{ this is a patch"],
            "{ this is a patch",
        ),
        ("a lone minus", &["-"], "-"),
        ("a lone bracket", &["["], "["),
        ("half a literal", &["tr"], "tr"),
    ];
    for (label, fragments, input) in controls {
        let mut frames = vec![call_chunk(0, Some("cut"), Some("edit"), fragments[0]).to_string()];
        for fragment in &fragments[1..] {
            frames.push(call_chunk(0, None, None, fragment).to_string());
        }
        let (seen, _) = translate_frames(request.clone(), frames, Some("length")).await;
        let kinds = kinds(&seen);
        assert!(
            kinds.contains(&"response.custom_tool_call_input.done")
                && kinds.contains(&"response.output_item.done"),
            "{label}: a call the cap let finish does finish: {kinds:?}"
        );
        let terminal = &seen.last().unwrap().1["response"];
        assert_eq!(terminal["status"], "incomplete", "{label}: {kinds:?}");
        assert_eq!(terminal["output"][0]["input"], input, "{label}");
        assert_eq!(terminal["output"][0]["call_id"], "cut", "{label}");
    }
}

/// Only the call the cap cut in half goes missing. The calls opened behind it keep
/// the indexes they were opened at and close as usual, and a call whose arguments
/// never got past their opening fragment reports no empty input either.
#[tokio::test]
async fn a_cap_cut_omits_only_its_own_custom_call() {
    let request = json!({
        "input": "patch",
        "stream": true,
        "tools": [
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            {"type": "custom", "name": "edit"}
        ],
    });
    for (label, cut, kept, finished) in [
        (
            "half an envelope first",
            call_chunk(0, Some("cut"), Some("edit"), r#"{"input":"hel"#),
            call_chunk(1, Some("keep"), Some("edit"), r#"{"input":"go"}"#),
            "go",
        ),
        (
            "no envelope at all first",
            call_chunk(0, Some("cut"), Some("edit"), ""),
            call_chunk(1, Some("keep"), Some("get_weather"), r#"{"city":"Paris"}"#),
            r#"{"city":"Paris"}"#,
        ),
    ] {
        let (seen, _) = translate_frames(
            request.clone(),
            vec![cut.to_string(), kept.to_string(), "[DONE]".to_owned()],
            Some("length"),
        )
        .await;
        let kinds = kinds(&seen);
        assert_eq!(
            kinds.last().copied(),
            Some("response.incomplete"),
            "{label}: {kinds:?}"
        );
        assert!(
            !kinds.contains(&"response.failed") && !kinds.contains(&"response.completed"),
            "{label}: a capped turn neither fails nor finishes: {kinds:?}"
        );
        let added: Vec<&Value> = seen
            .iter()
            .filter(|(kind, _)| kind == "response.output_item.added")
            .map(|(_, payload)| payload)
            .collect();
        let closed: Vec<&Value> = seen
            .iter()
            .filter(|(kind, _)| kind == "response.output_item.done")
            .map(|(_, payload)| payload)
            .collect();
        assert_eq!(
            closed.len(),
            1,
            "{label}: the call behind the cut closes: {kinds:?}"
        );
        assert_eq!(
            closed[0]["output_index"], added[1]["output_index"],
            "{label}: the kept call keeps the index it opened at: {added:?} {closed:?}"
        );
        let cut_id = added[0]["item"]["id"].as_str().unwrap();
        assert_eq!(closed[0]["item"]["call_id"], "keep", "{label}");
        assert_eq!(
            closed[0]["item"]["input"]
                .as_str()
                .or(closed[0]["item"]["arguments"].as_str()),
            Some(finished),
            "{label}: {}",
            closed[0]["item"]
        );
        assert!(
            seen.iter().all(|(kind, payload)| {
                kind != "response.custom_tool_call_input.done" || payload["item_id"] != cut_id
            }),
            "{label}: the cut call invents no input: {seen:?}"
        );
        let terminal = &seen.last().unwrap().1["response"];
        assert_eq!(terminal["output"].as_array().unwrap().len(), 1, "{label}");
        assert_eq!(
            terminal["incomplete_details"]["reason"],
            "max_output_tokens"
        );
    }
}

/// A cap does not launder a real conflict: a custom call that finished with an
/// input contradicting what the client already read still fails the turn, and the
/// conflict — not the token cap — is why, exactly as at a stop.
#[tokio::test]
async fn a_conflicting_custom_input_still_fails_at_a_token_limit() {
    let (seen, _) = translate_frames(
        json!({
            "input": "patch",
            "stream": true,
            "tools": [{"type": "custom", "name": "edit"}],
        }),
        vec![
            // A duplicate key: the prefix streamed `hello`, the finished call is `other`.
            call_chunk(
                0,
                Some("a"),
                Some("edit"),
                r#"{"input":"hello","input":"other"}"#,
            )
            .to_string(),
            "[DONE]".to_owned(),
        ],
        Some("length"),
    )
    .await;
    let kinds = kinds(&seen);
    assert_eq!(
        kinds.last().copied(),
        Some("response.failed"),
        "the conflict stays the reason: {kinds:?}"
    );
    assert!(
        !kinds.contains(&"response.incomplete"),
        "a contradicted input is not reported as a capped answer: {kinds:?}"
    );
    let terminal = &seen.last().unwrap().1["response"];
    assert_eq!(terminal["status"], "failed");
    assert_eq!(
        terminal["error"]["message"],
        "Custom tool input conflicts with its streamed prefix."
    );
    assert!(
        terminal["incomplete_details"].is_null(),
        "an answer that failed carries no cap: {}",
        terminal
    );
    assert_eq!(terminal["output"], json!([]), "nothing closed cleanly");
}

/// A call's arguments can be split by the very newline some detectors put between
/// tool-call blocks. Whitespace arriving while a call is open is that separator,
/// not commentary: emitting it closes the call mid-arguments, strands the rest of
/// the payload and reads back as a contradicted prefix. The same whitespace with
/// nothing pending is content (Python's `_should_emit_normal_text_as_message`).
#[tokio::test]
async fn a_separator_newline_between_argument_fragments_does_not_close_the_call() {
    let request = json!({
        "input": "patch",
        "stream": true,
        "tools": [{"type": "custom", "name": "edit"}],
    });
    let (seen, _) = translate_frames(
        request.clone(),
        vec![
            call_chunk(0, Some("a"), Some("edit"), r#"{"input":"one"#).to_string(),
            json!({"choices": [{"index": 0, "delta": {"content": "\n"}}]}).to_string(),
            call_chunk(0, None, None, r#" two"}"#).to_string(),
        ],
        Some("stop"),
    )
    .await;
    assert_eq!(
        kinds(&seen),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
            "response.completed",
        ],
        "no message item opens, so the call keeps its payload"
    );
    let streamed: String = seen
        .iter()
        .filter(|(kind, _)| kind == "response.custom_tool_call_input.delta")
        .map(|(_, payload)| payload["delta"].as_str().unwrap())
        .collect();
    assert_eq!(streamed, "one two");
    let done = seen
        .iter()
        .find(|(kind, _)| kind == "response.custom_tool_call_input.done")
        .unwrap()
        .1
        .clone();
    let item = seen
        .iter()
        .find(|(kind, _)| kind == "response.output_item.done")
        .unwrap()
        .1["item"]
        .clone();
    assert_eq!(
        done["input"], "one two",
        "the finished input is what streamed"
    );
    assert_eq!(
        item["input"], "one two",
        "terminal item parity with the deltas"
    );
    assert_eq!(item["type"], "custom_tool_call");

    // The same separator with no call pending is text, and the turn completes.
    let (seen, _) = translate_frames(
        request,
        vec![
            json!({"choices": [{"index": 0, "delta": {"content": "\n"}}]}).to_string(),
            "[DONE]".to_owned(),
        ],
        Some("stop"),
    )
    .await;
    let kinds = kinds(&seen);
    assert!(
        kinds.contains(&"response.output_text.delta"),
        "whitespace with nothing open is content: {kinds:?}"
    );
    assert_eq!(
        seen.iter()
            .find(|(kind, _)| kind == "response.output_text.delta")
            .unwrap()
            .1["delta"],
        "\n"
    );
    assert!(kinds.contains(&"response.completed"), "{kinds:?}");
}

/// A delta that carries both the rest of an open call and commentary cannot be
/// ordered by the wire alone: the continuing arguments belong to the call and must
/// land first, the commentary follows, and only then does the call close. Emitting
/// the text first truncates the call where the fragment happened to end — a custom
/// call reads that as a contradicted prefix, a function call splits into a
/// truncated call and a nameless continuation.
#[tokio::test]
async fn a_continued_call_keeps_its_arguments_ahead_of_the_text_that_closes_it() {
    let seen = translate(
        json!({
            "input": "patch",
            "stream": true,
            "tools": [{"type": "custom", "name": "edit"}],
        }),
        vec![
            call_chunk(0, Some("a"), Some("edit"), r#"{"input":"one"#),
            with_text(call_chunk(0, None, None, r#" two"}"#), " working"),
        ],
        "stop",
    )
    .await;
    assert_eq!(
        kinds(&seen),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
        "the payload arrives whole, then the commentary: {:?}",
        kinds(&seen)
    );
    assert_eq!(seen[3].1["delta"], "one");
    assert_eq!(seen[4].1["delta"], " two");
    assert_eq!(seen[5].1["input"], "one two");
    assert_eq!(seen[2].1["output_index"], 0, "the call is the first item");
    assert_eq!(seen[7].1["output_index"], 1, "the commentary is the second");
    let output = seen.last().unwrap().1["response"]["output"]
        .as_array()
        .unwrap();
    assert_eq!(output.len(), 2, "{output:?}");
    assert_eq!(output[0]["type"], "custom_tool_call");
    assert_eq!(
        output[0]["input"], "one two",
        "the item reassembles the payload"
    );
    assert_eq!(output[0]["call_id"], "a");
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[1]["content"][0]["text"], " working");

    let seen = translate(
        json!({
            "input": "weather?",
            "stream": true,
            "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
        }),
        vec![
            call_chunk(0, Some("f"), Some("get_weather"), r#"{"city":"Par"#),
            with_text(call_chunk(0, None, None, r#"is"}"#), " later"),
        ],
        "stop",
    )
    .await;
    assert_eq!(
        kinds(&seen),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
        "one call, not a truncated call and a nameless continuation: {:?}",
        kinds(&seen)
    );
    let output = seen.last().unwrap().1["response"]["output"]
        .as_array()
        .unwrap();
    assert_eq!(output.len(), 2, "{output:?}");
    assert_eq!(output[0]["type"], "function_call");
    assert_eq!(
        output[0]["arguments"], r#"{"city":"Paris"}"#,
        "arguments whole"
    );
    assert_eq!(output[0]["name"], "get_weather");
    assert_eq!(output[0]["call_id"], "f");
    assert_eq!(output[1]["content"][0]["text"], " later");
    assert_eq!(
        seen.iter()
            .filter(|(kind, _)| kind == "response.output_item.added")
            .filter(|(_, payload)| payload["item"]["type"] == "function_call")
            .count(),
        1,
        "the call was never split: {:?}",
        kinds(&seen)
    );
}

/// A call this delta *opens* comes after the commentary in the same delta: in the
/// generated text the commentary precedes the call, and opening first would put an
/// item ahead of text the model wrote before it. Any call that was already open is
/// closed by that commentary, as before.
#[tokio::test]
async fn a_new_call_in_the_same_delta_opens_after_the_commentary_it_follows() {
    let seen = translate(
        json!({
            "input": "weather?",
            "stream": true,
            "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
        }),
        vec![
            call_chunk(0, Some("a"), Some("get_weather"), r#"{"city":"Paris"}"#),
            with_text(call_chunk(1, Some("b"), Some("get_weather"), r#"{"city":"Lyon"}"#), " and "),
        ],
        "stop",
    )
    .await;
    assert_eq!(
        kinds(&seen),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ],
        "call, commentary, call — in the order the model wrote them: {:?}",
        kinds(&seen)
    );
    let output = seen.last().unwrap().1["response"]["output"]
        .as_array()
        .unwrap();
    assert_eq!(output.len(), 3, "{output:?}");
    assert_eq!(output[0]["call_id"], "a");
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[1]["content"][0]["text"], " and ");
    assert_eq!(output[2]["call_id"], "b");
    assert_eq!(output[2]["arguments"], r#"{"city":"Lyon"}"#);
    for item in output {
        assert_eq!(
            seen.iter()
                .filter(|(kind, payload)| kind == "response.output_item.done"
                    && payload["item"] == *item)
                .count(),
            1,
            "each item closes exactly once: {item}"
        );
    }
}
