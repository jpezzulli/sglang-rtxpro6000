//! `/v1/responses` tests.
//!
//! Covered here: the input-item translation the route is built on (adjacent
//! assistant contributions merge into one turn; a replayed reasoning trace
//! survives next to the calls it explains), and real router turns against the
//! mock scheduler in `test_utils` — unary and streaming, the Responses event
//! order and its progressive flush, the scheduler's own termination behind the
//! chat wire's mapping, a cut stream, and the abort a dropped stream must send.
//!
//! ponytail / remaining: only the obfuscation / `include` surfaces (logprobs,
//! encrypted reasoning content) are untested, because the route refuses them by
//! name — see the refusal case list. The tool-result turn uses a template
//! written to a temp tokenizer config: the built-in chatml spec has no tool
//! role, exactly as Python's legacy templates do not.

use std::sync::Arc;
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
use super::{chat_messages, plan};
use crate::api_server::openai::test_utils::{
    app_state, body_json, chatml_formatter, chunk, chunk_finishing, mock_scheduler, post_json,
    senders, senders_closed, take_generate,
};
use crate::message::config::ServerArgs;
use crate::tokenizer_manager::wiring::{AbortSource, Senders};

/// The route's own failure carries no `Debug`, so unwrap through its message.
fn messages(request: Value) -> Vec<Value> {
    chat_messages(&request).unwrap_or_else(|failure| panic!("{}", failure.message))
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
        (json!({"input": "hi", "tools": "get_weather"}), "tools"),
        (json!({"input": "hi", "tool_choice": "mine"}), "tool_choice"),
        (
            json!({"input": "hi", "tool_choice": {"type": "function", "name": "absent"}}),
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
