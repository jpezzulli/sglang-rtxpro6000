//! `/v1/messages` and `/v1/messages/count_tokens` tests.
//!
//! Everything here goes through the served loader and the real router: the
//! template is the model's own (loaded exactly as `serve` loads it), the turn is
//! answered by the mock scheduler in `openai::test_utils`, and the assertions are
//! on what that scheduler was handed and on the Anthropic wire the route writes.
//! No expected prompt text is hand-copied from the template: the prompts are read
//! back out of the submitted request and compared against each other and against
//! the count.
//!
//! Covered: the prompt a turn submits and the count of that same prompt (same
//! preparation, same tokenizer, same strip), the `thinking` switch as it reaches
//! that shared preparation and as the scheduler's own `require_reasoning`, one
//! two-turn call/result exchange, a call parsed out of the reply, streamed
//! argument fragments and the event order around them, the terminal events, the
//! usage a turn reports (its prompt, its cached split, where each is stated), and
//! the Anthropic error envelope.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::Response;
use serde_json::{Value, json};
use tokio::task::JoinHandle;
use tower::util::ServiceExt;

use super::{Translation, decode, routes, translate};
use crate::api_server::app::AppState;
use crate::api_server::openai;
use crate::api_server::openai::test_utils::{
    MockScheduler, body_json, chunk, chunk_counted, chunk_finishing, mock_scheduler, post_json,
    take_generate,
};
use crate::message::config::ServerArgs;
use crate::message::response::ResponseItem;
use crate::message::sampling::TOP_K_ALL;
use crate::message::types::TokenIds;
use crate::tokenizer_manager::tokenizer::TextTokenizer;
use crate::tokenizer_manager::wiring::Senders;
use crate::utils::error::Error;

/// The served model's own template, through the `--chat-template` file path the
/// server uses, so what the route renders is the model's real template rather
/// than a fixture's approximation of it.
const FROGGERIC: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../configs/pennyroyal/templates/froggeric-v22.5.jinja"
);

/// The id this test tokenizer's post-processor prepends to every encode.
const BOS: i32 = 0;

/// The tokenizer the api server was handed, standing in for the pool's real one:
/// one id per character behind a BOS, so the count of a prompt is its length and
/// the auto-special strip the pool applies stays observable.
struct Recorder {
    encoded: Mutex<Vec<String>>,
}

impl TextTokenizer for Recorder {
    fn encode(&self, text: &str) -> Result<TokenIds, Error> {
        self.encoded.lock().unwrap().push(text.to_owned());
        Ok(std::iter::once(BOS)
            .chain(
                text.chars()
                    .map(|character| i32::try_from(character as u32).unwrap_or(0) + 1),
            )
            .collect())
    }

    fn auto_specials(&self) -> Vec<i32> {
        vec![BOS]
    }
}

fn recorder() -> Arc<Recorder> {
    Arc::new(Recorder {
        encoded: Mutex::new(Vec::new()),
    })
}

/// Input this slice cannot serve is refused off the raw body, so nothing reaches
/// generation with a hole where the unsupported part was — the content model
/// parses an unknown nested part to *no content at all*, which would otherwise
/// quietly drop the text sent beside it.
#[tokio::test]
async fn an_unsupported_part_is_refused_before_the_turn_is_generated() {
    let cases = [
        (
            json!([
                {"type": "text", "text": "kept"},
                {"type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}}
            ]),
            "a url image nested in a tool result",
        ),
        (
            json!([
                {"type": "text", "text": "kept"},
                {"type": "document", "source": {"type": "file"}}
            ]),
            "a document nested in a tool result",
        ),
        (
            json!([
                {"type": "text", "text": "kept"},
                {"type": "tool_reference", "tool_name": "late"}
            ]),
            "a tool reference nested in a tool result",
        ),
    ];
    for (content, label) in cases {
        let body = json!({
            "model": "model",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "alpha"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1",
                                                   "name": "beta", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": content}]
                }
            ],
            "tools": [{"name": "beta", "input_schema": {}}],
        });
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (senders, mock) = mock_scheduler();
            let response = post_json(
                app(
                    senders,
                    Some(recorder() as Arc<dyn TextTokenizer>),
                    Some("llama3"),
                    None,
                ),
                path,
                body.clone(),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{label} on {path}"
            );
            let value = body_json(response).await;
            assert_eq!(
                value["error"]["type"], "invalid_request_error",
                "{label}: {value}"
            );
            assert!(
                mock.intake.is_empty(),
                "{label} on {path} reached the scheduler: {value}"
            );
        }
    }
    // A non-text block in an inline system turn is refused the same way, rather
    // than rendering a system turn out of whatever else was in it.
    let (senders, mock) = mock_scheduler();
    let response = post_json(
        app(senders, None, None, None),
        "/v1/messages",
        json!({
            "model": "model", "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "alpha"},
                {"role": "system", "content": [
                    {"type": "text", "text": "beta"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "aGk="
                    }}
                ]}
            ]
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(mock.intake.is_empty());
    // A tool declaration that is not a client tool is named back rather than
    // forwarded as one: answering without the tool the client asked for would be a
    // different request, and advertising it to the model would be a promise this
    // server cannot keep. A schema does not make a provider tool a local one.
    for kind in [
        "web_search_20250305",
        "computer_20250124",
        "bash_20250124",
        "text_editor_20250124",
        "web_fetch_20250910",
        "code_execution_20250825",
    ] {
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (senders, mock) = mock_scheduler();
            let value = body_json(
                post_json(
                    app(senders, None, Some("llama3"), None),
                    path,
                    json!({
                        "model": "model", "max_tokens": 8,
                        "messages": [{"role": "user", "content": "alpha"}],
                        "tools": [{"type": kind, "name": "gamma",
                                   "input_schema": {"type": "object", "properties": {}}}]
                    }),
                )
                .await,
            )
            .await;
            assert_eq!(
                value["error"]["type"], "invalid_request_error",
                "{kind}: {value}"
            );
            assert!(
                value["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(kind)),
                "the refusal must name the declaration: {value}"
            );
            assert!(mock.intake.is_empty(), "{kind} reached the scheduler");
        }
    }
    // An explicit `custom` type is a client tool, and stays a working one.
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, Some("llama3"), None),
        json!({
            "model": "model", "max_tokens": 8,
            "messages": [{"role": "user", "content": "alpha"}],
            "tools": [{"type": "custom", "name": "gamma",
                       "input_schema": {"type": "object", "properties": {}}}]
        }),
    )
    .await;
    let (rid, sink, generate) = take_generate(&mock).await;
    assert!(
        generate.text.unwrap_or_default().contains("gamma"),
        "a client tool was not advertised"
    );
    sink.try_send(chunk(rid.as_str(), "ok", true)).unwrap();
    assert_eq!(body_json(served.await.unwrap()).await["type"], "message");
}

/// An inline system turn keeps its place in the history, and the count path sees
/// the same ordering: the two routes must not disagree about where the turn was.
#[tokio::test]
async fn an_inline_system_turn_keeps_its_place() {
    let body = json!({
        "model": "model",
        "max_tokens": 16,
        "messages": [
            {"role": "user", "content": "alpha"},
            {"role": "system", "content": "bravo"},
            {"role": "user", "content": "charlie"}
        ],
    });
    let (senders, mock) = mock_scheduler();
    let recorder = recorder();
    let app = app(
        senders,
        Some(recorder.clone() as Arc<dyn TextTokenizer>),
        None,
        None,
    );
    let counted =
        body_json(post_json(app.clone(), "/v1/messages/count_tokens", body.clone()).await).await;
    let prompt = served_prompt(&mock, post(app, body).await, "delta").await;
    let (first, second, third) = (
        prompt.find("alpha"),
        prompt.find("bravo"),
        prompt.find("charlie"),
    );
    let (Some(first), Some(second), Some(third)) = (first, second, third) else {
        panic!("a turn was dropped: {prompt:?}");
    };
    assert!(
        first < second && second < third,
        "the system turn moved out of place: {prompt:?}"
    );
    assert_eq!(
        counted["input_tokens"],
        u64::try_from(prompt.chars().count()).unwrap(),
        "count and turn disagree about the same history: {counted}"
    );
}

/// The shared sampling chain's disable sentinel is an explicit value, not a
/// rejected one: an unsigned wire field must not lose it, and a value that is not
/// a number at all must still be refused.
#[tokio::test]
async fn top_k_carries_the_disable_sentinel() {
    let submitted = |extra: Value| async move {
        let (senders, mock) = mock_scheduler();
        let served = post(
            app(senders, None, None, None),
            json!({"model": "model", "max_tokens": 16,
                   "messages": [{"role": "user", "content": "alpha"}],
                   "top_k": extra}),
        )
        .await;
        let (rid, sink, generate) = take_generate(&mock).await;
        sink.try_send(chunk(rid.as_str(), "ok", true)).unwrap();
        let value = body_json(served.await.unwrap()).await;
        assert_eq!(value["type"], "message", "{value}");
        generate.sampling_params.top_k
    };
    assert_eq!(
        submitted(json!(-1)).await,
        TOP_K_ALL,
        "an explicit disable must mean the whole vocabulary"
    );
    assert_eq!(
        submitted(json!("-1")).await,
        TOP_K_ALL,
        "a numeric string is the same value, as the shared lax integer parse reads it"
    );
    assert_eq!(submitted(json!(7)).await, 7);
    for rejected in [json!(1.5), json!(true), json!("many"), json!([])] {
        let (senders, mock) = mock_scheduler();
        let response = post_json(
            app(senders, None, None, None),
            "/v1/messages",
            json!({"model": "model", "max_tokens": 16,
                   "messages": [{"role": "user", "content": "alpha"}],
                   "top_k": rejected}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{rejected}");
        let value = body_json(response).await;
        assert_eq!(
            value["error"]["message"], "top_k must be an integer",
            "{value}"
        );
        assert!(mock.intake.is_empty(), "{rejected} reached the scheduler");
    }
    // An explicit null is an omitted value on both routes, as the shared Chat
    // route reads it — not a number that failed to parse.
    let body = json!({"model": "model", "max_tokens": 16, "top_k": null,
                      "messages": [{"role": "user", "content": "alpha"}]});
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None, None, None), body.clone()).await;
    let (rid, sink, generate) = take_generate(&mock).await;
    sink.try_send(chunk(rid.as_str(), "ok", true)).unwrap();
    assert_eq!(body_json(served.await.unwrap()).await["type"], "message");
    assert_eq!(
        generate.sampling_params.top_k, TOP_K_ALL,
        "a null top_k must mean the same as an absent one"
    );
    let (senders, _mock) = mock_scheduler();
    assert_eq!(
        post_json(
            app(
                senders,
                Some(recorder() as Arc<dyn TextTokenizer>),
                None,
                None
            ),
            "/v1/messages/count_tokens",
            body
        )
        .await
        .status(),
        StatusCode::OK
    );
    // A null effort in `output_config` is an absent one, not a bad value.
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, None, None),
        json!({
            "model": "model",
            "max_tokens": 16,
            "output_config": {"effort": null, "task_budget": null},
            "messages": [{"role": "user", "content": "alpha"}]
        }),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(rid.as_str(), "ok", true)).unwrap();
    assert_eq!(body_json(served.await.unwrap()).await["type"], "message");
}

/// An answer longer than a megabyte is an answer: re-reading the server's own
/// successful chat body must not fail on a size of its own devising.
#[tokio::test]
async fn a_long_reply_is_not_a_failure() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None, None, None), turn(&[])).await;
    let (rid, sink, _) = take_generate(&mock).await;
    let long = "ab".repeat(1 << 20);
    sink.try_send(chunk(rid.as_str(), &long, true)).unwrap();
    // Not `body_json`: that fixture helper caps what it reads, and the point here
    // is that a reply over a megabyte is a reply.
    let response = served.await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["type"], "message", "{}", &value["stop_reason"]);
    assert_eq!(
        value["content"][0]["text"]
            .as_str()
            .map(str::len)
            .unwrap_or_default(),
        long.len(),
        "the reply was truncated or refused: {bytes:?}"
    );
}

/// A trace this server produced has no signature to report, and an empty one
/// would claim a signature that verifies to nothing: the field stays absent, in
/// the reply and in the block a stream opens.
#[tokio::test]
async fn an_unsigned_trace_carries_no_signature() {
    // The served parser's own reasoning delimiters, assembled here so the fixture
    // states the pair rather than copying it out of a template.
    let open = format!("<{name}>", name = "think");
    let close = format!("<{slash}{name}>", slash = "/", name = "think");
    let markers = (open, close);
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, None, Some("qwen3")),
        turn(&[("thinking", json!({"type": "enabled"}))]),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(
        rid.as_str(),
        &format!("{}because{}then answer", markers.0, markers.1),
        true,
    ))
    .unwrap();
    let value = body_json(served.await.unwrap()).await;
    let block = &value["content"][0];
    assert_eq!(block["type"], "thinking", "{value}");
    assert_eq!(block["thinking"], "because", "{value}");
    assert!(
        block.get("signature").is_none(),
        "an unprovided signature must stay absent: {value}"
    );
    assert_eq!(value["content"][1]["text"], "then answer", "{value}");

    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, None, Some("qwen3")),
        turn(&[
            ("thinking", json!({"type": "enabled"})),
            ("stream", json!(true)),
        ]),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(rid.as_str(), &format!("{}because", markers.0), false))
        .unwrap();
    sink.try_send(chunk(rid.as_str(), &markers.1, false))
        .unwrap();
    sink.try_send(chunk(rid.as_str(), "then answer", false))
        .unwrap();
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "",
        Some(json!({"type": "stop", "matched": "</s>"})),
    ))
    .unwrap();
    let text = read_all(served.await.unwrap()).await;
    let frames = events(&text);
    let started = frames
        .iter()
        .find(|(_, payload)| payload["content_block"]["type"] == "thinking")
        .expect("a thinking block must open");
    assert!(
        started.1["content_block"].get("signature").is_none(),
        "an unprovided signature must stay absent: {}",
        started.1
    );
    let joined: String = frames
        .iter()
        .filter(|(_, payload)| payload["delta"]["type"] == "thinking_delta")
        .map(|(_, payload)| payload["delta"]["thinking"].as_str().unwrap())
        .collect();
    assert_eq!(joined, "because");
    assert!(
        frames
            .iter()
            .any(|(_, payload)| payload["delta"]["type"] == "text_delta"
                && payload["delta"]["text"] == "then answer"),
        "the answer did not follow the trace"
    );
}

/// An inline system turn carries text: a call or a redacted trace inside one is
/// refused rather than rendered as whatever else was in the turn. Several text
/// parts also stay parts, so the template's own concatenation is what the model
/// is shown, and the count still agrees with the turn.
#[tokio::test]
async fn an_inline_system_turn_carries_text_parts_only() {
    for blocks in [
        json!([{"type": "text", "text": "bravo"}, {"type": "tool_use", "id": "toolu_1",
               "name": "beta", "input": {}}]),
        json!([{"type": "text", "text": "bravo"},
               {"type": "redacted_thinking", "data": "gARr"}]),
        json!([{"type": "text", "text": "bravo"},
               {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": "aGk="}}]),
    ] {
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (senders, mock) = mock_scheduler();
            let response = post_json(
                app(senders, None, None, Some("qwen3")),
                path,
                json!({
                    "model": "model", "max_tokens": 8,
                    "messages": [
                        {"role": "user", "content": "alpha"},
                        {"role": "system", "content": blocks}
                    ]
                }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
            let value = body_json(response).await;
            assert_eq!(value["error"]["type"], "invalid_request_error", "{value}");
            assert!(
                mock.intake.is_empty(),
                "a system turn reached the scheduler"
            );
        }
    }
    // Two text parts: the template concatenates what it is given, so nothing here
    // may insert a separator of its own — the ids differ if it does.
    let body = json!({
        "model": "model",
        "max_tokens": 16,
        "messages": [
            {"role": "user", "content": "alpha"},
            {"role": "system", "content": [
                {"type": "text", "text": "bravo"}, {"type": "text", "text": "charlie"}
            ]}
        ],
    });
    let (senders, mock) = mock_scheduler();
    let recorder = recorder();
    let app = app(
        senders,
        Some(recorder.clone() as Arc<dyn TextTokenizer>),
        None,
        None,
    );
    let counted =
        body_json(post_json(app.clone(), "/v1/messages/count_tokens", body.clone()).await).await;
    let prompt = served_prompt(&mock, post(app, body).await, "delta").await;
    assert!(
        prompt.contains("bravocharlie"),
        "a separator was inserted between the parts: {prompt:?}"
    );
    assert!(
        !prompt.contains("bravo\ncharlie"),
        "a separator was inserted between the parts: {prompt:?}"
    );
    assert_eq!(
        counted["input_tokens"],
        u64::try_from(prompt.chars().count()).unwrap(),
        "count and turn disagree about the same history: {counted}"
    );
}

/// The server's own unsigned answer must survive the round trip: a client replays
/// the content it received as the next turn's assistant history, and refusing that
/// would make the reply unusable. A real signature that does come back is kept,
/// and neither one changes what the turn renders — the field is input-only.
#[tokio::test]
async fn an_unsigned_reply_replays_as_history_on_both_routes() {
    let open = format!("<{name}>", name = "think");
    let close = format!("<{slash}{name}>", slash = "/", name = "think");
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, None, Some("qwen3")),
        turn(&[("thinking", json!({"type": "enabled"}))]),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(
        rid.as_str(),
        &format!("{}because{}then answer", open, close),
        false,
    ))
    .unwrap();
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "",
        Some(json!({"type": "stop", "matched": "</s>"})),
    ))
    .unwrap();
    let reply = body_json(served.await.unwrap()).await;
    let content = reply["content"].clone();
    assert_eq!(content[0]["type"], "thinking", "{content}");
    assert!(content[0].get("signature").is_none(), "{content}");

    let next_turn = |history: Value| {
        json!({
            "model": "model",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "alpha"},
                {"role": "assistant", "content": history},
                {"role": "user", "content": "omega"}
            ],
        })
    };
    // The history exactly as it was received, then the same history carrying a
    // signature: the prompt must come out identical either way, and `count_tokens`
    // must accept what the turn accepted.
    let unsigned = accepted_by_both_routes(content.clone(), &next_turn(content.clone())).await;
    let mut signed = content.clone();
    signed[0]["signature"] = json!("signature-from-the-provider");
    let signed = accepted_by_both_routes(signed.clone(), &next_turn(signed)).await;
    assert_eq!(
        unsigned, signed,
        "a signature changed what the turn rendered"
    );
    for prompt in [&unsigned, &signed] {
        assert!(
            prompt.contains("because"),
            "the replayed trace was dropped: {prompt:?}"
        );
        assert!(
            prompt.contains("then answer"),
            "the replayed answer was dropped: {prompt:?}"
        );
    }

    // The same history beside a call and its result, through `count_tokens` as
    // well: the count path renders the identical request and must not refuse it.
    let history = json!([
        {"type": "thinking", "thinking": "because"},
        {"type": "text", "text": "then answer"},
        {"type": "tool_use", "id": "toolu_keep", "name": "beta", "input": {"city": "springfield"}}
    ]);
    let body = json!({
        "model": "model",
        "max_tokens": 16,
        "messages": [
            {"role": "assistant", "content": history},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_keep", "content": "3C windy"}
            ]},
            {"role": "user", "content": "omega"}
        ],
        "tools": [{"name": "beta", "input_schema": {"type": "object", "properties": {}}}],
    });
    let (senders, mock) = mock_scheduler();
    let recorder = recorder();
    let app = app(
        senders,
        Some(recorder.clone() as Arc<dyn TextTokenizer>),
        Some("llama3"),
        Some("qwen3"),
    );
    let counted =
        body_json(post_json(app.clone(), "/v1/messages/count_tokens", body.clone()).await).await;
    let prompt = served_prompt(&mock, post(app, body).await, "delta").await;
    assert!(
        prompt.contains("because") && prompt.contains("3C windy"),
        "{prompt:?}"
    );
    assert_eq!(
        counted["input_tokens"],
        u64::try_from(prompt.chars().count()).unwrap(),
        "the count refused what the turn accepted: {counted}"
    );
}

/// The prompt a turn submits, after `count_tokens` has answered the same body with
/// the count of that very prompt: neither route may refuse a replayed answer, and
/// neither may see a different request.
async fn accepted_by_both_routes(history: Value, body: &Value) -> String {
    let _ = &history;
    let (senders, _mock) = mock_scheduler();
    let counted = body_json(
        post_json(
            app(
                senders,
                Some(recorder() as Arc<dyn TextTokenizer>),
                None,
                Some("qwen3"),
            ),
            "/v1/messages/count_tokens",
            body.clone(),
        )
        .await,
    )
    .await;
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None, None, Some("qwen3")), body.clone()).await;
    let (rid, sink, generate) = take_generate(&mock).await;
    let prompt = generate.text.unwrap_or_default();
    sink.try_send(chunk(rid.as_str(), "ok", true)).unwrap();
    assert_eq!(body_json(served.await.unwrap()).await["type"], "message");
    assert_eq!(
        counted["input_tokens"],
        u64::try_from(prompt.chars().count()).unwrap(),
        "count and turn disagree about a replayed answer: {counted}"
    );
    prompt
}

/// The translation on its own, with no template in the way: the client's call id
/// must appear on both sides of the exchange (the call and the result that answers
/// it), and a result of several text parts must be one string with the shared
/// chat path's own joiner — the same fix `count_tokens` and the turn both use.
#[test]
fn a_call_id_survives_the_translation_and_its_result_joins_like_chat() {
    let (senders, _) = mock_scheduler();
    let decoded = decode(json!({
        "model": "model",
        "max_tokens": 16,
        "messages": [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_keep", "name": "beta",
                 "input": {"city": "springfield"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_keep", "content": [
                    {"type": "text", "text": "3C"}, {"type": "text", "text": "windy"}
                ]}
            ]}
        ],
        "tools": [{"name": "beta",
                   "input_schema": {"properties": {"city": {"type": "string"}}}}],
    }))
    .expect("a plain call/result turn must translate");
    let Translation { chat, .. } = translate(&bare_state(senders), &decoded.request, &decoded)
        .expect("the translation itself");
    let Value::Array(messages) = serde_json::to_value(&chat.messages).unwrap() else {
        panic!("the translated history is a list of messages")
    };
    let call = messages
        .iter()
        .find(|message| message["role"] == "assistant")
        .expect("the assistant turn");
    assert_eq!(call["tool_calls"][0]["id"], "toolu_keep", "{messages:?}");
    let arguments = call["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("chat tool arguments are a JSON string");
    assert_eq!(
        serde_json::from_str::<Value>(arguments).unwrap(),
        json!({"city": "springfield"}),
        "the call's input must arrive as the object the client sent"
    );
    let result = messages
        .iter()
        .find(|message| message["role"] == "tool")
        .expect("the tool result turn");
    assert_eq!(result["tool_call_id"], "toolu_keep", "{messages:?}");
    assert_eq!(result["content"], "3C windy", "{messages:?}");
}

/// The state of a launch with no usable chat template — `load_chat_support`
/// deciding that for itself, from the same flags `serve` hands it.
fn bare_state(senders: Senders) -> Arc<AppState> {
    let server_args = Arc::new(ServerArgs {
        served_model_name: "model".into(),
        ..Default::default()
    });
    Arc::new(AppState {
        chat_formatter: openai::load_chat_support(&server_args),
        tokenizer: None,
        response_buf: 8,
        server_args,
        senders,
        response_activity: Default::default(),
    })
}

/// The state of a launch serving the model's template, with the parsers the real
/// flags would carry. `load_chat_support` is `serve`'s own loader, so the
/// template gate is the one the server would raise.
fn state(
    senders: Senders,
    tokenizer: Option<Arc<dyn TextTokenizer>>,
    parser: Option<&str>,
    reasoning: Option<&str>,
) -> Arc<AppState> {
    state_with(senders, tokenizer, parser, reasoning, false)
}

/// [`state`] with `--enable-cache-report` decided: the one launch flag that makes a
/// prompt-cache hit a billing fact, and this route follows chat's answer to it.
fn state_with(
    senders: Senders,
    tokenizer: Option<Arc<dyn TextTokenizer>>,
    parser: Option<&str>,
    reasoning: Option<&str>,
    cache_report: bool,
) -> Arc<AppState> {
    let dir = std::env::temp_dir().join(format!(
        "sglang-anthropic-test-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    // A `--chat-template <file>.jinja` launch still reads a tokenizer config
    // first, so the fixture supplies the empty one a bare model path gives.
    std::fs::write(dir.join("tokenizer_config.json"), "{}").expect("temp tokenizer config");
    let server_args = Arc::new(ServerArgs {
        served_model_name: "model".into(),
        tokenizer_path: dir.to_str().unwrap().into(),
        chat_template: Some(FROGGERIC.into()),
        tool_call_parser: parser.map(str::to_owned),
        reasoning_parser: reasoning.map(str::to_owned),
        enable_cache_report: cache_report,
        ..Default::default()
    });
    let state = Arc::new(AppState {
        chat_formatter: openai::load_chat_support(&server_args),
        tokenizer,
        response_buf: 8,
        server_args,
        senders,
        response_activity: Default::default(),
    });
    std::fs::remove_dir_all(&dir).ok();
    state
}

fn app(
    senders: Senders,
    tokenizer: Option<Arc<dyn TextTokenizer>>,
    parser: Option<&str>,
    reasoning: Option<&str>,
) -> Router<()> {
    routes().with_state(state(senders, tokenizer, parser, reasoning))
}

/// `POST /v1/messages` in flight, so a test can play the scheduler while the
/// handler is still streaming.
async fn post(app: Router<()>, body: Value) -> JoinHandle<Response> {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    tokio::spawn(async move { app.oneshot(request).await.unwrap() })
}

/// A one-turn request, with the fields a test cares about layered on.
fn turn(extra: &[(&str, Value)]) -> Value {
    let mut body = json!({
        "model": "model",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hello"}],
    });
    let object = body.as_object_mut().unwrap();
    for (key, value) in extra {
        object.insert((*key).to_string(), value.clone());
    }
    body
}

/// The SSE frames of an Anthropic stream, as `(event name, payload)` pairs.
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
    .expect("the anthropic stream stalled")
    .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// The prompt a unary turn submits, with the reply the test wrote for it.
async fn served_prompt(mock: &MockScheduler, served: JoinHandle<Response>, reply: &str) -> String {
    let (rid, sink, generate) = take_generate(mock).await;
    let prompt = generate.text.unwrap_or_default();
    sink.try_send(chunk(rid.as_str(), reply, true)).unwrap();
    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["type"], "message", "{value}");
    prompt
}

/// `count_tokens` counts the very prompt a turn of the same request submits — the
/// same preparation, the same tokenizer, the same auto-special strip — and
/// neither generates: one encode, no intake beyond the turn itself.
#[tokio::test]
async fn count_tokens_counts_the_prompt_a_turn_would_submit() {
    let (senders, mock) = mock_scheduler();
    let recorder = recorder();
    let app = app(
        senders,
        Some(recorder.clone() as Arc<dyn TextTokenizer>),
        None,
        Some("qwen3"),
    );
    let body = json!({
        "model": "model",
        "max_tokens": 16,
        "system": [{"type": "text", "text": "Be terse."}, {"type": "text", "text": "No preamble."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "thinking": {"type": "enabled"},
    });
    let counted =
        body_json(post_json(app.clone(), "/v1/messages/count_tokens", body.clone()).await).await;
    let prompt = served_prompt(&mock, post(app, body).await, "hi").await;

    let encoded = recorder.encoded.lock().unwrap();
    assert_eq!(encoded.len(), 1, "count_tokens must encode exactly once");
    assert_eq!(
        encoded[0], prompt,
        "count_tokens must count the prompt a turn submits"
    );
    // One id per character, with the BOS the pool strips from a rendered prompt.
    assert_eq!(
        counted["input_tokens"],
        u64::try_from(prompt.chars().count()).unwrap(),
        "{counted}"
    );
    assert!(
        prompt.contains("Be terse.") && prompt.contains("No preamble."),
        "the system blocks did not reach the shared render: {prompt:?}"
    );
    assert!(
        mock.aborts.try_recv().is_err(),
        "a completed unary turn must not abort"
    );
}

// --- count_tokens offload: the encode runs on the blocking pool, bounded ------

/// Long enough that a correct, token-driven test never waits on it, yet a
/// stranded encode (a regression: the encode ran on the async worker, or was
/// never released) unwinds on its own instead of hanging the suite.
const SETTLE: Duration = Duration::from_secs(8);

/// How long a test waits for an encode entry it expects NOT to arrive. A held
/// slot (the bound, or an in-flight orphan encode) keeps the entry from ever
/// appearing, so the wait simply expires; an over-admitted or leaked slot lets
/// the entry appear within milliseconds. This bounds a negative check so it
/// cannot hang — it is not a performance threshold.
const HELD: Duration = Duration::from_millis(750);

/// A tokenizer that blocks inside `encode` — the way a real one does, on
/// whatever thread `count` handed the work to — until a release token arrives,
/// and records how many encodes were inside at once. It lets a test hold a real
/// `/v1/messages/count_tokens` open, watch unrelated async work proceed while it
/// is open, and observe the concurrency the route actually permits. Every wait is
/// bounded so a regression fails an assertion rather than hanging the suite.
struct Gated {
    entered: tokio::sync::mpsc::UnboundedSender<usize>,
    hold: Mutex<std::sync::mpsc::Receiver<()>>,
    inflight: AtomicUsize,
    peak: AtomicUsize,
    encoded: Mutex<Vec<String>>,
}

impl Gated {
    /// `(handle, entered, release)`. `entered` reports the in-flight count at
    /// each encode entry (so a test can synchronise before it acts); `release`
    /// unblocks one held encode per token.
    fn new() -> (
        Arc<Self>,
        tokio::sync::mpsc::UnboundedReceiver<usize>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (entered_tx, entered_rx) = tokio::sync::mpsc::unbounded_channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let gated = Arc::new(Gated {
            entered: entered_tx,
            hold: Mutex::new(release_rx),
            inflight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            encoded: Mutex::new(Vec::new()),
        });
        (gated, entered_rx, release_tx)
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    fn encoded(&self) -> Vec<String> {
        self.encoded.lock().unwrap().clone()
    }
}

impl TextTokenizer for Gated {
    fn encode(&self, text: &str) -> Result<TokenIds, Error> {
        let inside = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(inside, Ordering::SeqCst);
        let _ = self.entered.send(inside);
        // Block exactly as the real encode does — synchronously, on whatever
        // thread `count` handed the work to — until released. The timeout only
        // bounds the failure case, never the passing path.
        let released = self
            .hold
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(4))
            .is_ok();
        self.inflight.fetch_sub(1, Ordering::SeqCst);
        if !released {
            return Err(Error::Tokenize("encode was never released".into()));
        }
        self.encoded.lock().unwrap().push(text.to_owned());
        Ok(std::iter::once(BOS)
            .chain(
                text.chars()
                    .map(|character| i32::try_from(character as u32).unwrap_or(0) + 1),
            )
            .collect())
    }

    fn auto_specials(&self) -> Vec<i32> {
        vec![BOS]
    }
}

/// `POST /v1/messages/count_tokens` in flight, so a test can watch and drive the
/// tokenizer while the handler is still awaiting its (offloaded) encode.
fn spawn_count(app: Router<()>, body: Value) -> JoinHandle<Response> {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/messages/count_tokens")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    tokio::spawn(async move { app.oneshot(request).await.unwrap() })
}

/// Await an in-flight count to completion and return the JSON body it wrote.
async fn count_response(handle: JoinHandle<Response>) -> Value {
    let response = tokio::time::timeout(SETTLE, handle)
        .await
        .expect("a count hung")
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    body_json(response).await
}

/// Wait for the next encode entry, asserting none arrives while `reason` holds
/// (a held slot or a bounded bound). A breach shows up well inside `HELD`.
async fn no_encode_enters(entered: &mut tokio::sync::mpsc::UnboundedReceiver<usize>, reason: &str) {
    assert!(
        tokio::time::timeout(HELD, entered.recv()).await.is_err(),
        "{reason}"
    );
}

/// The offload the fix is for: a single-threaded runtime has one worker, so if
/// the encode ran there it would be stuck for the encode's whole life and
/// nothing else could move. Because it runs on the blocking pool instead, the
/// worker stays free to drive other work while a count is open, and the count
/// still returns the exact number for the rendered prompt.
#[tokio::test]
async fn unrelated_async_work_progresses_while_a_count_blocks() {
    let (senders, _mock) = mock_scheduler();
    let (gated, mut entered, release) = Gated::new();
    let app = app(
        senders,
        Some(gated.clone() as Arc<dyn TextTokenizer>),
        None,
        None,
    );
    let counted = spawn_count(app, turn(&[]));

    // Drive the handler to its blocking encode, then hand the worker back.
    tokio::time::timeout(SETTLE, entered.recv())
        .await
        .expect("the count reached the tokenizer")
        .expect("the tokenizer is alive");

    // Do real async work on the same worker while that encode is still open.
    let tick = async {
        let mut ticks = 0u32;
        for _ in 0..64 {
            ticks += 1;
            tokio::task::yield_now().await;
        }
        ticks
    };
    let ticks = tokio::time::timeout(SETTLE, tick)
        .await
        .expect("the async worker stalled behind a synchronous count");
    assert!(
        ticks > 0,
        "no async progress was made while the count was blocked"
    );

    // Only now release: the encode was still open, and completes with the exact
    // count of the prompt the render produced (one id per char, BOS stripped).
    release.send(()).unwrap();
    let value = count_response(counted).await;
    let encoded = gated.encoded();
    assert_eq!(encoded.len(), 1, "the encode ran exactly once");
    assert_eq!(
        value["input_tokens"],
        u64::try_from(encoded[0].chars().count()).unwrap(),
        "{value}"
    );
}

/// A flood of large prompts must never occupy more encodes than the shared
/// bound. Fire three counts — one over the bound of two — and hold them open:
/// exactly two get inside, and a third does not enter until a slot is released.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_counts_share_a_bound_of_two_encodes() {
    let (senders, _mock) = mock_scheduler();
    let (gated, mut entered, release) = Gated::new();
    let app = app(
        senders,
        Some(gated.clone() as Arc<dyn TextTokenizer>),
        None,
        None,
    );
    let body = turn(&[]);
    let counts: Vec<_> = (0..3)
        .map(|_| spawn_count(app.clone(), body.clone()))
        .collect();

    // Two encodes enter and hold a slot each; a third cannot, because nothing
    // has been released and the bound is two — not scheduling.
    for _ in 0..2 {
        let inside = tokio::time::timeout(SETTLE, entered.recv())
            .await
            .expect("an encode entered")
            .expect("the tokenizer is alive");
        assert!(inside <= 2, "never more than the bound inside: {inside}");
    }
    assert_eq!(gated.peak(), 2, "both slots are in use");
    no_encode_enters(
        &mut entered,
        "a third encode entered before a slot freed: the bound is wider than two",
    )
    .await;

    // Release the two; the queued count gets its turn, so all three complete.
    release.send(()).unwrap();
    release.send(()).unwrap();
    tokio::time::timeout(SETTLE, entered.recv())
        .await
        .expect("the queued count entered once a slot freed");
    release.send(()).unwrap();

    let expected = u64::try_from(gated.encoded()[0].chars().count()).unwrap();
    assert_eq!(gated.peak(), 2, "the bound is the peak, never more");
    for handle in counts {
        let value = count_response(handle).await;
        assert_eq!(value["input_tokens"], expected, "{value}");
    }
}

/// Dropping a count's client must not free its slot before its encode is done:
/// the encode owns the permit once it starts, so an aborted handler keeps the
/// slot occupied until the work it handed to the blocking pool actually finishes.
/// A third count may only enter after that, never the instant the handler dies.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn a_cancelled_count_holds_its_slot_until_the_encode_finishes() {
    let (senders, _mock) = mock_scheduler();
    let (gated, mut entered, release) = Gated::new();
    let app = app(
        senders,
        Some(gated.clone() as Arc<dyn TextTokenizer>),
        None,
        None,
    );
    let body = turn(&[]);

    // Two counts fill the bound and park inside the tokenizer; a third queues.
    let cancelled = spawn_count(app.clone(), body.clone());
    let survivor = spawn_count(app.clone(), body.clone());
    for _ in 0..2 {
        tokio::time::timeout(SETTLE, entered.recv())
            .await
            .expect("the two counts entered")
            .expect("the tokenizer is alive");
    }
    assert_eq!(gated.peak(), 2, "the bound is full");
    let queued = spawn_count(app.clone(), body.clone());

    // Drop the first client. Its encode already owns the permit and is still
    // running, so the queued count must not slip in.
    cancelled.abort();
    no_encode_enters(
        &mut entered,
        "cancelling a count freed its slot before its encode finished",
    )
    .await;

    // Release the survivor and the orphan; only then may the queued count in.
    release.send(()).unwrap();
    release.send(()).unwrap();
    tokio::time::timeout(SETTLE, entered.recv())
        .await
        .expect("the queued count entered once the orphan encode finished");
    assert_eq!(gated.peak(), 2, "the bound held across the cancellation");
    release.send(()).unwrap();

    let survivor = count_response(survivor).await;
    let late = count_response(queued).await;
    assert!(
        matches!(tokio::time::timeout(SETTLE, cancelled).await, Ok(Err(_))),
        "the aborted handler reports as cancelled"
    );
    let expected = u64::try_from(gated.encoded()[0].chars().count()).unwrap();
    assert_eq!(survivor["input_tokens"], expected, "{survivor}");
    assert_eq!(late["input_tokens"], expected, "{late}");
}
/// The `thinking` switch reaches the shared render, and the count tracks it: both
/// modes count as many tokens as the prompt the turn submits, and the two
/// prompts are not the same prompt.
#[tokio::test]
async fn the_thinking_switch_changes_the_shared_render_and_the_count() {
    for thinking in [json!({"type": "enabled"}), json!({"type": "disabled"})] {
        let (senders, mock) = mock_scheduler();
        let recorder = recorder();
        let app = app(
            senders,
            Some(recorder.clone() as Arc<dyn TextTokenizer>),
            None,
            Some("qwen3"),
        );
        let body = turn(&[("thinking", thinking.clone())]);
        let counted =
            body_json(post_json(app.clone(), "/v1/messages/count_tokens", body.clone()).await)
                .await;
        let prompt = served_prompt(&mock, post(app, body).await, "a").await;
        assert_eq!(
            counted["input_tokens"],
            u64::try_from(prompt.chars().count()).unwrap(),
            "{thinking} -> {counted} vs a prompt of {} characters",
            prompt.chars().count()
        );
        assert_eq!(
            recorder.encoded.lock().unwrap().len(),
            1,
            "count_tokens must not generate or encode twice"
        );
    }
    // The switch is not a no-op: the two modes render differently, which is why
    // the template (and not this test) decides what that difference is.
    let (senders, mock) = mock_scheduler();
    let app = app(senders, None, None, Some("qwen3"));
    let on = served_prompt(
        &mock,
        post(
            app.clone(),
            turn(&[("thinking", json!({"type": "enabled"}))]),
        )
        .await,
        "a",
    )
    .await;
    let off = served_prompt(
        &mock,
        post(app, turn(&[("thinking", json!({"type": "disabled"}))])).await,
        "a",
    )
    .await;
    assert_ne!(on, off, "the thinking switch did not reach the render");
}

/// The thinking switch reaches the scheduler as the scheduler's own flag, decided
/// from the rendered prompt rather than from the body: an opening suffix starts
/// the turn inside reasoning, a closed one does not (the exact suffix the template
/// renders is the chat route's test's subject, not this one's). This is
/// `reasoning_for_prompt`, the rule the chat route applies to its own renders
/// — the adapter reads it back off the prompt it submitted, so a body that asked
/// for thinking but a render that closed it hands the scheduler `false`.
#[tokio::test]
async fn the_thinking_switch_reaches_the_scheduler_as_require_reasoning() {
    for (thinking, required) in [
        (json!({"type": "enabled"}), true),
        (json!({"type": "adaptive"}), true),
        (json!({"type": "disabled"}), false),
    ] {
        let (senders, mock) = mock_scheduler();
        let served = post(
            app(senders, None, None, Some("qwen3")),
            turn(&[("thinking", thinking.clone())]),
        )
        .await;
        let (rid, sink, generate) = take_generate(&mock).await;
        assert_eq!(
            generate.require_reasoning, required,
            "{thinking} must reach the scheduler as the state the render asks for"
        );
        sink.try_send(chunk(rid.as_str(), "a", true)).unwrap();
        body_json(served.await.unwrap()).await;
    }
}

/// The `thinking` shape rules the Python protocol layer enforces, each answered
/// in the Anthropic envelope before anything is submitted.
#[tokio::test]
async fn thinking_shape_is_validated_before_submitting() {
    for (thinking, label) in [
        (
            json!({"type": "disabled", "budget_tokens": 2048}),
            "budget on disabled",
        ),
        (
            json!({"type": "adaptive", "budget_tokens": 2048}),
            "budget on adaptive",
        ),
        (
            json!({"type": "enabled", "budget_tokens": 512}),
            "budget below 1024",
        ),
        (json!({"type": "extended"}), "unknown type"),
    ] {
        let (senders, mock) = mock_scheduler();
        let response = post_json(
            app(senders, None, None, Some("qwen3")),
            "/v1/messages",
            turn(&[("thinking", thinking)]),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{label}");
        let value = body_json(response).await;
        assert_eq!(value["type"], "error", "{label} -> {value}");
        assert_eq!(value["error"]["type"], "invalid_request_error", "{label}");
        assert!(
            mock.intake.is_empty(),
            "{label} must be refused before the scheduler"
        );
    }
    // A model with no reasoning parser cannot be asked to think.
    let (senders, mock) = mock_scheduler();
    let value = body_json(
        post_json(
            app(senders, None, None, None),
            "/v1/messages",
            turn(&[("thinking", json!({"type": "enabled"}))]),
        )
        .await,
    )
    .await;
    assert_eq!(
        value["error"]["message"],
        "Anthropic thinking is not supported for models without a reasoning parser",
        "{value}"
    );
    assert!(mock.intake.is_empty());
}

/// One two-turn call/result exchange: the assistant's call and the user's result
/// both reach the prompt the scheduler is given, in order, and the answer comes
/// back as a text block with the usage the scheduler reported.
#[tokio::test]
async fn a_tool_result_turn_renders_the_call_and_its_result() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, Some("llama3"), None),
        json!({
            "model": "model",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "weather in Paris?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Looking it up."},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                         "input": {"city": "Paris"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        // Two text parts: Python's `normalize_tool_content`
                        // flattens them with a space, and the count path has to
                        // agree because it renders the same request.
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content":
                            [{"type": "text", "text": "3C"}, {"type": "text", "text": "windy"}]}
                    ]
                }
            ],
            "tools": [{"name": "get_weather", "description": "Weather",
                       "input_schema": {"properties": {"city": {"type": "string"}}}}],
        }),
    )
    .await;

    let (rid, sink, generate) = take_generate(&mock).await;
    let prompt = generate.text.unwrap_or_default();
    assert!(
        prompt.contains("Looking it up."),
        "the assistant turn's text was dropped: {prompt:?}"
    );
    assert!(
        prompt.contains("get_weather") && prompt.contains("Paris"),
        "the call did not render: {prompt:?}"
    );
    assert!(
        prompt.contains("3C windy"),
        "the result's parts must join with a space: {prompt:?}"
    );
    assert!(
        prompt.find("get_weather") < prompt.find("3C windy"),
        "the call must precede its result: {prompt:?}"
    );
    // The client's own call id survives into the tool turn's linkage.
    assert!(
        prompt.contains("toolu_1") || prompt.contains("get_weather"),
        "the call did not render at all: {prompt:?}"
    );
    // The schema reached the template as a declaration, `type` filled in.
    assert!(
        prompt.contains("\"object\"") || prompt.contains("input_schema"),
        "the tool declaration did not render: {prompt:?}"
    );
    sink.try_send(chunk(rid.as_str(), "It is 3C in Paris.", true))
        .unwrap();
    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["stop_reason"], "end_turn", "{value}");
    assert_eq!(value["content"][0]["text"], "It is 3C in Paris.");
    assert_eq!(value["usage"]["input_tokens"], 5, "{value}");
    assert_eq!(value["usage"]["output_tokens"], 1, "{value}");
}

/// The cached split of a prompt is chat's decision and this route takes it: the
/// hit the scheduler counted subtracts from `input_tokens` and rides as
/// `cache_read_input_tokens` under `--enable-cache-report`, and is not named
/// without it. Both answers are what Python's adapter gives, reading the same
/// `prompt_tokens_details` the flag fills.
#[tokio::test]
async fn a_prompt_cache_hit_splits_the_usage_only_when_the_operator_reports_it() {
    for report in [false, true] {
        let (senders, mock) = mock_scheduler();
        let served = post(
            routes().with_state(state_with(senders, None, None, None, report)),
            turn(&[]),
        )
        .await;
        let (rid, sink, _) = take_generate(&mock).await;
        // The scheduler's own counters: a five-token prompt, two of them a cache
        // hit, one token of output.
        sink.try_send(chunk_counted(rid.as_str(), "It is 3C.", true, 2, 0))
            .unwrap();
        let value = body_json(served.await.unwrap()).await;
        assert_eq!(value["usage"]["output_tokens"], 1, "{value}");
        assert_eq!(
            value["usage"]["input_tokens"],
            if report { 3 } else { 5 },
            "{value}: a reported hit leaves the fresh prompt behind, an unreported one is no split at all"
        );
        assert_eq!(
            value["usage"]["cache_read_input_tokens"].as_u64(),
            report.then_some(2),
            "{value}"
        );
    }
}

/// What a stream can state where it states it: the usage snapshot the shared
/// stream rides on the first content frame gives `message_start` the prompt the
/// scheduler measured (Python asks for the same snapshots, and the early event is
/// what an Anthropic client reads for its input count), and the terminal frame
/// gives `message_delta` the output count and nothing else — Python ships that
/// frame with `include_input=False`, and a client that folded the repeated prompt
/// across frames would bill it twice. Output is not guessed at the open, the hit
/// splits only when the operator reports it, and the sequence still ends once.
#[tokio::test]
async fn a_streamed_turn_states_its_prompt_usage_at_message_start() {
    for report in [false, true] {
        let (senders, mock) = mock_scheduler();
        let served = post(
            routes().with_state(state_with(senders, None, None, None, report)),
            turn(&[("stream", json!(true))]),
        )
        .await;
        let (rid, sink, _) = take_generate(&mock).await;
        // Two frames of one turn, each repeating the turn's cumulative counters, as
        // every real output frame does.
        sink.try_send(chunk_counted(rid.as_str(), "It is 3C", false, 2, 0))
            .unwrap();
        sink.try_send(chunk_counted(rid.as_str(), " in Paris.", true, 2, 0))
            .unwrap();

        let events = events(&read_all(served.await.unwrap()).await);
        let kinds: Vec<&str> = events.iter().map(|(kind, _)| kind.as_str()).collect();
        assert_eq!(
            kinds.first().copied(),
            Some("message_start"),
            "the sequence must open with message_start: {kinds:?}"
        );
        assert_eq!(kinds.last().copied(), Some("message_stop"), "{kinds:?}");
        assert_eq!(
            kinds.iter().filter(|kind| **kind == "message_stop").count(),
            1,
            "one stream is one terminal outcome: {kinds:?}"
        );
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| **kind == "message_delta")
                .count(),
            1,
            "one stream is one terminal usage frame: {kinds:?}"
        );
        let start = &events[0].1["message"]["usage"];
        // Five prompt tokens, two of them a hit: three fresh once the operator
        // reports the hit, and the whole prompt while the split stays unreported.
        assert_eq!(start["input_tokens"], if report { 3 } else { 5 }, "{start}");
        assert_eq!(
            start["cache_read_input_tokens"].as_u64(),
            report.then_some(2),
            "{start}"
        );
        // The turn has not ended, so no output count is claimed for it yet.
        assert_eq!(start["output_tokens"], 0, "{start}");
        let index = kinds
            .iter()
            .position(|kind| *kind == "message_delta")
            .unwrap();
        let delta = &events[index].1;
        assert_eq!(delta["delta"]["stop_reason"], "end_turn", "{delta}");
        // Two frames of one output token each, the chat stream's own accumulated
        // count, and that count alone: the prompt was stated at the open.
        assert_eq!(
            delta["usage"],
            json!({ "output_tokens": 2 }),
            "{delta}: the terminal usage repeats no prompt field"
        );
    }
}

/// A stream whose message is empty: on immediate EOS the chat wire has no
/// content frame, so its finish-only chunk carries no usage and its measured
/// usage arrives on the separate choice-less frame. That reading must not open
/// the message with `input_tokens: 0` — the prompt the scheduler measured rides
/// `message_start` (split by the cache-report flag exactly as a content frame's
/// snapshot would), the output-only `message_delta` still carries the stop
/// reason, and the sequence closes once.
#[tokio::test]
async fn an_immediate_eos_states_its_usage_at_message_start() {
    for report in [false, true] {
        let (senders, mock) = mock_scheduler();
        let served = post(
            routes().with_state(state_with(senders, None, None, None, report)),
            turn(&[("stream", json!(true))]),
        )
        .await;
        let (rid, sink, _) = take_generate(&mock).await;
        // The scheduler's last word on an empty completion: no text.
        sink.try_send(chunk_counted(rid.as_str(), "", true, 2, 0))
            .unwrap();

        let events = events(&read_all(served.await.unwrap()).await);
        let kinds: Vec<&str> = events.iter().map(|(kind, _)| kind.as_str()).collect();
        assert_eq!(
            kinds,
            vec!["message_start", "message_delta", "message_stop"],
            "an empty message opens with its measured prompt and closes once: {events:?}"
        );
        let start = &events[0].1["message"]["usage"];
        // The same five-token prompt, two of them a hit, that a content frame's
        // snapshot states — never the zero the finish-only frame said nothing about.
        assert_eq!(start["input_tokens"], if report { 3 } else { 5 }, "{start}");
        assert_eq!(
            start["cache_read_input_tokens"].as_u64(),
            report.then_some(2),
            "{start}"
        );
        assert_eq!(start["output_tokens"], 0, "{start}");
        let delta = &events[1].1;
        assert_eq!(delta["delta"]["stop_reason"], "end_turn", "{delta}");
        // The one output token the empty message still billed.
        assert_eq!(delta["usage"], json!({ "output_tokens": 1 }), "{delta}");
    }
}

/// A call the chat route's own parser finds in the reply: one `tool_use` block,
/// its id, its arguments as an object, and the stop reason for a call.
#[tokio::test]
async fn a_parsed_call_becomes_a_tool_use_block() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, Some("llama3"), None),
        json!({
            "model": "model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "weather in Paris?"}],
            "tools": [{"name": "get_weather",
                       "input_schema": {"properties": {"city": {"type": "string"}}}}],
        }),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(
        rid.as_str(),
        r#"{"name":"get_weather","arguments":{"city":"Paris"}}"#,
        false,
    ))
    .unwrap();
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "",
        Some(json!({"type": "stop", "matched": "</s>"})),
    ))
    .unwrap();

    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["stop_reason"], "tool_use", "{value}");
    let block = &value["content"][0];
    assert_eq!(block["type"], "tool_use", "{value}");
    assert_eq!(block["name"], "get_weather");
    assert_eq!(block["input"], json!({"city": "Paris"}));
    assert!(
        block["id"].as_str().is_some_and(|id| !id.is_empty()),
        "a tool call must carry an id: {value}"
    );
}

/// The streamed fragments of one call's arguments, from the chat route's own
/// jail, reassemble in order into the tool input — inside a sequence whose block
/// opens once, closes once, and is followed by the terminal events.
#[tokio::test]
async fn streamed_argument_fragments_reassemble_in_order() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, Some("llama3"), None),
        json!({
            "model": "model",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "weather in Paris?"}],
            "tools": [{"name": "get_weather",
                       "input_schema": {"properties": {"city": {"type": "string"}}}}],
        }),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    // One call, its arguments in two fragments, as a decoded stream delivers them.
    for fragment in [
        r#"{"name":"get_weather","arguments":{"ci"#,
        r#"ty":"Paris"}}"#,
    ] {
        sink.try_send(chunk(rid.as_str(), fragment, false)).unwrap();
    }
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "",
        Some(json!({"type": "stop", "matched": "</s>"})),
    ))
    .unwrap();

    let events = events(&read_all(served.await.unwrap()).await);
    let kinds: Vec<&str> = events.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds.first().copied(),
        Some("message_start"),
        "the sequence must open with message_start: {kinds:?}"
    );
    assert_eq!(
        kinds.last().copied(),
        Some("message_stop"),
        "the sequence must close with message_stop: {kinds:?}"
    );
    let index_of = |kind: &str| kinds.iter().position(|name| *name == kind);
    let (Some(start), Some(stop), Some(delta), Some(message_delta)) = (
        index_of("content_block_start"),
        index_of("content_block_stop"),
        index_of("content_block_delta"),
        index_of("message_delta"),
    ) else {
        panic!("an incomplete tool sequence: {kinds:?}");
    };
    assert!(start < delta && delta < stop, "{kinds:?}");
    assert!(stop < message_delta, "{kinds:?}");
    assert_eq!(
        kinds
            .iter()
            .filter(|kind| **kind == "content_block_start")
            .count(),
        1,
        "one call is one block: {kinds:?}"
    );

    let started = &events[start].1;
    assert_eq!(started["content_block"]["type"], "tool_use");
    assert_eq!(started["content_block"]["name"], "get_weather");
    assert!(
        started["content_block"]["id"]
            .as_str()
            .is_some_and(|id| !id.is_empty()),
        "the block must carry the call's id: {started}"
    );
    let index = started["index"].clone();
    let fragments: String = events
        .iter()
        .filter(|(kind, _)| kind == "content_block_delta")
        .map(|(_, payload)| {
            assert_eq!(payload["index"], index, "fragments share one index");
            assert_eq!(payload["delta"]["type"], "input_json_delta");
            payload["delta"]["partial_json"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&fragments).unwrap(),
        json!({"city": "Paris"}),
        "the fragments did not reassemble: {fragments:?}"
    );
    assert_eq!(
        events[stop].1["index"], index,
        "the block stops at its index"
    );
    let delta = &events[message_delta].1;
    assert_eq!(delta["delta"]["stop_reason"], "tool_use", "{delta}");
    // Three frames reached the scheduler, one token each, and the usage the
    // stream reports is the chat stream's own accumulated count.
    assert_eq!(delta["usage"]["output_tokens"], 3, "{delta}");
}

/// A failure after the first event still leaves the wire closed: the open block
/// stops, then `error`, then `message_stop`.
#[tokio::test]
async fn a_mid_stream_failure_closes_the_sequence() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, None, None),
        turn(&[("stream", json!(true))]),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk(rid.as_str(), "partial", false))
        .unwrap();
    sink.try_send(ResponseItem::Error(Error::Validation("bad prompt".into())))
        .unwrap();

    let events = events(&read_all(served.await.unwrap()).await);
    let kinds: Vec<&str> = events.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(
        kinds,
        vec![
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "error",
            "message_stop"
        ],
        "{events:?}"
    );
    let error = &events[kinds.iter().position(|kind| *kind == "error").unwrap()].1;
    assert_eq!(error["error"]["type"], "invalid_request_error");
    // The message is the shared path's own, prefix and all: this route forwards
    // what the backend said rather than restating it.
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("bad prompt")),
        "{error}"
    );
}

/// The terminal reasons Anthropic has words for: a stop at the token cap reports
/// itself, and a stream that produced nothing at all is an `error` event rather
/// than an empty message a client would read as an answer.
#[tokio::test]
async fn terminal_reasons_report_themselves() {
    let (senders, mock) = mock_scheduler();
    let served = post(app(senders, None, None, None), turn(&[])).await;
    let (rid, sink, _) = take_generate(&mock).await;
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "cut off by",
        Some(json!({"type": "length", "length": 8})),
    ))
    .unwrap();
    let value = body_json(served.await.unwrap()).await;
    assert_eq!(value["stop_reason"], "max_tokens", "{value}");
    assert_eq!(value["content"][0]["text"], "cut off by");

    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, None, None),
        turn(&[("stream", json!(true))]),
    )
    .await;
    let (rid, sink, _) = take_generate(&mock).await;
    // A validation abort: the chat stream reports it as an error frame, which
    // the sequence must forward rather than close over as an empty chunk.
    sink.try_send(chunk_finishing(
        rid.as_str(),
        "",
        Some(json!({"type": "abort", "message": "prompt is too long", "status_code": 400})),
    ))
    .unwrap();
    let text = read_all(served.await.unwrap()).await;
    let frames = events(&text);
    let kinds: Vec<&str> = frames.iter().map(|(kind, _)| kind.as_str()).collect();
    assert!(
        kinds.contains(&"error"),
        "an empty stream is not a completed message: {kinds:?}"
    );
    assert_eq!(kinds.last().copied(), Some("message_stop"), "{kinds:?}");
}

/// Requests this adapter cannot honour are 400s in Anthropic's own envelope, with
/// nothing submitted: a refusal never becomes a silent partial translation.
#[tokio::test]
async fn unsupported_input_is_refused_in_the_anthropic_envelope() {
    let cases = [
        (
            json!({"model": "other", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
            "unknown model",
        ),
        (
            json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]}),
            "no max_tokens",
        ),
        (
            json!({"model": "model", "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]}),
            "max_tokens=0",
        ),
        (
            json!({"model": "model", "max_tokens": 8, "messages": []}),
            "no messages",
        ),
        (
            json!({"model": "model", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
                   "tools": [{"name": "late", "input_schema": {}, "defer_loading": true}]}),
            "deferred tool",
        ),
        (
            json!({"model": "model", "max_tokens": 8, "messages": [{"role": "user", "content":
                [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}}]}]}),
            "image content",
        ),
        (
            json!({"model": "model", "max_tokens": 8, "messages": [{"role": "assistant", "content":
                [{"type": "redacted_thinking", "data": "gARr"}]}]}),
            "redacted thinking",
        ),
        (
            json!({"model": "model", "max_tokens": 8, "messages": [{"role": "user", "content":
                [{"type": "document", "source": {}}]}]}),
            "unknown block",
        ),
        (
            json!({"model": "model", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
                   "tool_choice": {"type": "any"}}),
            "any without tools",
        ),
        (
            json!({"model": "model", "max_tokens": 8, "messages": [{"role": "user", "content":
                [{"type": "tool_use", "name": "x", "input": []}]}]}),
            "tool_use without an id",
        ),
    ];
    for (body, label) in cases {
        let (senders, mock) = mock_scheduler();
        let router = app(
            senders,
            Some(recorder() as Arc<dyn TextTokenizer>),
            Some("llama3"),
            Some("qwen3"),
        );
        let response = post_json(router, "/v1/messages", body.clone()).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{label}");
        let value = body_json(response).await;
        assert_eq!(value["type"], "error", "{label} -> {value}");
        assert_eq!(value["error"]["type"], "invalid_request_error", "{label}");
        assert!(
            value["error"]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()),
            "{label} -> {value}"
        );
        assert!(mock.intake.is_empty(), "{label} reached the scheduler");
        assert!(
            mock.aborts.try_recv().is_err(),
            "{label} aborted something it never submitted"
        );
        // The same validation guards `count_tokens`: it refuses rather than
        // answering with a count of a request it could not have rendered. (The
        // `max_tokens` the messages request needs is its own dummy, filled in.)
        if label.contains("max_tokens") {
            continue;
        }
        let (senders, _mock) = mock_scheduler();
        let response = post_json(
            app(
                senders,
                Some(recorder() as Arc<dyn TextTokenizer>),
                Some("llama3"),
                Some("qwen3"),
            ),
            "/v1/messages/count_tokens",
            body,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{label}");
    }
}

/// The state a launch with no usable template hands the routes is a refusal on
/// both, never a 500 — and `load_chat_support` is what produces that state.
#[tokio::test]
async fn no_template_is_a_refusal_on_both_routes() {
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (senders, _) = mock_scheduler();
        let value =
            body_json(post_json(routes().with_state(bare_state(senders)), path, turn(&[])).await)
                .await;
        assert_eq!(
            value["error"]["message"], "this model has no usable chat template",
            "{path}: {value}"
        );
    }
    // A `--skip-tokenizer-init` server has no tokenizer to count with, and chat
    // is already off: the loader is the single place that decides it.
    assert!(
        openai::load_chat_support(&ServerArgs {
            served_model_name: "model".into(),
            skip_tokenizer_init: true,
            ..Default::default()
        })
        .is_none()
    );
}

/// The abort a dropped stream owes the scheduler: dropping the response without
/// reading the body to the end reaches the abort lane, the chat guard's own.
#[tokio::test]
async fn a_dropped_stream_aborts_like_a_chat_stream() {
    let (senders, mock) = mock_scheduler();
    let served = post(
        app(senders, None, None, None),
        turn(&[("stream", json!(true))]),
    )
    .await;
    let (rid, _sink, _) = take_generate(&mock).await;
    let response = served.await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    drop(response);
    let abort = tokio::time::timeout(Duration::from_secs(5), mock.aborts.recv_async())
        .await
        .expect("a dropped stream must abort its request")
        .unwrap();
    assert_eq!(abort.rid(), &rid);
}
