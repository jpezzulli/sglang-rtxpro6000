//! Production-path regression for rendered-prompt token reuse (`prefix_cache.rs`).
//!
//! Drives the real opt-in construction and the real `TokenizerWorker` encode
//! route (no mock): a growing rendered conversation, a repeated turn, an
//! earlier-history edit, and the raw/stop paths, asserting the EXACT token ids
//! the plain encoder produces and — test-only evidence of warm reuse — the
//! exact cached-token counts per encode. The observer exists only here; the
//! normal route (`text_backend`, no observer) is exercised too.
//!
//! Run (same tokenizer gate as the prototype experiment):
//! ```text
//! SGLANG_PENNY_RUST_TOKEN_REUSE=1 SGLANG_PREFIX_CACHE_TOKENIZER=/path/tokenizer.json \
//!   cargo test -p sglang-server prefix_cache_integration -- --ignored --nocapture
//! ```
//! The opt-in is passed to `build` explicitly, so every assertion is
//! deterministic; the env-reading entrypoint is probed only when the toggle is
//! set in the environment (the command above).

use std::sync::Arc;

use dynamo_tokenizers::{CacheTokenUsage, CacheTokenUsageFn};

use super::prefix_cache;
use super::{DynamoTokenizer, TextTokenizer, TokenizerWorker, load_tokenizer, strip_auto_specials};
use crate::message::request::{GenerateRequest, Request, RequestKind};
use crate::message::response::ResponseSink;
use crate::message::sampling::SamplingParams;
use crate::runtime::Runnable;
use crate::tokenizer_manager::wiring::TmEvent;
use crate::utils::error::Error;
use crate::utils::fsm::RequestState;

const IM_START: &str = "\u{3c}|im_start|\u{3e}";
const IM_END: &str = "\u{3c}|im_end|\u{3e}";
/// Strict thinking, as the maintained template renders it: the assistant turn
/// opens with the plain think tag (ASCII 60/62 around `think`), not a marker.
const GENERATION_PREFIX: &str = "\u{3c}|im_start|\u{3e}assistant\n\u{3c}think\u{3e}\n";

/// One request through the real pool stage; returns the filled `input_ids` and
/// the stop-window token count the worker computed.
fn produced(
    backend: &Arc<dyn TextTokenizer>,
    text: &str,
    skip_special_tokens: bool,
) -> (Vec<i32>, usize) {
    let (req_tx, req_rx) = flume::unbounded::<Request>();
    let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
    req_tx
        .send(Request {
            rid: "1".into(),
            state: RequestState::Tokenizing,
            sink: ResponseSink::Local(tokio::sync::mpsc::channel(4).0),
            // Metrics timing anchor (see `Request::start`).
            start: std::time::Instant::now(),
            kind: RequestKind::Generate(Box::new(GenerateRequest {
                rid: "1".into(),
                text: Some(text.into()),
                skip_special_tokens,
                sampling_params: SamplingParams {
                    stop_strs: vec![IM_END.to_string()],
                    ..Default::default()
                },
                ..Default::default()
            })),
        })
        .expect("send");
    drop(req_tx); // closes the loop after one request
    TokenizerWorker::new(req_rx, tm_tx, backend.clone()).run();
    let TmEvent::Tokenized(req) = tm_rx.try_recv().expect("worker returned the request") else {
        panic!("expected a Tokenized request");
    };
    let RequestKind::Generate(g) = &req.kind else {
        panic!("expected a generate request");
    };
    (
        g.input_ids.clone().expect("tokenized"),
        g.sampling_params.stop_str_max_len,
    )
}

/// Offline regression for the dense-bypass strip: a tokenizer whose
/// post-processor auto-prepends one BOS must lose that prefix on EVERY
/// rendered-prompt route — the cache fast path and the marker-dense plain
/// encode+strip bypass alike (`PrefixReuse::auto_specials` must be the
/// reference's probe, not the trait's empty default, or the bypass keeps an
/// extra leading special). Also pins that the raw path keeps the BOS.
#[test]
fn bypass_strips_the_auto_prepended_prefix() {
    // Tiny WordLevel tokenizer (same shape as the dependency's own fixture):
    // TemplateProcessing prepends `<bos>` (id 3) to every add-special encode.
    const BOS_ID: i32 = 3;
    const TOKENIZER_JSON: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
            {"id": 3, "content": "<bos>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
            {"id": 4, "content": "<|im_start|>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
            {"id": 5, "content": "<|im_end|>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [3], "tokens": ["<bos>"]}
            }
        },
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0, "hello": 1, "world": 2, "<bos>": 3, "<|im_start|>": 4, "<|im_end|>": 5, "user": 6, "assistant": 7},
            "unk_token": "<unk>"
        }
    }"#;
    let dir = std::env::temp_dir().join(format!("sglang-reuse-bos-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("tokenizer.json");
    std::fs::write(&file, TOKENIZER_JSON).unwrap();
    let path = file.to_str().unwrap();
    let tokenizer = load_tokenizer(Some(path), None, false).unwrap().unwrap();
    let reference = DynamoTokenizer::new(tokenizer.clone());
    assert_eq!(
        reference.auto_specials(),
        vec![BOS_ID],
        "the fixture must auto-prepend exactly one BOS"
    );
    let expect = |text: &str| {
        strip_auto_specials(
            reference.encode(text).expect("encode"),
            &reference.auto_specials(),
        )
    };

    let (usage_tx, usage) = flume::unbounded::<CacheTokenUsage>();
    let observer: CacheTokenUsageFn = Arc::new(move |u| usage_tx.send(u).unwrap());
    let reused = prefix_cache::build(&tokenizer, Some(path), None, true, Some(observer));

    // A prompt shaped like the real chat render: it ends in the generation
    // prefix, past the last marker (boundaries at the very end of the input
    // are not cached, so a prompt ending exactly on a marker never hits
    // deeper than its first boundary).
    let prompt = format!("{IM_START}user\nhello world\n{IM_END}\n{IM_START}assistant\n");
    assert_eq!(
        expect(&prompt),
        vec![4, 6, 1, 2, 5, 4, 7],
        "fixture ids: first genuine token differs from the BOS"
    );
    assert!(
        matches!(reused.encode_rendered(&prompt), Some(Ok(_))),
        "the prerequisites must hold and the fast route be active"
    );
    // The probe is the cold encode: it populates every boundary prefix.
    assert_eq!(
        usage.try_recv().expect("one usage event per cached encode"),
        CacheTokenUsage {
            cached_tokens: 0,
            uncached_tokens: expect(&prompt).len()
        },
        "cold miss"
    );
    let (ids, _) = produced(&reused, &prompt, true);
    assert_eq!(
        ids,
        expect(&prompt),
        "fast route: ids match the plain encode+strip"
    );
    // Warm reuse hits the deepest boundary — the generation prefix's
    // marker, the same rule the Flash-Next test pins with `last_boundary`.
    let warm_prefix = &prompt[..prompt.rfind(IM_START).unwrap() + IM_START.len()];
    let cached = expect(warm_prefix).len();
    assert_eq!(
        usage.try_recv().expect("warm encode"),
        CacheTokenUsage {
            cached_tokens: cached,
            uncached_tokens: ids.len() - cached,
        },
        "warm hit: the fast route really goes through the cache"
    );

    // Marker-dense (> MAX_CACHE_BOUNDARIES): the bypass takes the worker's
    // plain encode+strip, which must strip the same prefix the cache omits.
    let dense = format!(
        "{}{prompt}",
        format!("{IM_START}user\n{IM_END}\n").repeat(600)
    );
    assert!(
        reused.encode_rendered(&dense).is_none(),
        "a marker-dense prompt must bypass"
    );
    let (ids, _) = produced(&reused, &dense, true);
    assert_eq!(
        ids,
        expect(&dense),
        "bypass: no extra leading BOS, no lost first token"
    );
    assert_eq!(ids[0], 4, "the first genuine token survives");
    assert!(
        usage.is_empty(),
        "a dense bypass must not consult or populate the cache"
    );

    // Raw prompts keep the post-processor BOS.
    let (ids, _) = produced(&reused, &prompt, false);
    assert_eq!(ids, reference.encode(&prompt).unwrap());
    assert_eq!(ids[0], BOS_ID, "raw keeps its auto prefix");
    assert!(usage.is_empty(), "raw prompts must not touch the cache");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "requires local Flash-Next SGLANG_PREFIX_CACHE_TOKENIZER"]
fn token_reuse_produces_the_production_prompt_tokens() {
    let file = std::env::var("SGLANG_PREFIX_CACHE_TOKENIZER").unwrap();
    assert_eq!(
        std::path::Path::new(&file).file_name().unwrap(),
        "tokenizer.json",
        "supply the local Flash-Next tokenizer.json"
    );
    let tokenizer = load_tokenizer(Some(&file), None, false).unwrap().unwrap();
    let reference = DynamoTokenizer::new(tokenizer.clone());
    let expect = |text: &str| {
        strip_auto_specials(
            reference.encode(text).expect("encode"),
            &reference.auto_specials(),
        )
    };
    let stop_len = reference.encode(IM_END).expect("stop encodes").len();

    // The shape the chat template renders, with strict-thinking generation.
    let system = format!("{IM_START}system\nUse the tools.\n{IM_END}\n");
    let base = format!("{system}{IM_START}user\nRead the log.\n{IM_END}\n{GENERATION_PREFIX}");
    let grow = |prev: &str, answer: &str, question: &str| {
        format!(
            "{prev}Consider it: {answer}.\n{IM_END}\n{IM_START}user\n{question}\n{IM_END}\n{GENERATION_PREFIX}"
        )
    };
    let turn1 = grow(&base, "the result is 21", "Check again.");
    let turn2 = grow(&turn1, "the result holds", "Show the calculation.");
    // The deepest cache boundary of a fixture text: the end of its last
    // special-token occurrence (all boundaries are cached by the prior run).
    fn last_boundary(text: &str) -> &str {
        let start = text
            .rfind(IM_START)
            .expect("fixture ends in a generation prefix");
        &text[..start + IM_START.len()]
    }

    let (usage_tx, usage) = flume::unbounded::<CacheTokenUsage>();
    let observer: CacheTokenUsageFn = Arc::new(move |u| usage_tx.send(u).unwrap());
    let reused = prefix_cache::build(&tokenizer, Some(&file), None, true, Some(observer));
    let check = |label: &str, text: &str, cached_prefix: &str| {
        let (ids, stop_max) = produced(&reused, text, true);
        assert_eq!(
            ids,
            expect(text),
            "{label}: ids must match the plain encoder"
        );
        assert_eq!(
            stop_max, stop_len,
            "{label}: stops stay measured by the reference"
        );
        let cached = if cached_prefix.is_empty() {
            0
        } else {
            expect(cached_prefix).len()
        };
        assert_eq!(
            usage.try_recv().expect("one usage event per cached encode"),
            CacheTokenUsage {
                cached_tokens: cached,
                uncached_tokens: ids.len() - cached,
            },
            "{label}: warm prefix use"
        );
    };

    check("cold turn", &base, "");
    check("repeat", &base, last_boundary(&base));
    check("growing turn 1", &turn1, last_boundary(&base));
    // The point of `with_extend`: each turn hits deeper than the last.
    check("growing turn 2", &turn2, last_boundary(&turn1));
    // An edit deep in the history still reuses every boundary before it.
    let edited = base.replacen("Read", "Check", 1);
    check("history edit", &edited, &format!("{system}{IM_START}"));
    // A pasted conversation dense with markers bypasses the dense guard:
    // exact ids via the plain encode+strip path, and the cache is neither
    // consulted nor polluted — normal reuse keeps working afterwards.
    let dense = format!(
        "{}{base}",
        format!("{IM_START}user\n{IM_END}\n").repeat(600)
    );
    let (ids, _) = produced(&reused, &dense, true);
    assert_eq!(ids, expect(&dense), "marker-dense prompt keeps exact ids");
    assert!(
        usage.is_empty(),
        "a dense bypass must not report usage or populate"
    );
    check("reuse after dense bypass", &base, last_boundary(&base));
    assert!(usage.is_empty(), "one usage event per rendered encode");

    // Raw prompts (`/generate`, skip off): the plain encode, specials included,
    // and the cache is never consulted.
    let (ids, _) = produced(&reused, &base, false);
    assert_eq!(
        ids,
        reference.encode(&base).unwrap(),
        "raw keeps its specials"
    );
    assert!(usage.is_empty(), "raw prompts must not touch the cache");

    // The empty-prompt 400 survives the fast path (the cache would answer `[]`).
    assert!(matches!(
        reused.encode_rendered(""),
        Some(Err(Error::Validation(_)))
    ));

    // Off: the pool is exactly the plain backend — no fast path at all, and it
    // produces the same prompt tokens.
    let plain = prefix_cache::build(&tokenizer, Some(&file), None, false, None);
    assert!(plain.encode_rendered("x").is_none());
    assert_eq!(produced(&plain, &turn1, true).0, expect(&turn1));

    // An unmet precondition disables the opt-in once, at startup, without
    // breaking the server (this is every non-Flash-Next tokenizer).
    let stub = std::env::temp_dir().join(format!("sglang-reuse-off-{}", std::process::id()));
    std::fs::create_dir_all(&stub).unwrap();
    std::fs::write(stub.join("tokenizer.json"), r#"{"added_tokens":[]}"#).unwrap();
    let fallback = prefix_cache::build(&tokenizer, Some(&stub.to_string_lossy()), None, true, None);
    assert!(
        fallback.encode_rendered("x").is_none(),
        "a tokenizer that fails the prerequisites must stay on the plain path"
    );
    std::fs::remove_dir_all(&stub).unwrap();

    // The real startup entrypoint, with the toggle in the environment and no
    // test observer: same exact ids.
    if std::env::var(prefix_cache::TOKEN_REUSE_ENV).is_ok_and(|v| v == "1") {
        let opted = prefix_cache::text_backend(&tokenizer, Some(&file), None);
        assert!(
            opted.encode_rendered("probe").is_some(),
            "{0}=1 must enable the fast path",
            prefix_cache::TOKEN_REUSE_ENV
        );
        assert_eq!(
            produced(&opted, &base, true).0,
            expect(&base),
            "the normal route needs no test observer"
        );
    } else {
        println!(
            "set {}=1 to also exercise the env-var entrypoint",
            prefix_cache::TOKEN_REUSE_ENV
        );
    }
}
