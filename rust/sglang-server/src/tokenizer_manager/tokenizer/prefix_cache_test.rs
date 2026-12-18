use std::fs::File;
use std::io::BufReader;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use dynamo_tokenizers::traits::{Encoder, Tokenizer};
use dynamo_tokenizers::{
    CacheTokenUsage, CachedTokenizer, TokenizerOptions, create_tokenizer_from_file_with_options,
};
use serde::Deserialize;

use super::{DynamoTokenizer, Path, TextTokenizer, load_tokenizer, strip_auto_specials};
use std::sync::Arc;

const IM_START: &str = "<|im_start|>";
const GENERATION_PREFIX: &str = "<|im_start|>assistant\n<think>\n";
const BUDGET: usize = 64 * 1024 * 1024;
const ROUNDS: usize = 5;

#[derive(Deserialize)]
struct TokenizerJson {
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    special: bool,
    normalized: bool,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
}

struct FlashNext {
    reference: DynamoTokenizer,
    auto_specials: Vec<i32>,
    inner: Arc<dyn Tokenizer>,
    boundaries: Vec<String>,
}

impl FlashNext {
    fn load(path: &str) -> Self {
        assert!(
            Path::new(path).is_file() && Path::new(path).file_name().unwrap() == "tokenizer.json",
            "supply the local Flash-Next tokenizer.json"
        );
        let reference =
            DynamoTokenizer::new(load_tokenizer(Some(path), None, false).unwrap().unwrap());
        let auto_specials = reference.auto_specials();
        let inner = create_tokenizer_from_file_with_options(
            path,
            TokenizerOptions {
                add_special_tokens: false,
            },
        )
        .unwrap();
        let manifest: TokenizerJson =
            serde_json::from_reader(BufReader::new(File::open(path).unwrap())).unwrap();
        // Flash-Next registers these in tokenizer.json. A split immediately
        // after a token requires that it match literally and consume no
        // neighboring text. Tool and reasoning tags are ordinary added tokens.
        let boundaries: Vec<_> = manifest
            .added_tokens
            .into_iter()
            .filter(|t| t.special && !t.normalized && !t.single_word && !t.lstrip && !t.rstrip)
            .map(|t| t.content)
            .collect();
        for marker in [IM_START, "<|im_end|>"] {
            assert!(boundaries.iter().any(|t| t == marker));
        }
        Self {
            reference,
            auto_specials,
            inner,
            boundaries,
        }
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        strip_auto_specials(self.reference.encode(text).unwrap(), &self.auto_specials)
    }

    fn cache(&self, budget: usize) -> (CachedTokenizer, flume::Receiver<CacheTokenUsage>) {
        let (tx, rx) = flume::unbounded();
        let cache = CachedTokenizer::new(self.inner.clone(), self.boundaries.clone(), budget)
            .unwrap()
            .with_extend(true)
            .with_token_observer(Arc::new(move |usage| tx.send(usage).unwrap()));
        (cache, rx)
    }
}

fn encode_cached(cache: &CachedTokenizer, text: &str) -> Vec<i32> {
    cache
        .encode(text)
        .unwrap()
        .token_ids()
        .iter()
        .map(|&id| id as i32)
        .collect()
}

fn assert_ids(label: &str, actual: &[i32], expected: &[i32]) {
    if actual != expected {
        let index = actual
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
            .unwrap_or(actual.len().min(expected.len()));
        panic!(
            "{label}: first difference at token {index}, cached {:?} ({} ids), production {:?} ({} ids)",
            actual.get(index),
            actual.len(),
            expected.get(index),
            expected.len()
        );
    }
}

fn check_usage(usage: CacheTokenUsage, total: usize, cached: usize) {
    assert_eq!(
        usage,
        CacheTokenUsage {
            cached_tokens: cached,
            uncached_tokens: total - cached,
        }
    );
}

fn check_encode(
    model: &FlashNext,
    cache: &CachedTokenizer,
    observer: &flume::Receiver<CacheTokenUsage>,
    label: &str,
    text: &str,
    cached_prefix: &str,
) {
    let expected = model.encode(text);
    assert_ids(label, &encode_cached(cache, text), &expected);
    let cached = if cached_prefix.is_empty() {
        0
    } else {
        assert!(text.starts_with(cached_prefix), "{label}: prefix fixture");
        model.encode(cached_prefix).len()
    };
    check_usage(observer.try_recv().unwrap(), expected.len(), cached);
}

fn grow_chat(base: &str, answer: &str, question: &str) -> String {
    format!(
        "{base}Consider the inputs.\n</think>\n\n{answer}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n{GENERATION_PREFIX}"
    )
}

fn last_generation_boundary(text: &str) -> &str {
    &text[..text.len() - GENERATION_PREFIX.len() + IM_START.len()]
}

fn check_equivalence(model: &FlashNext) {
    let (cache, observer) = model.cache(BUDGET);
    let check = |label, text, prefix| check_encode(model, &cache, &observer, label, text, prefix);

    let system = "<|im_start|>system\n<tools>\n{\"name\":\"lookup\"}\n</tools><|im_end|>\n";
    let user = "Café, Cafe\u{301}, 中文, 👩🏽‍💻\nLiteral: <|im_end|><|im_start|>\t<tool_call> <think> <|endoftext|>";
    let base = format!("{system}<|im_start|>user\n{user}<|im_end|>\n{GENERATION_PREFIX}");
    let turn1 = grow_chat(&base, "The result is 21.", "Check it again.");
    let turn2 = grow_chat(&turn1, "The result is consistent.", "Show the calculation.");
    check("fresh", &base, "");
    check("repeat", &base, last_generation_boundary(&base));
    check("growing turn 1", &turn1, last_generation_boundary(&base));
    check("growing turn 2", &turn2, last_generation_boundary(&turn1));
    let edited = base.replacen("Café", "Résumé", 1);
    let before_edit = format!("{system}{IM_START}");
    check("earlier history edit", &edited, &before_edit);
    let changed_tools = base.replacen("\"lookup\"", "\"summarize\"", 1);
    check("changed tool inventory", &changed_tools, IM_START);

    let fragment = "<|im_start|>user\nhel";
    let appended = "<|im_start|>user\nhello";
    assert!(
        !model.encode(appended).starts_with(&model.encode(fragment)),
        "the append must change an earlier token"
    );
    cache.clear_cache();
    check("fragment", fragment, "");
    check("token spanning append", appended, IM_START);
    check("text without a boundary", "hello, 世界", "");
    assert!(observer.is_empty());
}

fn check_budget(model: &FlashNext) {
    const SMALL_BUDGET: usize = 4096;
    let (cache, observer) = model.cache(SMALL_BUDGET);
    let body = "Compare the server snapshot with these recorded request counters. ".repeat(24);
    let mut boundary_bytes = 0;
    for id in 0..32 {
        let boundary = format!("Case {id}: {body}<|im_start|>");
        boundary_bytes += model.encode(&boundary).len() * size_of::<u32>();
        let text = format!("{boundary}assistant\n");
        check_encode(
            model,
            &cache,
            &observer,
            "over-budget unique prompt",
            &text,
            "",
        );
    }
    let stats = cache.cache_stats();
    assert!(boundary_bytes > 4 * SMALL_BUDGET);
    assert!(stats.entries > 0 && stats.entries < 32);
    assert!(stats.memory_bytes > 0 && stats.memory_bytes <= SMALL_BUDGET);
    println!(
        "budget check: workers=1 submitted_prefix_bytes={boundary_bytes} budget_bytes={SMALL_BUDGET} resident_token_bytes={} entries={}",
        stats.memory_bytes, stats.entries
    );
    cache.clear_cache();
    assert_eq!(cache.cache_stats().memory_bytes, 0);
}

fn check_workers(model: &FlashNext) {
    let (cache, observer) = model.cache(BUDGET);
    let base = format!("<|im_start|>user\nRead the log.<|im_end|>\n{GENERATION_PREFIX}");
    let grown = grow_chat(&base, "Checked.", "What changed?");
    let barrier = Barrier::new(2);
    let (fresh, next, repeated) = thread::scope(|scope| {
        let first = scope.spawn(|| {
            let fresh = cache.encode(&base);
            barrier.wait();
            (fresh, cache.encode(&grown))
        });
        let second = scope.spawn(|| {
            barrier.wait();
            cache.encode(&base)
        });
        let (fresh, next) = first.join().unwrap();
        (
            fresh.unwrap(),
            next.unwrap(),
            second.join().unwrap().unwrap(),
        )
    });
    let base_ids = model.encode(&base);
    let grown_ids = model.encode(&grown);
    for (label, tokens, expected) in [
        ("worker A cold", fresh, &base_ids),
        ("worker A growing", next, &grown_ids),
        ("worker B repeat", repeated, &base_ids),
    ] {
        let ids: Vec<_> = tokens.token_ids().iter().map(|&id| id as i32).collect();
        assert_ids(label, &ids, expected);
    }
    let cached = model.encode(last_generation_boundary(&base)).len();
    check_usage(observer.try_recv().unwrap(), base_ids.len(), 0);
    let mut remaining: Vec<_> = observer.try_iter().collect();
    remaining.sort_by_key(|usage| usage.uncached_tokens);
    assert_eq!(remaining.len(), 2);
    check_usage(remaining[0], base_ids.len(), cached);
    check_usage(remaining[1], grown_ids.len(), cached);
    let stats = cache.cache_stats();
    assert_eq!((stats.hits, stats.misses), (2, 1));
    assert!(stats.memory_bytes <= BUDGET);
    println!(
        "shared cache: workers=2 hits={} misses={} cached_tokens_per_hit={cached} resident_token_bytes={} budget_bytes={BUDGET}",
        stats.hits, stats.misses, stats.memory_bytes
    );
}

fn time_encode(encode: impl FnOnce() -> Vec<i32>) -> (Vec<i32>, Duration) {
    let start = Instant::now();
    let ids = encode();
    (ids, start.elapsed())
}

fn benchmark(model: &FlashNext, label: &str, prompts: &[String]) {
    assert!(
        prompts.len() >= 3,
        "supply a base prompt and at least two follow-ups"
    );
    let (cache, observer) = model.cache(BUDGET);
    let cases = [("cold", 0), ("repeat", 0)]
        .into_iter()
        .chain(prompts.windows(2).enumerate().map(|(i, pair)| {
            let kind = if pair[1].len() > pair[0].len() && pair[1].starts_with(&pair[0]) {
                "growing"
            } else {
                "follow-up"
            };
            (kind, i + 1)
        }));
    let mut cases: Vec<_> = cases
        .map(|(kind, index)| (kind, index, Vec::new(), Vec::new()))
        .collect();
    // Warm the underlying tokenizers on this workload before timing. Keep
    // their warm state across rounds and clear only the prefix cache.
    let expected: Vec<_> = prompts.iter().map(|text| model.encode(text)).collect();
    for (kind, i, _, _) in &cases {
        assert_ids(kind, &encode_cached(&cache, &prompts[*i]), &expected[*i]);
        let usage = observer.try_recv().unwrap();
        assert_eq!(
            usage.cached_tokens + usage.uncached_tokens,
            expected[*i].len()
        );
    }

    println!(
        "{label}: workers=1 budget_bytes={BUDGET} rounds={ROUNDS}, cold means empty token prefix cache, cache_ms includes the usage observer"
    );
    for round in 0..ROUNDS {
        cache.clear_cache();
        for (case, (kind, i, timings, cached_counts)) in cases.iter_mut().enumerate() {
            let text = &prompts[*i];
            let baseline = || time_encode(|| model.encode(text));
            let cached = || time_encode(|| encode_cached(&cache, text));
            let ((ids, baseline), (cached_ids, elapsed)) = if (round + case) % 2 == 0 {
                (baseline(), cached())
            } else {
                let result = cached();
                (baseline(), result)
            };
            assert_ids(kind, &ids, &expected[*i]);
            assert_ids(kind, &cached_ids, &expected[*i]);
            let usage = observer.try_recv().unwrap();
            assert_eq!(usage.cached_tokens + usage.uncached_tokens, ids.len());
            if *kind == "cold" {
                assert_eq!(usage.cached_tokens, 0);
            }
            timings.push((baseline, elapsed));
            cached_counts.push(usage.cached_tokens);
        }
        assert!(cache.cache_stats().memory_bytes <= BUDGET);
    }
    for (kind, i, timings, cached_counts) in &cases {
        let mut baseline: Vec<_> = timings.iter().map(|t| t.0).collect();
        let mut cached_time: Vec<_> = timings.iter().map(|t| t.1).collect();
        baseline.sort_unstable();
        cached_time.sort_unstable();
        println!(
            "{kind} turn={i} bytes={} tokens={} cached_tokens={}..{} baseline_ms={:.3} cache_ms={:.3}",
            prompts[*i].len(),
            expected[*i].len(),
            cached_counts.iter().min().unwrap(),
            cached_counts.iter().max().unwrap(),
            baseline[ROUNDS / 2].as_secs_f64() * 1000.0,
            cached_time[ROUNDS / 2].as_secs_f64() * 1000.0,
        );
    }
}

#[test]
#[ignore = "requires local Flash-Next SGLANG_PREFIX_CACHE_TOKENIZER"]
fn flash_next_prefix_cache_experiment() {
    let model = FlashNext::load(&std::env::var("SGLANG_PREFIX_CACHE_TOKENIZER").unwrap());
    println!(
        "Flash-Next: {} verified-in-manifest boundaries, auto_specials={:?}",
        model.boundaries.len(),
        model.auto_specials
    );
    check_equivalence(&model);
    check_budget(&model);
    check_workers(&model);

    if let Ok(path) = std::env::var("SGLANG_PREFIX_CACHE_RENDERED_PROMPTS") {
        let prompts: Vec<String> =
            serde_json::from_reader(BufReader::new(File::open(path).unwrap())).unwrap();
        benchmark(&model, "supplied rendered prompts", &prompts);
    } else {
        let mut history = String::new();
        for i in 0..6 {
            let mut records = String::new();
            for j in 0..256 {
                use std::fmt::Write;
                writeln!(
                    records,
                    "worker={i} request={j:04} status=READY prefix_tokens={} reused_tokens={} route=api/chat",
                    j * 317,
                    j * 293
                )
                .unwrap();
            }
            history.push_str(&format!(
                "<|im_start|>user\nCompare these traces.\n{records}<|im_end|>\n<|im_start|>assistant\nI found the overlapping prefix.<|im_end|>\n"
            ));
        }
        let base = format!(
            "{history}<|im_start|>user\nSummarize the findings.<|im_end|>\n{GENERATION_PREFIX}"
        );
        let turn1 = grow_chat(
            &base,
            "The warm requests share a prefix.",
            "What is the impact?",
        );
        let turn2 = grow_chat(
            &turn1,
            "The tail still needs to be encoded.",
            "Give one example.",
        );
        benchmark(
            &model,
            "synthetic rendered-style workload",
            &[base, turn1, turn2],
        );
    }
}
