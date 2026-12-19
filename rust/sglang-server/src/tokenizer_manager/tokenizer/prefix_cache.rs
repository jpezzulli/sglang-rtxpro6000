//! Bounded prefix reuse of template-rendered prompt token ids (production path).
//!
//! The measured prototype in `prefix_cache_test.rs` proved, on the local
//! Flash-Next tokenizer, that `CachedTokenizer` reproduces the plain
//! encode-then-strip ids exactly — including growing conversations, earlier-history
//! edits, literal control tokens and tool history — while splitting only at
//! special-token boundaries. This module ships that configuration on the encode
//! pool: one shared cache (and one token-vector budget) per server, consulted
//! only for template-rendered prompts (the `skip_special_tokens` branch of the
//! pool — OpenAI Chat, stateless Responses, Anthropic Messages). Raw prompts,
//! stop-string measurement, multimodal prompt encoding and Anthropic
//! `count_tokens` keep using the plain reference encode unchanged.
//!
//! Independent of the GPU KV prefix tree; costs CPU RAM only.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use dynamo_tokenizers::traits::Encoder;
use dynamo_tokenizers::{
    CachedTokenizer, TokenizerOptions, create_tokenizer_from_file_with_options,
};
use serde::Deserialize;

use super::{DynamoTokenizer, TextTokenizer, resolve_model_file};
use crate::message::types::TokenIds;
use crate::utils::error::Error;

/// Private developer opt-in, read once at startup; anything but exactly "1" (or
/// absent) keeps the pool exactly as before.
pub const TOKEN_REUSE_ENV: &str = "SGLANG_PENNY_RUST_TOKEN_REUSE";

/// Token-vector retention target for the shared L1 cache: the moka weigher
/// charges exactly `size_of::<u32>() * tokens` per entry and evicts toward this
/// weighted resident size. It bounds cached token vectors, not total CPU RAM.
const TOKEN_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Marker-dense guard: a cold miss copies the cumulative token vector at EVERY
/// boundary, so a rendered prompt with more than this many boundary occurrences
/// (a pasted conversation) bypasses the cache and takes the plain encode+strip
/// path instead of tying up a worker and polluting the shared entries.
const MAX_CACHE_BOUNDARIES: usize = 1024;

/// The template's turn markers must be among the cache boundaries — they are
/// the split points a multi-turn conversation actually hits.
const REQUIRED_BOUNDARIES: [&str; 2] = ["\u{3c}|im_start|\u{3e}", "\u{3c}|im_end|\u{3e}"];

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

/// The sibling-config fields that dynamo-tokenizers' special-token merge
/// (`hf.rs::merge_special_tokens_from_config`) can promote onto the loaded
/// tokenizer: `added_tokens_decoder` entries with `special: true` and a
/// non-empty `content`.
fn config_promotes_unregistered(config_file: &Path, tokens: &[AddedToken]) -> bool {
    // The merge swallows a missing or unparsable config, so it promotes
    // nothing and this declines nothing either.
    let Ok(raw) = std::fs::read_to_string(config_file) else {
        return false;
    };
    let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let Some(decoder) = cfg.get("added_tokens_decoder").and_then(|v| v.as_object()) else {
        return false;
    };
    decoder.values().any(|spec| {
        spec.as_object().is_some_and(|o| {
            o.get("special").and_then(|v| v.as_bool()) == Some(true)
                && o.get("content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|content| {
                        !content.is_empty()
                            && !tokens.iter().any(|t| t.special && t.content == content)
                        // ^ not registered as special in the manifest: a
                        // config-only special that changes the known vocabulary.
                    })
        })
    })
}

/// Count real delimiter-literal occurrences (no temporary allocation):
/// positions of ASCII 60 that begin an admitted boundary. All admitted
/// boundaries start with ASCII 60 (validated once at startup), and admitted
/// boundaries cannot nest (validated too), so at most one can match per
/// position. Exits as soon as the dense guard is passed.
fn boundary_count(text: &str, boundaries: &[String]) -> usize {
    let mut hits = 0;
    for (pos, _) in text.match_indices('\u{3c}') {
        if boundaries.iter().any(|b| text[pos..].starts_with(b)) {
            hits += 1;
            if hits > MAX_CACHE_BOUNDARIES {
                return hits;
            }
        }
    }
    hits
}

/// [`TextTokenizer`] for the encode pool that answers rendered prompts from a
/// bounded token prefix cache while every other encode goes to the plain
/// reference encoder.
pub struct PrefixReuse {
    reference: DynamoTokenizer,
    cache: CachedTokenizer,
    /// Admitted boundary literals, kept for the per-prompt dense guard.
    boundaries: Vec<String>,
}

impl PrefixReuse {
    /// Validates the prerequisites once (on a maintained local Flash-Next
    /// `tokenizer.json`) and builds the shared cache. `Err` explains why the
    /// opt-in cannot apply to this tokenizer; the pool then stays plain.
    pub fn new(
        reference: DynamoTokenizer,
        tokenizer_json: &str,
        observer: Option<dynamo_tokenizers::CacheTokenUsageFn>,
    ) -> Result<Self, String> {
        let manifest: TokenizerJson = serde_json::from_reader(BufReader::new(
            File::open(tokenizer_json)
                .map_err(|e| format!("token reuse off ({tokenizer_json}): {e}"))?,
        ))
        .map_err(|e| format!("token reuse off ({tokenizer_json}): {e}"))?;
        let tokens = manifest.added_tokens;
        // Measured safe-boundary rule (prototype): split only at added tokens that
        // are special, never normalized, and cannot glue to neighboring text —
        // `single_word`/`lstrip`/`rstrip` tokens can absorb adjacent content, so a
        // prefix split after them is not tokenization-stable.
        let boundaries: Vec<String> = tokens
            .iter()
            .filter(|t| t.special && !t.normalized && !t.single_word && !t.lstrip && !t.rstrip)
            .map(|t| t.content.clone())
            .collect();
        for marker in REQUIRED_BOUNDARIES {
            if !boundaries.iter().any(|b| b == marker) {
                return Err(format!(
                    "token reuse off ({tokenizer_json}): {marker} is not a safe special boundary"
                ));
            }
        }
        // Specific to the maintained tokenizer: the dense guard scans ASCII-60
        // positions only, so every admitted boundary must start with that byte
        // (the known Flash-Next marker form).
        if !boundaries.iter().all(|b| b.starts_with('\u{3c}')) {
            return Err(format!(
                "token reuse off ({tokenizer_json}): an admitted boundary is not marker-shaped"
            ));
        }
        // No overlaps: a boundary inside a longer added token would split inside
        // that token, breaking the segment-concatenation invariant.
        let contents: Vec<&str> = tokens.iter().map(|t| t.content.as_str()).collect();
        if boundaries.iter().any(|b| {
            contents
                .iter()
                .any(|c| *c != b.as_str() && c.contains(b.as_str()))
        }) {
            return Err(format!(
                "token reuse off ({tokenizer_json}): an admitted boundary is embedded in another added token"
            ));
        }
        // A config-only special (the shape above) is atomic to the inner
        // tokenizer yet absent from the admitted-boundary analysis, so it
        // changes the known vocabulary: decline. Non-special entries are
        // never promoted and must not trip this.
        if let Some(dir) = Path::new(tokenizer_json).parent()
            && config_promotes_unregistered(&dir.join("tokenizer_config.json"), &tokens)
        {
            return Err(format!(
                "token reuse off ({tokenizer_json}): a config-only special changes the known vocabulary"
            ));
        }
        // The cache needs an `add_special_tokens=false` view of the same file:
        // `CachedTokenizer` rejects a post-processor (it would double the auto
        // prefix on the hit path), and its ids are exactly what the pool's
        // encode-then-strip produces for a rendered prompt.
        let inner = create_tokenizer_from_file_with_options(
            tokenizer_json,
            TokenizerOptions {
                add_special_tokens: false,
            },
        )
        .map_err(|e| format!("token reuse off ({tokenizer_json}): {e}"))?;
        let mut cache = CachedTokenizer::new(inner, boundaries.clone(), TOKEN_BUDGET_BYTES)
            .map_err(|e| format!("token reuse off ({tokenizer_json}): {e}"))?
            // Cache the fresh suffix at its deepest boundary on a partial hit, so
            // each turn of a growing conversation hits deeper than the last.
            .with_extend(true);
        if let Some(observer) = observer {
            cache = cache.with_token_observer(observer);
        }
        Ok(Self {
            reference,
            cache,
            boundaries,
        })
    }
}

impl TextTokenizer for PrefixReuse {
    /// Raw prompts, stop strings and token counts stay on the plain encoder:
    /// the cache is only for rendered prompts.
    fn encode(&self, text: &str) -> Result<TokenIds, Error> {
        self.reference.encode(text)
    }

    /// Cache-backed equivalent of encode + strip. An empty prompt keeps the
    /// plain encoder's 400 (the cache itself would answer `Ok(vec![])`), and a
    /// marker-dense prompt bypasses the cache (no population, no pollution —
    /// the worker takes the exact encode+strip path).
    fn encode_rendered(&self, text: &str) -> Option<Result<TokenIds, Error>> {
        if text.is_empty() {
            return Some(Err(Error::Validation("prompt cannot be empty".into())));
        }
        if boundary_count(text, &self.boundaries) > MAX_CACHE_BOUNDARIES {
            return None;
        }
        Some(
            self.cache
                .encode(text)
                .map(|encoding| encoding.token_ids().iter().map(|&id| id as i32).collect())
                .map_err(|e| Error::Tokenize(e.to_string())),
        )
    }

    /// The reference's auto-prepended specials: the pool strips this prefix on
    /// the bypass path, and the trait's empty default would leak one extra
    /// leading BOS into every marker-dense rendered prompt.
    fn auto_specials(&self) -> Vec<i32> {
        self.reference.auto_specials()
    }
}

/// Choose the encode backend shared by the pool: the opt-in prefix-reuse
/// backend when `SGLANG_PENNY_RUST_TOKEN_REUSE=1` and the local tokenizer
/// satisfies the prerequisites, otherwise exactly the plain reference.
pub fn text_backend(
    tokenizer: &dynamo_tokenizers::Tokenizer,
    tokenizer_path: Option<&str>,
    revision: Option<&str>,
) -> Arc<dyn TextTokenizer> {
    let enabled = std::env::var(TOKEN_REUSE_ENV).is_ok_and(|v| v == "1");
    build(tokenizer, tokenizer_path, revision, enabled, None)
}

/// `text_backend` with the opt-in decision and the (production-empty) usage
/// observer injected, so the ignored integration test can drive the real
/// construction with per-encode evidence.
pub(crate) fn build(
    tokenizer: &dynamo_tokenizers::Tokenizer,
    tokenizer_path: Option<&str>,
    revision: Option<&str>,
    enabled: bool,
    observer: Option<dynamo_tokenizers::CacheTokenUsageFn>,
) -> Arc<dyn TextTokenizer> {
    let plain = || -> Arc<dyn TextTokenizer> { Arc::new(DynamoTokenizer::new(tokenizer.clone())) };
    if !enabled {
        return plain();
    }
    // Same resolution as `load_tokenizer`: dir, file sibling, or offline hub cache.
    let Some(file) =
        tokenizer_path.and_then(|path| resolve_model_file(path, revision, "tokenizer.json"))
    else {
        tracing::warn!("token reuse opt-in ignored: no local tokenizer.json");
        return plain();
    };
    match PrefixReuse::new(DynamoTokenizer::new(tokenizer.clone()), &file, observer) {
        Ok(reuse) => {
            tracing::info!(
                budget_bytes = TOKEN_BUDGET_BYTES,
                "rendered-prompt token reuse enabled"
            );
            Arc::new(reuse)
        }
        Err(reason) => {
            tracing::warn!("{reason}");
            plain()
        }
    }
}

#[cfg(test)]
mod config_tests {
    use super::{AddedToken, config_promotes_unregistered};

    fn token(content: &str, special: bool) -> AddedToken {
        AddedToken {
            content: content.into(),
            special,
            normalized: false,
            single_word: false,
            lstrip: false,
            rstrip: false,
        }
    }

    #[test]
    fn config_special_merge_matches_the_dependency() {
        let dir = std::env::temp_dir().join(format!("sglang-reuse-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tokenizer_config.json");
        let registered = vec![
            token("\u{3c}|im_start|\u{3e}", true),
            token("\u{3c}|im_end|\u{3e}", true),
        ];

        // Realistic fields (content/special, no legacy token key): registered
        // specials, non-special adds, missing/empty content and a non-object
        // entry all follow the merge — no decline.
        std::fs::write(
            &file,
            r#"{"added_tokens_decoder":{
                "0":{"id":0,"content":"\u003c|im_start|\u003e","special":true},
                "1":{"id":1,"content":"\u003c|im_end|\u003e","special":true},
                "2":{"id":2,"content":"\u003cordinary_add\u003e","special":false},
                "3":{"id":3,"special":true},
                "4":{"id":4,"content":"","special":true},
                "5":[]}}"#,
        )
        .unwrap();
        assert!(
            !config_promotes_unregistered(&file, &registered),
            "ordinary entries must not trip the check"
        );

        // The defect this check exists for: a config-only special.
        std::fs::write(
            &file,
            r#"{"added_tokens_decoder":{"7":{"id":7,"content":"\u003cextra_control|\u003e","special":true}}}"#,
        )
        .unwrap();
        assert!(
            config_promotes_unregistered(&file, &registered),
            "a config-only special must be caught"
        );

        // A missing config promotes nothing, exactly like the merge.
        std::fs::remove_file(&file).unwrap();
        assert!(!config_promotes_unregistered(&file, &registered));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
