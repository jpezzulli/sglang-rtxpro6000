//! Shared multimodal request driver for the server (pure-Rust) pipeline.
//!
//! Owns the request control flow — parallel fan-out, layout application,
//! failure semantics — while every model decision lives behind
//! [`MmFamilyProcessor`] (see `pipeline.rs`). Families produce data; they
//! cannot alter orchestration.

use crate::cache::{ItemKey, MmPreprocessCache};
use crate::common::{self, fetch, par, token_layout};
use crate::pipeline::{DecodedMedia, MmFamilyProcessor, PositionOutput, ProcessedItem};

/// Per-request bounds: together with [`fetch::MAX_FETCH_BYTES`] they cap what
/// one request can make the pipeline buffer.
pub const MAX_ITEMS_PER_REQUEST: usize = 64;
pub const MAX_REQUEST_BYTES: u64 = 256 << 20;

/// One raw image source from the request.
#[derive(Debug)]
pub enum ImageSource {
    /// `data:`/base64/file/http — resolved by [`fetch::fetch_bytes`].
    String(String),
    /// Already-raw encoded image bytes.
    Bytes(Vec<u8>),
}

/// Typed multimodal request input. The server's message layer owns the wire
/// format and parses its payload into this before calling [`process`].
pub struct MmInput {
    pub text: Option<String>,
    pub input_ids: Option<Vec<i32>>,
    pub images: Vec<ImageSource>,
}

/// One processed media item at the request boundary.
pub struct OutputItem {
    pub feature: crate::pipeline::Tensor,
    pub aux: crate::pipeline::NamedTensors,
    /// [`common::content_hash_u64`] of the raw encoded source bytes — the same
    /// identity role as the Python path's `hash_feature`, but a different
    /// algorithm, so hashes are consistent within the server pipeline and
    /// never comparable across the two paths.
    pub hash: u64,
}

/// The per-request result parked for the scheduler drain.
pub struct Output {
    pub input_ids: Vec<i32>,
    /// In prompt order; `offsets[i]` is `items[i]`'s inclusive token range.
    pub items: Vec<OutputItem>,
    pub offsets: Vec<(u32, u32)>,
    pub positions: PositionOutput,
}

/// Resolve one image source to raw encoded bytes, borrowing when the request
/// already carries them.
fn resolve(source: &ImageSource) -> Result<std::borrow::Cow<'_, [u8]>, String> {
    match source {
        ImageSource::String(source) => Ok(fetch::fetch_bytes(source)?.into()),
        ImageSource::Bytes(bytes) => Ok(bytes.as_slice().into()),
    }
}

/// Run one request through the pipeline. Any `Err` rejects the request back
/// to the client — including inputs merely outside the pipeline's scope
/// (video/audio, precomputed features, undecodable images), since there is
/// no Python fallback path.
pub fn process(
    family: &dyn MmFamilyProcessor,
    input: MmInput,
    tokenize: impl FnOnce(&str) -> Result<Vec<i32>, String>,
) -> Result<Output, String> {
    process_cached(family, input, None, tokenize)
}

/// [`process`], additionally reusing per-item preprocessing outputs held in
/// `cache`.
///
/// The only difference is that a resident `(processor fingerprint, content
/// hash)` pair skips decode → resize → normalize → patchify. Everything
/// request-shaped — prompt expansion, per-item offsets, positions, item order,
/// content hashes — is computed exactly as it is uncached, and a family that
/// has not opted in to fingerprinting is never cached. So a warm cache is
/// unobservable in the result; see `cache.rs` for what the budget does and does
/// not bound.
/// A `None` (or zero-budget) cache is the uncached path.
pub fn process_cached(
    family: &dyn MmFamilyProcessor,
    input: MmInput,
    cache: Option<&MmPreprocessCache>,
    tokenize: impl FnOnce(&str) -> Result<Vec<i32>, String>,
) -> Result<Output, String> {
    process_cached_with_slots(family, input, cache, None, tokenize)
}

/// Chat can distinguish quoted placeholders from typed images. These positions
/// belong to this render only, so even a cache hit must use the current mask.
pub fn process_cached_with_slots(
    family: &dyn MmFamilyProcessor,
    input: MmInput,
    cache: Option<&MmPreprocessCache>,
    image_slots: Option<&[bool]>,
    tokenize: impl FnOnce(&str) -> Result<Vec<i32>, String>,
) -> Result<Output, String> {
    if input.images.is_empty() {
        return Err("multimodal request without image sources".into());
    }
    if input.images.len() > MAX_ITEMS_PER_REQUEST {
        return Err(format!(
            "multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items"
        ));
    }
    // Stage 1 (fetch) is blocking I/O and runs inline, sequentially — never on
    // the CPU pool, where a slow URL or file read would starve decode/resize
    // for other requests. Contract: callers on a fixed worker pool (the
    // server) must resolve I/O-backed string sources — URLs and file paths —
    // on their own I/O layer and pass `Bytes`.
    let mut fetched: Vec<std::borrow::Cow<'_, [u8]>> = Vec::with_capacity(input.images.len());
    let mut total: u64 = 0;
    for source in &input.images {
        let bytes = resolve(source)?;
        total += bytes.len() as u64;
        if total > MAX_REQUEST_BYTES {
            return Err(format!(
                "multimodal request exceeds {MAX_REQUEST_BYTES} total media bytes"
            ));
        }
        fetched.push(bytes);
    }
    // Only the per-item stage is reusable, and only for a family that reports
    // its settings. Resolved once per request, outside the item closure, so an
    // item can never be parked under a processor that did not produce it.
    let fingerprint = cache.and_then(|_| family.processor_fingerprint());
    let processed: Vec<(ProcessedItem, u64)> =
        par::try_map(&fetched, |bytes| -> Result<(ProcessedItem, u64), String> {
            // One digest per item: the full 32 bytes key the cache, the first 8
            // are the hash the request reports (unchanged by the cache).
            let digest = common::content_digest(bytes);
            let hash = common::hash_u64_of(&digest);
            let key = fingerprint.map(|processor| ItemKey {
                processor,
                content: digest,
            });
            if let (Some(cache), Some(key)) = (cache, key) {
                if let Some(item) = cache.get(key) {
                    return Ok((item, hash));
                }
            }
            // Inputs PIL accepts but decode_rgb refuses (e.g. 16-bit PNG)
            // error here and reject the request.
            let (rgb, height, width) = common::decode_rgb(bytes)?;
            let item = family.process_item(&DecodedMedia::Image { rgb, height, width })?;
            if let (Some(cache), Some(key)) = (cache, key) {
                // The cache keeps its own copy rather than an `Arc` handed to
                // the request, which is what lets a hit hand back a fresh
                // buffer: see `cache.rs`.
                cache.insert(key, &item);
            }
            Ok((item, hash))
        })?;

    let input_ids = match input.input_ids {
        Some(input_ids) if !input_ids.is_empty() => input_ids,
        _ => {
            let text = input
                .text
                .as_deref()
                .ok_or("multimodal request without text or input_ids")?;
            tokenize(text)?
        }
    };
    let geometries = processed
        .iter()
        .map(|(item, _)| item.geometry.clone())
        .collect::<Vec<_>>();
    let layout = family.layout(&input_ids, &geometries, image_slots)?;
    let expanded = token_layout::apply_layout(&input_ids, &layout, processed.len())?;
    let positions = family.positions(expanded.input_ids.len(), &expanded.offsets, &geometries)?;

    Ok(Output {
        input_ids: expanded.input_ids,
        items: processed
            .into_iter()
            .map(|(item, hash)| OutputItem {
                feature: item.feature,
                aux: item.aux,
                hash,
            })
            .collect(),
        offsets: expanded.offsets,
        positions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::pipeline_from_spec;

    const SPEC: &str = r#"{"family":"qwen_vl","image_token_id":1,"patch_size":2,
        "merge_size":2,"temporal_patch_size":2,"min_pixels":4,
        "max_pixels":1073741824,"image_mean":[0.0,0.0,0.0],"image_std":[1.0,1.0,1.0]}"#;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb([x as u8, y as u8, 7]));
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn processes_typed_image_request() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let input = MmInput {
            text: None,
            input_ids: Some(vec![7, 1, 8]),
            images: vec![ImageSource::Bytes(png(8, 8))],
        };
        let out = process(family.as_ref(), input, |_| Err("no tokenizer".into())).unwrap();
        // 8x8, factor 4 → grid [1, 4, 4] → 16 patches / merge² = 4 tokens.
        assert_eq!(out.input_ids, vec![7, 1, 1, 1, 1, 8]);
        assert_eq!(out.offsets, vec![(1, 4)]);
        let item = &out.items[0];
        assert_eq!(item.feature.shape, [16, 3 * 2 * 2 * 2]);
        assert_eq!(item.aux[0].0, "image_grid_thw");
        let crate::pipeline::PositionOutput::MRope { positions, .. } = &out.positions else {
            panic!("qwen emits mrope")
        };
        assert_eq!(positions.len(), 3 * out.input_ids.len());
    }

    #[test]
    fn cached_image_moves_between_identical_quoted_markers() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let cache = MmPreprocessCache::new(1 << 20);
        for (slots, span) in [([false, true], (5, 8)), ([true, false], (1, 4))] {
            let out = process_cached_with_slots(
                family.as_ref(),
                MmInput {
                    text: None,
                    input_ids: Some(vec![7, 1, 8, 9, 7, 1, 8]),
                    images: vec![ImageSource::Bytes(png(8, 8))],
                },
                Some(&cache),
                Some(&slots),
                |_| unreachable!(),
            )
            .unwrap();
            assert_eq!(out.offsets, [span]);
            let literal = if slots[0] { 7 } else { 0 };
            assert_eq!(&out.input_ids[literal..literal + 3], &[7, 1, 8]);
        }
    }

    /// String sources — HTTP URL, `file://`, and bare path — all resolve to
    /// the same bytes and flow through the full pipeline.
    #[test]
    fn fetches_url_and_file_sources() {
        let png = png(8, 8);
        let dir = std::env::temp_dir().join(format!("sglang-mm-driver-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("img.png");
        std::fs::write(&path, &png).unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body = png.clone();
        let server = std::thread::spawn(move || {
            use std::io::{BufRead, Write};
            let (stream, _) = listener.accept().unwrap();
            let mut reader = std::io::BufReader::new(stream);
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap() > 2 {
                line.clear(); // headers until the blank line
            }
            let mut stream = reader.into_inner();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .unwrap();
            stream.write_all(&body).unwrap();
        });

        let family = pipeline_from_spec(SPEC).unwrap();
        let input = MmInput {
            text: None,
            input_ids: Some(vec![7, 1, 1, 1, 8]),
            images: vec![
                ImageSource::String(format!("http://{addr}/img.png")),
                ImageSource::String(format!("file://{}", path.display())),
                ImageSource::String(path.display().to_string()),
            ],
        };
        let out = process(family.as_ref(), input, |_| unreachable!()).unwrap();
        server.join().unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(out.items.len(), 3);
        // Identical source bytes → identical content hashes.
        assert_eq!(out.items[0].hash, out.items[1].hash);
        assert_eq!(out.items[1].hash, out.items[2].hash);
        assert_eq!(out.input_ids.len(), 5 + 3 * 3); // each placeholder → 4 tokens
    }

    #[test]
    fn per_request_caps_enforced() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let too_many = MmInput {
            text: None,
            input_ids: Some(vec![1]),
            images: (0..=MAX_ITEMS_PER_REQUEST)
                .map(|_| ImageSource::Bytes(vec![]))
                .collect(),
        };
        let err = process(family.as_ref(), too_many, |_| unreachable!())
            .err()
            .unwrap();
        assert!(err.contains("media items"), "{err}");

        let chunk = (MAX_REQUEST_BYTES / 2 + 1) as usize;
        let too_big = MmInput {
            text: None,
            input_ids: Some(vec![1, 1]),
            images: vec![
                ImageSource::Bytes(vec![0; chunk]),
                ImageSource::Bytes(vec![0; chunk]),
            ],
        };
        let err = process(family.as_ref(), too_big, |_| unreachable!())
            .err()
            .unwrap();
        assert!(err.contains("total media bytes"), "{err}");
    }

    #[test]
    fn image_free_and_mismatched_requests_rejected() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let no_images = MmInput {
            text: None,
            input_ids: Some(vec![7, 1]),
            images: vec![],
        };
        let err = process(family.as_ref(), no_images, |_| unreachable!())
            .err()
            .unwrap();
        assert!(err.contains("image sources"));
        let no_placeholder = MmInput {
            text: None,
            input_ids: Some(vec![7, 8]),
            images: vec![ImageSource::Bytes(png(8, 8))],
        };
        let err = process(family.as_ref(), no_placeholder, |_| unreachable!())
            .err()
            .unwrap();
        assert!(err.contains("placeholder"));
    }

    // --- cached vs uncached (CPU-only) ---

    /// Same geometry as `SPEC` but the real Qwen normalization, so the two
    /// families differ only in the values their features carry.
    const SPEC_NORMALIZED: &str = r#"{"family":"qwen_vl","image_token_id":1,"patch_size":2,
        "merge_size":2,"temporal_patch_size":2,"min_pixels":4,
        "max_pixels":1073741824,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#;

    /// `png` with every red channel bumped: differs from `png(w, h)` in pixel
    /// content only — same size, same grid, same feature shape.
    fn png_shifted(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([(x as u8).wrapping_add(1), y as u8, 7])
        });
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    /// One leading text token, then one placeholder per image.
    fn prompt(items: usize) -> Vec<i32> {
        let mut ids = vec![7; items + 1];
        ids[1..].fill(1);
        ids
    }

    /// Everything a caller can observe about an `Output`, flattened so a cached
    /// and an uncached run compare in one assert: feature tensors and shapes,
    /// aux grids, expanded tokens, per-item offsets, positions.
    #[derive(Debug, PartialEq)]
    struct Observation {
        input_ids: Vec<i32>,
        offsets: Vec<(u32, u32)>,
        hashes: Vec<u64>,
        shapes: Vec<Vec<usize>>,
        features: Vec<Vec<f32>>,
        grids: Vec<Vec<i64>>,
        positions: Vec<i64>,
        position_delta: i64,
    }

    fn observe(output: &Output) -> Observation {
        use crate::pipeline::{PositionOutput, TensorData};
        let (positions, position_delta) = match &output.positions {
            PositionOutput::MRope { positions, delta } => (positions.clone(), *delta),
            PositionOutput::Rope1D => (Vec::new(), -1),
        };
        let floats = |tensor: &crate::pipeline::Tensor| match &tensor.data {
            TensorData::F32(data) => data.clone(),
            TensorData::I64(_) => panic!("qwen features are f32"),
        };
        Observation {
            input_ids: output.input_ids.clone(),
            offsets: output.offsets.clone(),
            hashes: output.items.iter().map(|item| item.hash).collect(),
            shapes: output
                .items
                .iter()
                .map(|item| item.feature.shape.clone())
                .collect(),
            features: output
                .items
                .iter()
                .map(|item| floats(&item.feature))
                .collect(),
            grids: output
                .items
                .iter()
                .map(|item| {
                    item.aux
                        .iter()
                        .map(|(_, tensor)| match &tensor.data {
                            TensorData::I64(data) => data.clone(),
                            TensorData::F32(_) => panic!("qwen grids are i64"),
                        })
                        .collect::<Vec<_>>()
                        .concat()
                })
                .collect(),
            positions,
            position_delta,
        }
    }

    /// One request, cached or not (`cache: None` is `driver::process`), reduced
    /// to what a caller can observe.
    fn run(
        family: &dyn MmFamilyProcessor,
        ids: &[i32],
        images: &[&[u8]],
        cache: Option<&MmPreprocessCache>,
    ) -> Observation {
        let input = MmInput {
            text: None,
            input_ids: Some(ids.to_vec()),
            images: images
                .iter()
                .map(|bytes| ImageSource::Bytes(bytes.to_vec()))
                .collect(),
        };
        observe(
            &process_cached(family, input, cache, |_| unreachable!())
                .expect("request should succeed"),
        )
    }

    /// The claim the whole cache rests on: for fresh, identical, changed and
    /// reordered images, a warm cache changes what the request cost and nothing
    /// else.
    #[test]
    fn reuse_changes_cost_and_not_results() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let (a, b, c) = (png(8, 8), png(12, 8), png(8, 12));
        let abc: [&[u8]; 3] = [&a, &b, &c];
        let cba: [&[u8]; 3] = [&c, &b, &a];
        let cache = MmPreprocessCache::new(1 << 20);

        // `process` — the path every existing caller uses — is the reference.
        let reference = observe(
            &process(
                family.as_ref(),
                MmInput {
                    text: None,
                    input_ids: Some(prompt(3)),
                    images: vec![
                        ImageSource::Bytes(a.clone()),
                        ImageSource::Bytes(b.clone()),
                        ImageSource::Bytes(c.clone()),
                    ],
                },
                |_| unreachable!(),
            )
            .unwrap(),
        );
        assert!(reference.features.iter().all(|feature| !feature.is_empty()));
        assert_eq!(
            reference.shapes,
            vec![vec![16, 24], vec![24, 24], vec![24, 24]]
        );

        // Cold: nothing resident, so every item is computed and then parked.
        assert_eq!(run(&*family, &prompt(3), &abc, Some(&cache)), reference);
        assert_eq!(cache.len(), 3);
        let retained = cache.retained_bytes();

        // Warm: every item hits, so nothing new is computed or charged.
        assert_eq!(run(&*family, &prompt(3), &abc, Some(&cache)), reference);
        assert_eq!((cache.len(), cache.retained_bytes()), (3, retained));

        // Reordered: the same three items hit in a different order, and each
        // item's tensors come from its own bytes, not from the slot it landed in.
        let reversed = run(&*family, &prompt(3), &cba, None);
        let cached_reversed = run(&*family, &prompt(3), &cba, Some(&cache));
        assert_eq!(cached_reversed, reversed);
        let mut reversed_features = reference.features.clone();
        reversed_features.reverse();
        assert_eq!(cached_reversed.features, reversed_features);
        assert_eq!(cache.len(), 3, "a reorder must not recompute anything");

        // Changed content: same size and geometry, different pixels.
        let shifted = png_shifted(8, 8);
        let changed = run(&*family, &prompt(1), &[&shifted], None);
        assert_eq!(
            run(&*family, &prompt(1), &[&shifted], Some(&cache)),
            changed
        );
        assert_eq!(cache.len(), 4, "changed bytes must miss");
        assert_ne!(changed.features[0], reference.features[0]);
        assert_eq!(changed.shapes, reference.shapes[..1]);
    }

    /// Identity is (image content, processor settings): never the prompt, and
    /// never one family being served another family's feature layout.
    #[test]
    fn identity_ignores_prompt_and_is_per_processor() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let normalized = pipeline_from_spec(SPEC_NORMALIZED).unwrap();
        let cache = MmPreprocessCache::new(1 << 20);
        let image = png(8, 8);

        let first = run(&*family, &[7, 1], &[&image], Some(&cache));
        let retained = cache.retained_bytes();
        let second = run(&*family, &[7, 8, 9, 1, 8], &[&image], Some(&cache));
        assert_eq!(first.features, second.features, "prompt is not identity");
        assert_eq!(
            (cache.len(), cache.retained_bytes()),
            (1, retained),
            "the second request must hit"
        );
        assert_ne!(first.offsets, second.offsets, "layout stays per request");

        // Same bytes, different processor: a miss, and the right tensors.
        let uncached_other = run(&*normalized, &[7, 1], &[&image], None);
        let cached_other = run(&*normalized, &[7, 1], &[&image], Some(&cache));
        assert_eq!(cached_other, uncached_other);
        assert_eq!(cache.len(), 2, "a processor change must miss, not reuse");
        assert_ne!(cached_other.features, first.features);
    }

    /// Past the budget the oldest entries go; a request needing one back
    /// recomputes it, and nothing else about the answer changes.
    #[test]
    fn eviction_at_the_byte_budget_stays_correct() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let images = [png(8, 8), png(12, 8), png(8, 12), png(16, 8)];
        let views: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
        let reference = run(&*family, &prompt(4), &views, None);

        // Budget taken from the cache's own accounting: twice one image, and
        // these four are not all the same size, so it binds hard.
        let probe = MmPreprocessCache::new(1 << 20);
        run(&*family, &prompt(1), &[views[0]], Some(&probe));
        let cache = MmPreprocessCache::new(probe.retained_bytes() * 2);

        assert_eq!(run(&*family, &prompt(4), &views, Some(&cache)), reference);
        assert!(
            cache.retained_bytes() <= cache.budget_bytes(),
            "{} retained over a budget of {}",
            cache.retained_bytes(),
            cache.budget_bytes()
        );
        assert!(
            cache.len() < images.len(),
            "the budget must actually evict, kept {} of {}",
            cache.len(),
            images.len()
        );

        // The evicted pair comes back bit-identical, from recomputation.
        assert_eq!(
            run(&*family, &prompt(2), &views[..2], Some(&cache)),
            run(&*family, &prompt(2), &views[..2], None)
        );
    }

    /// The worker pool shares one cache, so the byte bound is per pool and the
    /// entries cross threads. Every worker gets the reference result however
    /// many other workers are filling the same cache.
    #[test]
    fn concurrent_requests_reuse_one_cache() {
        let family: std::sync::Arc<dyn MmFamilyProcessor> =
            std::sync::Arc::from(pipeline_from_spec(SPEC).unwrap());
        let cache = std::sync::Arc::new(MmPreprocessCache::new(1 << 20));
        let (a, b) = (png(8, 8), png(12, 8));
        let (ab, ba): ([&[u8]; 2], [&[u8]; 2]) = ([&a, &b], [&b, &a]);
        let forward = run(&*family, &prompt(2), &ab, None);
        let backward = run(&*family, &prompt(2), &ba, None);
        let (forward, backward) = (&forward, &backward);

        std::thread::scope(|scope| {
            for thread in 0..4u8 {
                let (family, cache) = (family.clone(), cache.clone());
                scope.spawn(move || {
                    for _ in 0..50 {
                        // Alternate item order, so reuse crosses threads in both
                        // directions instead of always hitting the same slot.
                        let (want, order) = if thread % 2 == 0 {
                            (forward, ab)
                        } else {
                            (backward, ba)
                        };
                        assert_eq!(run(&*family, &prompt(2), &order, Some(&cache)), *want);
                    }
                });
            }
        });
        assert_eq!(cache.len(), 2, "two images, two entries");
        assert!(cache.retained_bytes() <= cache.budget_bytes());
    }

    /// The request-visible hash is untouched by the cache — it is still
    /// `common::content_hash_u64` of the bytes, i.e. the first 8 digest bytes —
    /// while the cache itself keys on all 32, so a 64-bit collision cannot serve
    /// the wrong image.
    #[test]
    fn cache_identity_is_the_full_digest_and_the_reported_hash_is_not() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let cache = MmPreprocessCache::new(1 << 20);
        let image = png(8, 8);
        let processor = family.processor_fingerprint().unwrap();

        let out = run(&*family, &[7, 1], &[&image], Some(&cache));
        let digest = common::content_digest(&image);
        assert_eq!(
            out.hashes,
            vec![common::content_hash_u64(&image)],
            "cached path must report the same hash as the uncached one"
        );
        assert_eq!(
            run(&*family, &[7, 1], &[&image], None).hashes,
            out.hashes,
            "and that hash must not depend on the cache being there"
        );
        assert!(
            cache
                .get(ItemKey {
                    processor,
                    content: digest
                })
                .is_some()
        );

        // Same first 8 bytes — so the same 64-bit identity a truncated key
        // would have used — but a different image: a miss, never a wrong tensor.
        let mut colliding = digest;
        colliding[31] ^= 0xff;
        assert_eq!(common::hash_u64_of(&colliding), out.hashes[0]);
        assert!(
            cache
                .get(ItemKey {
                    processor,
                    content: colliding,
                })
                .is_none(),
            "identity is the whole digest, not the hash a request reports"
        );
        assert_eq!(cache.len(), 1, "the near-collision retained nothing");
    }

    /// A family that does not report its settings is never cached, so opting in
    /// to reuse can only ever be deliberate.
    #[test]
    fn family_without_a_fingerprint_is_never_cached() {
        struct OneTokenPerImage;

        impl MmFamilyProcessor for OneTokenPerImage {
            fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem, String> {
                let DecodedMedia::Image { height, width, .. } = media;
                Ok(ProcessedItem {
                    feature: crate::pipeline::Tensor {
                        shape: vec![1],
                        data: crate::pipeline::TensorData::F32(vec![(height + width) as f32]),
                    },
                    aux: vec![],
                    geometry: crate::pipeline::Geometry::Grid([1, *height as u32, *width as u32]),
                })
            }

            fn layout(
                &self,
                input_ids: &[i32],
                items: &[crate::pipeline::Geometry],
                image_slots: Option<&[bool]>,
            ) -> Result<crate::pipeline::TokenLayout, String> {
                token_layout::layout_by_placeholder(
                    input_ids,
                    1,
                    &vec![1; items.len()],
                    image_slots,
                )
            }
        }

        let cache = MmPreprocessCache::new(1 << 20);
        let image = png(8, 8);
        let first = run(&OneTokenPerImage, &[7, 1], &[&image], Some(&cache));
        let second = run(&OneTokenPerImage, &[7, 1], &[&image], Some(&cache));
        assert_eq!(first, second);
        assert!(cache.is_empty(), "no fingerprint, no retention");
    }
}
