//! Byte-bounded reuse of per-image CPU preprocessing outputs.
//!
//! The cacheable slice of [`crate::driver::process`] is exactly its per-item
//! stage: decode → `smart_resize` → resize → normalize → patchify depends on
//! nothing but one image's encoded bytes and the processor's own settings.
//! Prompt expansion, per-item offsets and M-RoPE positions depend on the
//! request and are recomputed on every one, cached or not.
//!
//! * **Identity** is [`ItemKey`]: the family's processor fingerprint plus the
//!   full BLAKE3 digest of the raw encoded bytes — never a caller-supplied hash
//!   (those are request metadata, overlaid on the drain afterwards by
//!   `sglang-server`) and never a URL or a file path. The digest is the whole
//!   32 bytes, not the 64-bit hash a request reports, because a collision here
//!   serves the wrong pixels while a miss only costs CPU. Because it digests the
//!   *encoded* bytes, the same picture re-encoded under different settings is a
//!   miss rather than a collision.
//! * **Accounting** charges each resident entry its feature and aux buffer
//!   bytes plus a flat per-entry overhead, once, however many in-flight
//!   requests reference that key. Copies the cache makes on the way out are not
//!   charged: [`Output`](crate::driver::Output) owns its tensors, so a hit costs
//!   one memcpy and a miss one clone into the cache, and `qwen_vl::pack_drain`
//!   still concatenates a request's items as it always did. The budget bounds
//!   *retained* buffers, not peak request memory.
//! * **Locking**: the mutex covers a refcount bump and the LRU touch, never a
//!   tensor copy, so a 20 MB hit cannot serialize the worker pool. The copy
//!   happens after the guard is dropped, from a handle the caller owns.
//!
//! Opt-in per family ([`MmFamilyProcessor::processor_fingerprint`]) and per
//! caller ([`crate::driver::process_cached`]); nothing here is on by default.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::pipeline::{ProcessedItem, Tensor, TensorData};

/// Cache identity of one preprocessed item: the processor that produced it and
/// the exact bytes it was produced from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ItemKey {
    /// `MmFamilyProcessor::processor_fingerprint` of the processor settings.
    pub processor: u64,
    /// `common::content_digest` of the raw encoded image bytes.
    pub content: [u8; 32],
}

/// Flat charge per resident entry: map node, key, LRU slot, allocator slack.
/// Approximate by design — a real feature buffer is megabytes, and the point is
/// a bound, not an exact RSS figure.
const ENTRY_OVERHEAD: usize = 128;

fn tensor_bytes(tensor: &Tensor) -> usize {
    match &tensor.data {
        TensorData::F32(data) => data.len() * 4,
        TensorData::I64(data) => data.len() * 8,
    }
}

fn entry_bytes(item: &ProcessedItem) -> usize {
    ENTRY_OVERHEAD
        + tensor_bytes(&item.feature)
        + item
            .aux
            .iter()
            .map(|(_, tensor)| tensor_bytes(tensor))
            .sum::<usize>()
}

/// A resident item, behind an `Arc` so [`get`](MmPreprocessCache::get) can hand
/// out a handle under the lock and copy out of it after releasing the lock —
/// including after the entry itself has been evicted.
struct Entry {
    item: Arc<ProcessedItem>,
    bytes: usize,
}

#[derive(Default)]
struct State {
    entries: HashMap<ItemKey, Entry>,
    /// Oldest-first eviction order. Kept exactly in sync with `entries` (both
    /// `get` and `insert` re-insert the key at the back), so its length is
    /// bounded by the byte budget rather than by the number of requests served.
    order: VecDeque<ItemKey>,
    retained: usize,
}

/// Byte-bounded LRU of [`ProcessedItem`]s, shared by one MM worker pool.
///
/// A single mutex, held only for hash-map operations and a refcount bump —
/// never across a copy, a decode or a patchify.
pub struct MmPreprocessCache {
    budget: usize,
    state: Mutex<State>,
}

impl MmPreprocessCache {
    /// `budget_bytes` bounds the retained outputs of the whole cache, so one
    /// instance shared by a worker pool bounds the pool. `0` is inert: no
    /// insert ever happens, so the cached call path degenerates to the uncached
    /// one.
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget: budget_bytes,
            state: Mutex::new(State::default()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.budget > 0
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    /// A private copy of a resident item's tensors, or `None` on a miss. The
    /// copy is made after the lock is dropped, and the caller never aliases
    /// cache-owned memory, so an entry can be evicted (or the whole cache
    /// dropped) while a request still holds its features — the sidecar's
    /// ownership stays exactly as it is uncached.
    pub fn get(&self, key: ItemKey) -> Option<ProcessedItem> {
        let handle = {
            let mut state = self.state.lock().unwrap();
            let handle = state.entries.get(&key).map(|entry| entry.item.clone());
            if handle.is_some() {
                // ponytail: O(resident entries) LRU touch; the byte bound keeps
                // that count in the hundreds. Upgrade path: a linked list
                // threaded through `Entry`.
                state.order.retain(|candidate| *candidate != key);
                state.order.push_back(key);
            }
            handle
        };
        // Deep copy outside the guard: megabytes, but only ever one request's
        // worth of them, and never while holding the pool hostage.
        handle.map(|item| (*item).clone())
    }

    /// Retain a copy of a freshly computed item, evicting least-recently-used
    /// entries until the budget holds again. Takes the item by reference: an
    /// entry that is ineligible (zero budget, or larger than the whole budget,
    /// so it would evict everything else on every request) is rejected from the
    /// borrow alone, without a copy that is thrown away, and the copy that is
    /// kept happens before the lock.
    pub fn insert(&self, key: ItemKey, item: &ProcessedItem) {
        let bytes = entry_bytes(item);
        if bytes > self.budget {
            return; // covers budget == 0 as well
        }
        let entry = Entry {
            item: Arc::new(item.clone()),
            bytes,
        };
        let mut state = self.state.lock().unwrap();
        state.retained += bytes;
        if let Some(old) = state.entries.insert(key, entry) {
            state.retained -= old.bytes;
        }
        state.order.retain(|candidate| *candidate != key);
        state.order.push_back(key);
        while state.retained > self.budget {
            let Some(victim) = state.order.pop_front() else {
                break; // unreachable: `order` mirrors `entries`, all charged
            };
            if let Some(old) = state.entries.remove(&victim) {
                state.retained -= old.bytes;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.state.lock().unwrap().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes charged to resident entries, per the accounting rule above.
    pub fn retained_bytes(&self) -> usize {
        self.state.lock().unwrap().retained
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::Geometry;

    /// A processed item whose feature is `len` f32 rows of `value`.
    fn item(len: usize, value: f32) -> ProcessedItem {
        ProcessedItem {
            feature: Tensor {
                shape: vec![len],
                data: TensorData::F32(vec![value; len]),
            },
            aux: vec![(
                "image_grid_thw".to_string(),
                Tensor {
                    shape: vec![3],
                    data: TensorData::I64(vec![1, 2, 2]),
                },
            )],
            geometry: Geometry::Grid([1, 2, 2]),
        }
    }

    fn key(content: u64) -> ItemKey {
        let mut digest = [0u8; 32];
        digest[..8].copy_from_slice(&content.to_le_bytes());
        ItemKey {
            processor: 7,
            content: digest,
        }
    }

    /// Charge of one `item(8, _)` entry, measured rather than hardcoded so the
    /// eviction cases still hold if the accounting formula moves.
    fn charge() -> usize {
        let probe = MmPreprocessCache::new(1 << 20);
        probe.insert(key(0), &item(8, 0.0));
        probe.retained_bytes()
    }

    fn rows(item: &ProcessedItem) -> &[f32] {
        match &item.feature.data {
            TensorData::F32(data) => data,
            _ => panic!("test items are f32"),
        }
    }

    #[test]
    fn charged_once_per_entry_and_bounded_by_budget() {
        let charge = charge();
        let cache = MmPreprocessCache::new(charge * 2);
        for content in 0..4 {
            cache.insert(key(content), &item(8, content as f32));
        }
        assert_eq!(cache.len(), 2, "budget holds exactly two entries");
        assert_eq!(cache.retained_bytes(), charge * 2);
        // Oldest two were evicted, newest two are resident.
        assert!(cache.get(key(0)).is_none() && cache.get(key(1)).is_none());
        assert_eq!(rows(&cache.get(key(3)).unwrap()), &[3.0; 8]);

        // Re-inserting a key replaces it: charged once, not twice.
        let before = cache.retained_bytes();
        cache.insert(key(3), &item(8, 33.0));
        cache.insert(key(3), &item(8, 33.0));
        assert_eq!(cache.retained_bytes(), before);
        assert_eq!(cache.len(), 2);
        assert_eq!(rows(&cache.get(key(3)).unwrap()), &[33.0; 8]);
    }

    /// A hit marks an entry as recently used, so eviction takes the entry that
    /// no request asked for, not merely the one inserted first.
    #[test]
    fn hits_refresh_eviction_order() {
        let cache = MmPreprocessCache::new(charge() * 2);
        cache.insert(key(1), &item(8, 1.0));
        cache.insert(key(2), &item(8, 2.0));
        assert!(cache.get(key(1)).is_some()); // key 1 is now the freshest
        cache.insert(key(3), &item(8, 3.0));
        assert!(
            cache.get(key(2)).is_none(),
            "least-recently-used went first"
        );
        assert!(cache.get(key(1)).is_some() && cache.get(key(3)).is_some());
        assert!(cache.retained_bytes() <= cache.budget_bytes());
    }

    #[test]
    fn oversized_and_zero_budget_entries_are_not_retained() {
        let cache = MmPreprocessCache::new(charge() - 1);
        cache.insert(key(1), &item(8, 1.0));
        assert!(cache.is_empty(), "never fits the budget by itself");
        assert_eq!(cache.retained_bytes(), 0);

        let off = MmPreprocessCache::new(0);
        off.insert(key(1), &item(8, 1.0));
        assert!(!off.is_enabled());
        assert!(off.get(key(1)).is_none());
        assert_eq!(off.retained_bytes(), 0);
    }

    /// A hit is a private copy, not a window into the cache: the entry can be
    /// evicted — or the whole cache dropped — while the request still holds its
    /// tensors, which is what keeps sidecar and drain ownership unchanged.
    #[test]
    fn a_hit_outlives_the_entry_it_came_from() {
        let cache = MmPreprocessCache::new(charge() * 2);
        cache.insert(key(1), &item(8, 1.0));
        let hit = cache.get(key(1)).expect("resident");
        cache.insert(key(2), &item(8, 2.0));
        cache.insert(key(3), &item(8, 3.0)); // evicts key 1
        assert!(cache.get(key(1)).is_none());
        assert_eq!(rows(&hit), &[1.0; 8]);
        drop(cache);
        assert_eq!(rows(&hit), &[1.0; 8]);
    }

    /// The LRU order is re-inserted on every touch, so it cannot grow with the
    /// number of requests served — only with the resident entries.
    #[test]
    fn order_does_not_grow_with_traffic() {
        let cache = MmPreprocessCache::new(charge() * 2);
        cache.insert(key(1), &item(8, 1.0));
        cache.insert(key(2), &item(8, 2.0));
        for _ in 0..1000 {
            assert!(cache.get(key(1)).is_some());
        }
        let order_len = cache.state.lock().unwrap().order.len();
        assert_eq!(order_len, 2);
    }

    #[test]
    fn concurrent_reuse_keeps_results_and_bounds() {
        let cache = std::sync::Arc::new(MmPreprocessCache::new(charge() * 3));
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let cache = cache.clone();
                std::thread::spawn(move || {
                    for round in 0..200 {
                        let content = (round % 4) as u64;
                        if let Some(hit) = cache.get(key(content)) {
                            assert_eq!(rows(&hit), &[content as f32; 8]);
                        } else {
                            cache.insert(key(content), &item(8, content as f32));
                        }
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        let (retained, order_len) = {
            let state = cache.state.lock().unwrap();
            (state.retained, state.order.len())
        };
        assert!(retained <= cache.budget_bytes());
        assert_eq!(order_len, cache.len(), "eviction order mirrors the entries");
    }
}
