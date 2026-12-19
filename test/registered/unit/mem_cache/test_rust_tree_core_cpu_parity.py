"""CPU parity checks for the opt-in Rust TreeCore on [Full, Mamba] + HiCache.

No GPU here: the tree cores store int64 index tensors and know nothing about the
pools behind them, so the fake allocator and host pool group below stand in for
the pieces the TreeCore never owns.

Three layers of evidence:

* ``TestRustTreeCoreBindingSurface`` — the prebuilt extension exposes exactly the
  boundary the adapter is written against (pinned kwarg and attribute names,
  tagged tuples, the ``write_through_pending_id`` read the Controller needs).
* ``TestRustTreeCoreSelection`` — the registry keeps Python as the default and the
  Rust core refuses the configurations it cannot serve.
* ``TestRustTreeCoreCpuParity`` — one scripted op sequence drives the Python core
  and the Rust core through ``UnifiedTreeCoreInterface`` with the same real
  components, and the transcripts must match: prefix hits and partial splits,
  locks, page hashes, HiCache backup/demote/load-back/host eviction, Mamba
  anchors, device eviction and the per-path state cap.

Node ids are canonicalised by first appearance (the Python core draws from a
process-global counter, the Rust core from its arena), so a transcript compares
tree *shape*, not numbering. The extension is a bundled artifact, so the
Rust-backed tests skip with a clear reason when ``mem_cache.so`` is not built
into the package.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import importlib.util
import unittest
from array import array
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.cache_action import (
    BackupKV,
    ComponentAction,
    FreeComponentDeviceSlot,
    FreeDeviceKV,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.full_component import FullComponent
from sglang.srt.mem_cache.unified_cache.components.mamba_component import MambaComponent
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    create_tree_core,
    registered_tree_core_backends,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase

PAGE = 64
FULL = ComponentType.FULL
SWA = ComponentType.SWA
MAMBA = ComponentType.MAMBA
C128 = ComponentType.C128

_BUNDLED_SO = (
    Path(importlib.util.find_spec("sglang.srt.mem_cache.rust_tree_core").origin).parent
    / "mem_cache.so"
)
requires_extension = unittest.skipUnless(
    _BUNDLED_SO.is_file(),
    f"{_BUNDLED_SO} is missing; build rust/mem-cache with --features "
    "python-extension and copy target/release/libmem_cache.so into the package",
)


# --------------------------------------------------------------------------- #
# Fakes: only what the TreeCore and the components reach through the cache.
# --------------------------------------------------------------------------- #


class _FakeKvAllocator:
    """Hand out deterministic int64 device indices and record frees."""

    def __init__(self, size: int = 64 * PAGE):
        self.device = torch.device("cpu")
        self._size = size
        self._next = 1
        self.freed: list[list[int]] = []

    def alloc(self, n: int) -> torch.Tensor:
        indices = torch.arange(self._next, self._next + n, dtype=torch.int64)
        self._next += n
        return indices

    def free(self, indices: torch.Tensor) -> None:
        self.freed.append(sorted(indices.tolist()))

    def free_segment(self, indices: torch.Tensor, start_pos: int = 0) -> None:
        self.free(indices)

    def available_size(self) -> int:
        return self._size - (self._next - 1)


class _FakeHostPool:
    def __init__(self, size: int):
        self.size = size
        self._free = list(range(size))

    def available_size(self) -> int:
        return len(self._free)

    def alloc(self, n: int):
        if n > len(self._free):
            return None
        indices = torch.tensor(self._free[:n], dtype=torch.int64)
        self._free = self._free[n:]
        return indices

    def free(self, indices: torch.Tensor) -> None:
        self._free = sorted(self._free + indices.tolist())


class _FakeHostPoolGroup:

    def __init__(self):
        self.pools = {
            PoolName.KV: _FakeHostPool(64 * PAGE),
            PoolName.MAMBA: _FakeHostPool(16),
        }
        self.freed: list[tuple[str, list[int]]] = []

    def get_pool(self, pool):
        return self.pools[PoolName(pool)]

    def alloc(self, size, pool=PoolName.KV, reclaim=None):
        return self.get_pool(pool).alloc(int(size))

    def free(self, indices, pool=PoolName.KV):
        self.freed.append((str(pool), sorted(indices.tolist())))
        self.get_pool(pool).free(indices)


class _FakeHybridReqPool(HybridReqToTokenPool):
    """``HybridReqToTokenPool`` stand-in: skips the real build (device state this
    test does not need) and keeps only the mamba slot allocator the tree side
    touches. Subclassing satisfies MambaComponent's pool-type assertion."""

    def __init__(self):
        self.mamba_allocator = MambaSlotAllocator(size=16, device="cpu")
        self.mamba_pool = None

    def translate_mamba_indices(self, indices):
        return indices


class _FakeCache:
    """The slice of ``UnifiedRadixCache`` the components and the tree read."""

    def __init__(self, params: CacheInitParams):
        self.tree_components = tuple(params.tree_components)
        self.enable_session_radix_cache = params.enable_session_radix_cache
        self.enable_mamba_extra_buffer = params.enable_mamba_extra_buffer
        self.is_swa_enabled = False
        self.req_to_token_pool = _FakeHybridReqPool()
        self.token_to_kv_pool_allocator = _FakeKvAllocator()
        params.req_to_token_pool = self.req_to_token_pool
        params.token_to_kv_pool_allocator = self.token_to_kv_pool_allocator
        self.host_pool_group = _FakeHostPoolGroup()
        self.cache_controller = SimpleNamespace(
            append_host_mem_release=lambda host_indices=None, extra_pools=None: None
        )
        self.components: dict[ComponentType, object] = {}
        self.tree_core = None
        self.freed_host: list[str] = []

    # -- Controller surface the components and the script call back into --

    def _free_values(self, device_frees, host_frees) -> None:
        for ct in list(device_frees):
            self.components[ct].apply_component_action(
                FreeComponentDeviceSlot(device_frees.pop(ct), component_type=ct)
            )
        for ct in list(host_frees):
            self.components[ct].free_host_values(host_frees.pop(ct))

    def apply_cache_actions(self, transcript, actions) -> list:
        """Apply interface actions the way ``UnifiedRadixCache`` does."""
        applied = []
        for action in actions:
            if isinstance(action, ComponentAction):
                self.components[action.component_type].apply_component_action(action)
                applied.append((type(action).__name__, action.component_type.name))
            elif isinstance(action, FreeDeviceKV):
                for indices in action.indices:
                    self.token_to_kv_pool_allocator.free_segment(indices, start_pos=0)
                applied.append("free_device_kv")
            elif isinstance(action, BackupKV):
                # The Controller runs the chain top-down and stops at the first
                # failure, so every shared ancestor on the chain gets its host
                # copy first. Recording the action without that would leave the
                # parent un-backed and fail "backed up but parent not backed up".
                for node_id in action.node_ids[:-1]:
                    if (
                        not self.tree_core.is_backuped(node_id)
                        and self.tree_core.write_through_pending_id(node_id) is None
                    ):
                        _back_up(self.tree_core, self, node_id)
                applied.append(("backup_kv", transcript.nodes(action.node_ids)))
            else:
                raise AssertionError(f"unexpected action {type(action).__name__}")
        return applied

    def inc_lock_ref(self, node_id, skip_lock_components=()):
        return self.tree_core.inc_lock_ref(node_id, skip_lock_components)

    def dec_lock_ref(self, node_id, params=None, skip_swa=False):
        return self.tree_core.dec_lock_ref(node_id, params, skip_swa)

    def evict_host(self, num_tokens, component_type=FULL):
        result = self.tree_core.drive_host_eviction(component_type, num_tokens)
        self._free_values(result.device_frees, result.host_frees)
        return result.tracker.get(component_type, 0)

    def evict_for_alloc(self, params):
        return None


def _init_params(mamba_max_states_per_path: int = 2) -> CacheInitParams:
    server_args = ServerArgs(
        model_path="dummy",
        page_size=PAGE,
        mamba_max_states_per_path=mamba_max_states_per_path,
    )
    # The dummy HF config cannot be loaded, so pin the chunk size the way the
    # MambaRadixCache property would have derived it.
    server_args._mamba_cache_chunk_size = PAGE
    set_global_server_args_for_scheduler(server_args)
    return CacheInitParams(
        disable=False,
        req_to_token_pool=None,  # _FakeCache installs its own
        token_to_kv_pool_allocator=None,
        page_size=PAGE,
        tree_components=(FULL, MAMBA),
        enable_mamba_extra_buffer=True,
        enable_kv_cache_events=True,
        eviction_policy="lru",
        # NEXTN resolves to EAGLE; a Mamba tree keeps the plain key view, which
        # is what both cores must do here.
        is_eagle=True,
    )


def _build(backend: str):
    """A core plus the components the Controller would have built for it."""
    params = _init_params()
    cache = _FakeCache(params)
    components = {
        FULL: FullComponent(cache, params),
        MAMBA: MambaComponent(cache, params),
    }
    core = create_tree_core(backend, params, components)
    # The Controller wires the components to whichever core it got.
    for component in components.values():
        component.tree_core = core
    cache.components = components
    cache.tree_core = core
    # HiCache wiring hands each component its host pool; the fake pool group
    # stands in, on both sides, so host frees stay accounted.
    components[FULL]._full_kv_pool_host = cache.host_pool_group.get_pool(PoolName.KV)
    components[MAMBA]._mamba_pool_host = cache.host_pool_group.get_pool(PoolName.MAMBA)
    return core, cache


def _key(tokens) -> RadixKey:
    return RadixKey(array("q", list(tokens)))


def _transfer(transfer: PoolTransfer):
    return (
        str(transfer.name),
        None if transfer.host_indices is None else transfer.host_indices.tolist(),
        None if transfer.device_indices is None else transfer.device_indices.tolist(),
        transfer.keys,
        str(transfer.hit_policy),
    )


def _transfers(comp_xfers):
    return {
        ct.name: [_transfer(transfer) for transfer in transfers]
        for ct, transfers in sorted(comp_xfers.items(), key=lambda entry: int(entry[0]))
    }


def _tracker(tracker):
    return {
        ct.name: freed
        for ct, freed in sorted(tracker.items(), key=lambda entry: int(entry[0]))
        if freed
    }


def _frees(frees):
    """Per-component freed index lists, order-insensitive (the Controller drains
    every entry of a step)."""
    described = {}
    for component_type, values in frees.items():
        flat: list[int] = []
        for value in values:
            flat.extend(
                value.tolist() if isinstance(value, torch.Tensor) else list(value)
            )
        if flat:
            described[component_type.name] = sorted(flat)
    return described


def _events(events):
    described = []
    for event in events:
        medium = getattr(event.medium, "value", event.medium)
        kind = type(event).__name__
        if kind == "BlockStored":
            described.append(
                ("stored", str(medium), len(event.block_hashes), event.block_size)
            )
        elif kind == "BlockRemoved":
            described.append(("removed", str(medium), len(event.block_hashes)))
        else:
            described.append(("cleared",))
    return described


class _Transcript:
    """Observations with node ids canonicalised by first appearance."""

    def __init__(self):
        self.entries: list = []
        self._ids: dict = {}

    def node(self, node_id):
        if node_id is None:
            return None
        return self._ids.setdefault(node_id, len(self._ids))

    def nodes(self, node_ids):
        return [self.node(node_id) for node_id in (node_ids or [])]

    def add(self, label, value):
        self.entries.append((label, value))

    def _as_list(self):
        return list(self.entries)

    def match(self, label, result):
        self.add(
            label,
            (
                result.device_indices.tolist(),
                self.node(result.last_device_node),
                self.node(result.last_host_node),
                self.node(result.best_match_node),
                result.host_hit_length,
                result.mamba_host_hit_length,
                result.mamba_branching_seqlen,
                result.full_kv_hit_length,
            ),
        )

    def sizes(self, label, core):
        self.add(
            label,
            (
                core.evictable_size(),
                core.protected_size(),
                core.full_evictable_size(),
                core.full_protected_size(),
                core.mamba_evictable_size(),
                core.mamba_protected_size(),
                core.total_size(),
            ),
        )


def _insert(core, cache, t, tokens, mamba_slot, chunked=False, label=None):
    """Run one stepped insert, applying every step's actions as the Controller does."""
    value = cache.token_to_kv_pool_allocator.alloc(len(tokens))
    step = core.begin_insert(
        InsertParams(
            key=_key(tokens),
            value=value,
            mamba_value=torch.tensor([mamba_slot], dtype=torch.int64),
            chunked=chunked,
        )
    )
    actions = []
    while True:
        actions.extend(cache.apply_cache_actions(t, step.actions))
        if step.result is not None:
            break
        step = core.resume_insert()
    actions.extend(cache.apply_cache_actions(t, core.end_insert()))
    if label is not None:
        t.add(label, _action_labels(actions))
    return step.result, actions


def _run_script(core, cache, t) -> None:
    """Drive one core through the target configuration's tree paths."""
    mamba_slots = cache.req_to_token_pool.mamba_allocator

    core.set_hicache_enabled()
    core.enable_storage = True
    core.write_through_threshold = 1
    core.is_write_back = False
    t.add("hicache", (core.enable_hicache, core.enable_storage, core.is_write_back))

    # --- prefix hits and a partial split ------------------------------------ #
    seq_a = list(range(1, 3 * PAGE + 1))
    result_a, _ = _insert(
        core, cache, t, seq_a, int(mamba_slots.alloc(1)[0]), label="insert_a_actions"
    )
    leaf_a = result_a.last_device_node
    t.add(
        "insert_a",
        (result_a.prefix_len, result_a.total_len, t.node(leaf_a), result_a.mamba_exist),
    )  # total_len stays 0 on the stepped path, matching the Python core
    t.match("match_a_full", core.match_prefix(MatchPrefixParams(key=_key(seq_a))))
    # One token short of a page: matching a whole page would itself split the
    # 192-token node into 64+128, and the split is exercised separately below.
    t.match(
        "match_a_partial",
        core.match_prefix(MatchPrefixParams(key=_key(seq_a[: PAGE - 1]))),
    )
    t.sizes("sizes_after_a", core)
    t.add("hashes_a", core.get_hash_values(leaf_a))
    t.add("prefix_hashes_a", core.get_prefix_hash_values(leaf_a))
    t.add("last_hash_a", core.get_last_hash_value(leaf_a))
    t.add("is_root_a", core.is_root(leaf_a))

    # A divergent second page splits the chain on a page boundary: the device
    # path's split, complementing the host path's overlapping splits below.
    seq_b = seq_a[:PAGE] + list(range(1000, 1000 + PAGE))
    result_b, _ = _insert(
        core, cache, t, seq_b, int(mamba_slots.alloc(1)[0]), label="insert_b_actions"
    )
    leaf_b = result_b.last_device_node
    t.add(
        "insert_b",
        (result_b.prefix_len, result_b.total_len, t.node(leaf_b), result_b.mamba_exist),
    )
    t.match("match_b", core.match_prefix(MatchPrefixParams(key=_key(seq_b))))
    t.match(
        "match_a_after_split", core.match_prefix(MatchPrefixParams(key=_key(seq_a)))
    )
    t.sizes("sizes_after_split", core)
    # from the descendant up to (exclusive) the ancestor, as the interface says
    t.add(
        "collect_full",
        core.collect_full_device_indices(leaf_a, core.root_node_handle()).tolist(),
    )

    # --- locks -------------------------------------------------------------- #
    inc = core.inc_lock_ref(leaf_b)
    t.add("lock_b", (inc.delta, sorted(t.nodes(inc.skip_lock_node_ids.get(MAMBA)))))
    t.sizes("sizes_locked", core)
    core.dec_lock_ref(leaf_b, DecLockRefParams())
    t.sizes("sizes_unlocked", core)

    inc = core.inc_lock_ref(leaf_b, [MAMBA])
    t.add(
        "lock_b_skip_mamba",
        (inc.delta, sorted(t.nodes(inc.skip_lock_node_ids.get(MAMBA)))),
    )
    core.dec_lock_ref(leaf_b, inc.to_dec_params())
    t.sizes("sizes_after_skip_dec", core)

    # --- HiCache write-through backup, demote, load-back -------------------- #
    device_value, comp_xfers = core.build_backup_spec(leaf_a)
    t.add("backup_spec", (device_value.tolist(), _transfers(comp_xfers)))
    t.add("pending_before_mark", core.write_through_pending_id(leaf_a))
    # The host destination is sized off the backup spec, which is what the
    # Controller does — after the split the node covers 128, not 192, tokens.
    host_indices = cache.host_pool_group.alloc(len(device_value), pool=PoolName.KV)
    mamba_host = cache.host_pool_group.alloc(1, pool=PoolName.MAMBA)
    core.commit_backup(
        leaf_a,
        host_indices,
        {
            MAMBA: [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=mamba_host,
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]
        },
    )
    # The Controller's order: commit, then track the in-flight ack, then the ack
    # itself — which is what registers the settled device+host duplicate.
    core.mark_write_through_pending(leaf_a)
    # The stamp is the node's own ack id; compared as a boolean so the two
    # cores' unrelated numeric handles stay comparable.
    t.add("pending_after_mark", core.write_through_pending_id(leaf_a) == leaf_a)
    core.finish_write_through([leaf_a], leaf_a)
    t.add("pending_after_finish", core.write_through_pending_id(leaf_a))
    t.add("backuped", core.is_backuped(leaf_a))
    t.add("events_after_backup", _events(core.take_events()))

    # The tree must be consistent *before* the demote: the split left a shared
    # parent on this path, and its host copy is what the ack above registered.
    core.sanity_check([], [])
    _drain(cache, t, "demote", core.demote(leaf_a))
    t.add("device_evicted", core.is_full_device_evicted(leaf_a))
    t.sizes("sizes_after_demote", core)
    t.match(
        "match_a_after_demote", core.match_prefix(MatchPrefixParams(key=_key(seq_a)))
    )
    t.add(
        "mamba_host_only",
        core.component_has_host_value_only(leaf_a, MAMBA),
    )

    # A deeper host-only path, then an H->D load-back of the whole prefix.
    seq_c = seq_a + list(range(2000, 2000 + PAGE))
    host_result = core.insert_host(
        core.root_node_handle(),
        _key(seq_c),
        torch.arange(5000, 5000 + len(seq_c), dtype=torch.int64),
        [f"{index:064x}" for index in range(len(seq_c) // PAGE)],
    )
    t.add(
        "insert_host",
        (
            host_result.prefix_len,
            host_result.total_len,
            host_result.host_insert_dropped,
            t.node(host_result.inserted_host_node),
        ),
    )
    kv_xfer, load_xfers = core.build_load_back_spec(leaf_a)
    t.add("load_back_spec", (_transfer(kv_xfer), _transfers(load_xfers)))
    # The Controller allocates the device destination for exactly the host span
    # it will copy, and the Mamba arm copies its state into a freshly allocated
    # request slot.
    loaded = cache.token_to_kv_pool_allocator.alloc(len(kv_xfer.host_indices))
    if MAMBA in load_xfers:
        load_xfers[MAMBA][0].device_indices = mamba_slots.alloc(1)
    t.add(
        "commit_load_back_actions",
        cache.apply_cache_actions(
            t, core.commit_load_back(leaf_a, loaded, kv_xfer, load_xfers)
        ),
    )
    core.finish_load_back(leaf_a)
    t.add("device_restored", core.is_full_device_evicted(leaf_a))
    t.sizes("sizes_after_load_back", core)
    t.match(
        "match_a_after_load_back", core.match_prefix(MatchPrefixParams(key=_key(seq_a)))
    )

    # --- device eviction walks ---------------------------------------------- #
    def walk(component, rounds):
        core.evict_device_start(component, 1)
        # The Controller owns the tracker, keyed by the components it built.
        tracker = {ct: 0 for ct in cache.tree_components}
        steps = []
        for _ in range(rounds):
            step = core.evict_device_next_node(component, tracker)
            _drain(cache, t, f"{component.name}_step", step)
            # An internal tombstone step still reports deltas the Controller folds
            # in before deciding whether the target is reached.
            for ct, delta in step.tracker.items():
                tracker[ct] += delta
            if step.node_id is None:
                steps.append((None, step.made_progress, _tracker(step.tracker)))
                break
            leaf = core.evict_device_leaf(step.node_id, core.is_write_back)
            _drain(cache, t, f"{component.name}_leaf", leaf)
            steps.append((t.node(step.node_id), _tracker(leaf.tracker)))
            for ct, delta in leaf.tracker.items():
                tracker[ct] += delta
        core.evict_device_end(component)
        return steps

    t.add("evict_full_walk", walk(FULL, 6))
    t.sizes("sizes_after_full_evict", core)
    t.add("evict_mamba_walk", walk(MAMBA, 4))
    t.sizes("sizes_after_mamba_evict", core)

    # --- mamba path cap + host eviction ------------------------------------- #
    tail = core.match_prefix(MatchPrefixParams(key=_key(seq_a))).last_device_node
    device_frees, host_frees = defaultdict(list), defaultdict(list)
    core.evict_excess_path_states(tail, device_frees, host_frees)
    t.add("excess_path_states", (_frees(device_frees), _frees(host_frees)))
    cache._free_values(device_frees, host_frees)

    t.add(
        "evict_host_full",
        (cache.evict_host(3 * PAGE, FULL), _host_releases(cache.host_pool_group)),
    )
    cache.host_pool_group.freed.clear()
    t.add(
        "evict_host_mamba",
        (cache.evict_host(1, MAMBA), _host_releases(cache.host_pool_group)),
    )
    t.sizes("sizes_after_host_evict", core)

    walk_result = core.walk_for_kv_canary(False, False)
    t.add(
        "canary_walk",
        (
            walk_result.slot_indices.tolist(),
            walk_result.positions.tolist(),
            walk_result.prev_slot_indices.tolist(),
        ),
    )
    t.add("all_values", sorted(core.all_values_flatten().tolist()))
    t.add("all_mamba_values", sorted(core.all_mamba_values_flatten().tolist()))
    t.add("digest", core.write_back_duplicate_reclaim_digest)
    core.sanity_check([], [])
    core.pretty_print()


def _drain(cache, t, label, result) -> None:
    """Record one interface step's frees, then drain them like the Controller.

    ``BaseEvictionResult.__del__`` asserts every returned value was drained, so a
    recorded step may never be dropped on the floor.
    """
    t.add(
        label,
        (
            _tracker(result.tracker),
            _frees(result.device_frees),
            _frees(result.host_frees),
        ),
    )
    cache._free_values(result.device_frees, result.host_frees)


def _host_releases(group) -> list:
    """Pool-group releases, order-normalised: the two cores group the same
    releases into different pool order (KV then Mamba vs Mamba then KV)."""
    return sorted((pool, tuple(indices)) for pool, indices in group.freed)


def _action_labels(actions) -> list:
    """The action kinds a step emitted (node ids already canonicalised)."""
    return [action if isinstance(action, str) else action[0] for action in actions]


def _back_up(core, cache, node_id, mamba_slot=None) -> int:
    """Run one node's write-through backup the way the Controller does.

    The ack (`finish_write_through`) is what settles the duplicate tracking, so
    skipping it would leave the tree in a state `sanity_check` rejects.
    """
    device_value, comp_xfers = core.build_backup_spec(node_id)
    host_indices = cache.host_pool_group.alloc(len(device_value), pool=PoolName.KV)
    if mamba_slot is not None and MAMBA in comp_xfers:
        comp_xfers = dict(comp_xfers)
        comp_xfers[MAMBA] = [
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=torch.tensor([mamba_slot], dtype=torch.int64),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]
    core.commit_backup(node_id, host_indices, comp_xfers)
    core.mark_write_through_pending(node_id)
    core.finish_write_through([node_id], node_id)
    return len(host_indices)


@requires_extension
class TestRustTreeCoreBindingSurface(CustomTestCase):
    """The extension carries the boundary the adapter is written against."""

    @classmethod
    def setUpClass(cls):
        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        cls.b = bindings

    def _core(self, write_through_threshold: int = 256):
        return self.b.RustUnifiedTreeCoreBinding(
            self.b.TreeCoreInitParamsBinding(
                eviction_policy="lru",
                page_size=PAGE,
                is_write_back=False,
                enable_hicache=False,
                write_through_threshold=write_through_threshold,
                device="cpu",
                swa_sliding_window_size=None,
                enable_kv_cache_events=True,
                mamba_cache_chunk_size=PAGE,
                mamba_max_states_per_path=2,
            ),
            [int(FULL), int(MAMBA)],
        )

    def _insert(self, core, tokens=None, mamba_slot=1, **kwargs):
        step = core.begin_insert(
            self.b.InsertParamsBinding(
                key=array("q", tokens or range(1, PAGE + 1)),
                value=torch.arange(PAGE, dtype=torch.int64),
                # A [Full, Mamba] core requires a donated state on every insert.
                mamba_value=torch.tensor([mamba_slot], dtype=torch.int64),
                **kwargs,
            )
        )
        actions = list(step.actions)
        while step.result is None:
            step = core.resume_insert()
            actions.extend(step.actions)
        return step.result, actions

    def _dec(self, receipt, drop_full_boundary=False):
        return self.b.DecLockRefParamsBinding(
            swa_uuid_for_lock=receipt.swa_uuid_for_lock,
            swa_uuid_for_host_lock=receipt.swa_uuid_for_host_lock,
            # skip_lock_node_ids must ride along: the Mamba arm releases the
            # nodes the acquire recorded as tombstones and underflows without it.
            full_uuid_for_host_lock=(
                None if drop_full_boundary else receipt.full_uuid_for_host_lock
            ),
            skip_lock_node_ids={
                int(component_type): set(node_ids)
                for component_type, node_ids in receipt.skip_lock_node_ids.items()
            },
        )

    def test_init_params_and_digest_use_the_interface_names(self):
        core = self._core()
        self.assertEqual(
            core.root_node_handle(None), core.empty_match_result().last_device_node_id
        )
        self.assertIsInstance(core.write_back_duplicate_reclaim_digest(), int)

    def test_stepped_insert_reports_no_total_len(self):
        """This tree's stepped insert leaves total_len at its default 0."""
        core = self._core()
        result, _actions = self._insert(core, mamba_slot=2)
        self.assertEqual(result.total_len, 0)
        self.assertEqual(result.prefix_len, 0)

    def test_write_through_pending_id_read(self):
        """The Controller's write-through dedupe read is answered in production."""
        core = self._core()
        result, _actions = self._insert(core)
        leaf = result.last_device_node
        self.assertIsNone(core.write_through_pending_id(leaf))
        core.mark_write_through_pending(leaf)
        self.assertEqual(core.write_through_pending_id(leaf), leaf)
        core.finish_write_through([leaf], leaf)
        self.assertIsNone(core.write_through_pending_id(leaf))
        # A dead handle must raise, not read as "nothing pending".
        with self.assertRaises(KeyError):
            core.write_through_pending_id(leaf + 10_000)

    def test_full_host_lock_receipt_carries_its_boundary(self):
        """A Full host lock is a segment; the receipt must say where it ends.

        The anchor is host-only (an ``insert_host`` refill): a host lock is what
        guards a host copy, and only a host-resident node can be host-evicted.
        """
        core = self._core()
        core.set_hicache_enabled()
        node = core.insert_host(
            core.root_node_handle(None),
            None,
            array("q", range(PAGE)),
            torch.arange(PAGE, dtype=torch.int64),
            ["0" * 64],
        ).inserted_host_node
        receipt = core.inc_host_lock_ref(node)
        self.assertIsNotNone(receipt.full_uuid_for_host_lock)
        # Without the boundary the pin stays; the Mamba arm still releases with
        # its skip set intact, so nothing underflows.
        core.dec_host_lock_ref(node, self._dec(receipt, drop_full_boundary=True))
        self.assertEqual(
            core.drive_host_eviction(FULL, PAGE).tracker.get(int(FULL), 0),
            0,
            "a receipt-less release must leave the host pin in place",
        )
        core.dec_host_lock_ref(node, self._dec(receipt))
        self.assertEqual(
            core.drive_host_eviction(FULL, PAGE).tracker.get(int(FULL), 0),
            PAGE,
            "the matching receipt unwinds the segment",
        )
        core.sanity_check([], [])

    def test_chunked_insert_schedules_its_backup_natively(self):
        """write_through + chunked: the fresh prefix backs up without a self-hit."""
        core = self._core(write_through_threshold=1)
        core.set_hicache_enabled()
        _result, actions = self._insert(core, mamba_slot=6, chunked=True)
        # Count only: path maintenance may add its own action alongside.
        self.assertEqual(_action_labels(actions).count("backup_kv"), 1)

    def test_qsa_pool_name_crosses_the_boundary(self):
        """Penny's QSA sidecar pool is a known pool name, not a dropped count."""
        core = self._core()
        node = self._insert(core, mamba_slot=7)[0].last_device_node
        core.set_hicache_enabled()
        core.commit_backup(node, torch.arange(PAGE, dtype=torch.int64), {})
        actions, _mamba_exist = core.commit_hicache_transfers(
            node,
            "prefetch",
            {},
            None,
            (0, {PoolName.QSA_COMPRESSED.value: 1}),
        )
        self.assertIsInstance(actions, list)


class TestRustTreeCoreSelection(CustomTestCase):
    def test_both_backends_are_registered(self):
        self.assertEqual(set(registered_tree_core_backends()), {"python", "rust"})

    def test_default_selection_is_still_python(self):
        from sglang.srt.environ import envs

        self.assertEqual(envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.get(), "python")

    @requires_extension
    def test_rust_backend_refuses_component_sets_it_cannot_serve(self):
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        for components in ((FULL, SWA), (FULL, SWA, MAMBA), (FULL, C128)):
            params = _init_params()
            params.tree_components = components
            with self.assertRaises(ValueError) as ctx:
                RustUnifiedTreeCore(params)
            self.assertIn("does not support components", str(ctx.exception))

    def test_rust_backend_refuses_buffer_only_host_memory_mode(self):
        """buffer_only + the Rust core: the pipeline's node_by_id read is
        unported, so init_hicache must reject the pair before mounting pools.

        Runs without the extension: __init__ snapshots the selection and the
        guard reads only that snapshot, so the env stays at its "python"
        default here to prove init_hicache does not re-read it.
        """
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        server_args = ServerArgs(
            model_path="dummy",
            page_size=PAGE,
            hicache_host_memory_mode="buffer_only",
        )
        params = _init_params()
        params.tree_components = (FULL,)
        cache = _FakeCache(params)
        cache._tree_core_backend = "rust"
        with self.assertRaises(ValueError) as ctx:
            UnifiedRadixCache.init_hicache(cache, server_args, params)
        message = str(ctx.exception)
        self.assertIn("buffer_only", message)
        self.assertIn("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust", message)
        self.assertIn("cache", message)

        # The component fence keeps precedence: a Mamba tree still gets the
        # FULL/SWA-only refusal regardless of the selected backend.
        params = _init_params()
        params.tree_components = (FULL, MAMBA)
        cache = _FakeCache(params)
        cache._tree_core_backend = "rust"
        with self.assertRaises(ValueError) as ctx:
            UnifiedRadixCache.init_hicache(cache, server_args, params)
        self.assertIn("supports only FULL/SWA", str(ctx.exception))

    @requires_extension
    def test_rust_backend_refuses_session_cache_and_overrides(self):
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        params = _init_params()
        params.enable_session_radix_cache = True
        with self.assertRaises(ValueError):
            RustUnifiedTreeCore(params)

        params = _init_params()
        params.component_registry_override = {MAMBA: object}
        with self.assertRaises(ValueError):
            RustUnifiedTreeCore(params)

    @requires_extension
    def test_registry_builds_the_rust_adapter(self):
        params = _init_params()
        _FakeCache(params)  # installs the fake pools the components would need
        core = create_tree_core("rust", params, {})
        self.assertEqual(core.page_size, PAGE)
        # Mamba + NEXTN/EAGLE keeps the plain key view, exactly like the Python core.
        self.assertFalse(core.is_eagle)
        self.assertEqual(core.device, torch.device("cpu"))
        self.assertEqual(core.take_events(), [])
        self.assertIsNone(core.sanity_check([], []))
        with self.assertRaises(NotImplementedError):
            core.root_node
        with self.assertRaises(NotImplementedError):
            core.node_by_id(core.root_node_handle())
        # The Controller's dedupe read goes through the narrow accessor instead.
        self.assertIsNone(core.write_through_pending_id(core.root_node_handle()))


@requires_extension
class TestRustTreeCoreCpuParity(CustomTestCase):
    """The two cores must answer the same scripted ops identically."""

    def _transcript(self, backend, script):
        core, cache = _build(backend)
        t = _Transcript()
        script(core, cache, t)
        return t

    def _assert_parity(self, script):
        """Compare every recorded observation, in order, label included."""
        python = self._transcript("python", script)._as_list()
        rust = self._transcript("rust", script)._as_list()
        self.assertEqual(len(python), len(rust))
        diffs = [
            f"{label}: python={value!r} rust={rust_value!r}"
            for ((label, value), (rust_label, rust_value)) in zip(python, rust)
            if label != rust_label or value != rust_value
        ]
        self.assertEqual(diffs, [])
        return dict(python)

    # ---- target configuration ------------------------------------------- #
    def test_python_and_rust_transcripts_match(self):
        entries = self._assert_parity(_run_script)
        # Behaviour, not just agreement.
        self.assertEqual(entries["insert_a"][1], 0, "stepped total_len stays unset")
        self.assertEqual(entries["insert_a"][0], 0, "a fresh prefix has no hit")

    # ---- chunked prefill write-through backup (local e47fc0c24f7) -------- #
    @staticmethod
    def _chunked_script(core, cache, t, *, threshold, write_back, hicache=True):
        """One chunked insert, then a real repeat hit, then an in-flight dedupe."""
        if hicache:
            core.set_hicache_enabled()
        core.write_through_threshold = threshold
        core.is_write_back = write_back
        slots = cache.req_to_token_pool.mamba_allocator
        tokens = list(range(1, PAGE + 1))

        _result, _actions = _insert(
            core,
            cache,
            t,
            tokens,
            int(slots.alloc(1)[0]),
            chunked=True,
            label="chunked_actions",
        )
        # A chunked insert banks no self-hit, so it must not earn a selective
        # threshold either: the repeat below is the first real hit.
        again, _repeat = _insert(
            core, cache, t, tokens, int(slots.alloc(1)[0]), label="first_repeat_actions"
        )
        # And a backup already in flight must not be scheduled a second time.
        core.mark_write_through_pending(again.last_device_node)
        _third, _more = _insert(
            core,
            cache,
            t,
            tokens + list(range(1000, 1000 + PAGE)),
            int(slots.alloc(1)[0]),
            chunked=True,
            label="extension_actions",
        )
        anchored = again.last_device_node
        t.add(
            "pending_is_anchored_node",
            core.write_through_pending_id(anchored) == anchored,
        )

    def test_chunked_write_through_backups_a_fresh_prefix(self):
        entries = self._assert_parity(
            lambda core, cache, t: self._chunked_script(
                core, cache, t, threshold=1, write_back=False
            )
        )
        # Count the backups only: the mamba path cap contributes its own
        # MambaEvictExcessPathStates action, and the full action list is already
        # compared entry-by-entry by _assert_parity.
        self.assertEqual(entries["chunked_actions"].count("backup_kv"), 1)
        self.assertTrue(entries["pending_is_anchored_node"])
        # A fresh leaf behind a still-in-flight sibling still schedules its own.
        self.assertEqual(entries["extension_actions"].count("backup_kv"), 1)

    def test_chunked_selective_threshold_fires_nothing(self):
        entries = self._assert_parity(
            lambda core, cache, t: self._chunked_script(
                core, cache, t, threshold=2, write_back=False
            )
        )
        self.assertEqual(entries["chunked_actions"].count("backup_kv"), 0)
        # One real repeat hit is still short of the selective threshold.
        self.assertEqual(entries["first_repeat_actions"].count("backup_kv"), 0)

    def test_chunked_write_back_fires_nothing(self):
        entries = self._assert_parity(
            lambda core, cache, t: self._chunked_script(
                core, cache, t, threshold=1, write_back=True
            )
        )
        self.assertEqual(entries["chunked_actions"].count("backup_kv"), 0)

    def test_chunked_without_hicache_fires_nothing(self):
        entries = self._assert_parity(
            lambda core, cache, t: self._chunked_script(
                core, cache, t, threshold=1, write_back=False, hicache=False
            )
        )
        self.assertEqual(entries["chunked_actions"].count("backup_kv"), 0)

    # ---- Full host locks across overlapping splits (4611ea365e1) --------- #
    @staticmethod
    def _host_only_insert(core, tokens):
        """A host-only node: a Full host lock guards a host copy, so the anchor
        must arrive through the host tier (a device-resident node has nothing for
        host reclamation to take)."""
        return core.insert_host(
            core.root_node_handle(),
            _key(tokens),
            torch.arange(7000, 7000 + len(tokens), dtype=torch.int64),
            [f"{index:064x}" for index in range(len(tokens) // PAGE)],
        ).inserted_host_node

    @staticmethod
    def _host_lock_script(core, cache, t):
        """One 3-page host backup, two overlapping splits, two receipts."""
        core.set_hicache_enabled()
        core.write_through_threshold = 1
        core.is_write_back = False
        leaf = TestRustTreeCoreCpuParity._host_only_insert(
            core, list(range(1, 3 * PAGE + 1))
        )
        first = core.inc_host_lock_ref(leaf)
        t.add("receipt_has_boundary", first.full_uuid_for_host_lock is not None)
        # Split at one page with a strict-prefix insert (no new leaf: a sibling
        # would sit unpinned in the same segment and be evicted with it). The
        # split moves the boundary onto the prefix, so the suffix is boundary-less
        # and the second receipt mints its own.
        TestRustTreeCoreCpuParity._host_only_insert(core, list(range(1, PAGE + 1)))
        second = core.inc_host_lock_ref(leaf)
        t.add("second_receipt_has_boundary", second.full_uuid_for_host_lock is not None)
        t.add(
            "receipts_share_the_boundary",
            first.full_uuid_for_host_lock == second.full_uuid_for_host_lock,
        )
        TestRustTreeCoreCpuParity._host_only_insert(core, list(range(1, 2 * PAGE + 1)))
        _drain(cache, t, "pinned", core.drive_host_eviction(FULL, 3 * PAGE))
        cache.host_pool_group.freed.clear()
        core.dec_host_lock_ref(leaf, second.to_dec_params())
        _drain(
            cache, t, "after_second_release", core.drive_host_eviction(FULL, 3 * PAGE)
        )
        core.dec_host_lock_ref(leaf, first.to_dec_params())
        _drain(
            cache, t, "after_first_release", core.drive_host_eviction(FULL, 3 * PAGE)
        )
        t.add("host_releases", _host_releases(cache.host_pool_group))
        core.sanity_check([], [])

    def test_host_lock_survives_overlapping_splits_and_releases_once(self):
        entries = self._assert_parity(self._host_lock_script)
        self.assertTrue(entries["receipt_has_boundary"])
        self.assertTrue(entries["second_receipt_has_boundary"])
        # The first split moved the boundary to the prefix, so the receipt taken
        # afterwards guards the suffix with its own boundary: two receipts, each
        # releasing its own edge of the segment.
        self.assertFalse(entries["receipts_share_the_boundary"])
        # Pinned across both splits, and still pinned behind the first receipt.
        self.assertEqual(entries["pinned"][0], {})
        self.assertEqual(entries["after_second_release"][0], {})
        # The last receipt unwinds every fragment at once.
        self.assertEqual(entries["after_first_release"][0], {FULL.name: 3 * PAGE})
        freed = entries["after_first_release"][2][FULL.name]
        self.assertEqual(len(set(freed)), 3 * PAGE)
        self.assertEqual(
            {pool for pool, _indices in entries["host_releases"]}, {PoolName.KV.value}
        )

    def test_receiptless_release_keeps_the_full_host_pin(self):
        """Withhold only the Full boundary: the pin holds; the receipt frees."""
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                core, cache = _build(backend)
                core.set_hicache_enabled()
                core.write_through_threshold = 1
                leaf = self._host_only_insert(core, list(range(1, PAGE + 1)))
                receipt = core.inc_host_lock_ref(leaf)
                params = receipt.to_dec_params()
                params.full_uuid_for_host_lock = None
                core.dec_host_lock_ref(leaf, params)
                pinned = core.drive_host_eviction(FULL, PAGE)
                cache._free_values(pinned.device_frees, pinned.host_frees)
                self.assertEqual(
                    pinned.tracker.get(FULL, 0),
                    0,
                    "a release without the boundary must not drop the pin",
                )
                core.dec_host_lock_ref(leaf, receipt.to_dec_params())
                released = core.drive_host_eviction(FULL, PAGE)
                cache._free_values(released.device_frees, released.host_frees)
                self.assertEqual(
                    released.tracker.get(FULL, 0),
                    PAGE,
                    "the matching receipt unwinds the segment",
                )
                core.sanity_check([], [])

    # ---- mamba host reclaim: redundant checkpoint + host-tier refresh ------ #
    @staticmethod
    def _mamba_host_only_node(core, cache, t, tokens, host_slot, label):
        """Insert a donated state, back it up, and demote it to host-only."""
        result, _actions = _insert(
            core,
            cache,
            t,
            tokens,
            int(cache.req_to_token_pool.mamba_allocator.alloc(1)[0]),
            label=f"build_{label}",
        )
        node = result.last_device_node
        _back_up(core, cache, node, mamba_slot=host_slot)
        return node

    @staticmethod
    def _mamba_redundant_script(core, cache, t):
        """b is redundant: its only child c already carries a complete boundary,
        so b goes before the older unrelated leaf a. a=10, b=11, c=12."""
        core.set_hicache_enabled()
        core.write_through_threshold = 1
        core.is_write_back = False
        a = TestRustTreeCoreCpuParity._mamba_host_only_node(
            core, cache, t, list(range(2000, 2000 + PAGE)), 10, "a"
        )
        b = TestRustTreeCoreCpuParity._mamba_host_only_node(
            core, cache, t, list(range(1, 1 + PAGE)), 11, "b"
        )
        c = TestRustTreeCoreCpuParity._mamba_host_only_node(
            core, cache, t, list(range(1, 1 + 2 * PAGE)), 12, "c"
        )
        # Demote leaves first (a, then c) so the states enter the host LRU, then
        # the interior b; a parent may not lose device data its child still has.
        for node in (a, c, b):
            _drain(cache, t, "demote", core.demote(node))
        _drain(cache, t, "reclaim_mamba", core.drive_host_eviction(MAMBA, 1))
        core.sanity_check([], [])

    def test_mamba_host_reclaim_prefers_a_redundant_checkpoint(self):
        entries = self._assert_parity(self._mamba_redundant_script)
        # Only the interior checkpoint's mamba host slot is freed: an internal
        # node is tombstoned privately, so no Full host tier goes with it.
        self.assertEqual(entries["reclaim_mamba"][0], {MAMBA.name: 1})
        self.assertEqual(entries["reclaim_mamba"][2], {MAMBA.name: [11]})

    @staticmethod
    def _mamba_refresh_script(core, cache, t):
        """Two unrelated host-only leaves; a match on a re-ranks a's host state,
        so the reclaim takes b: a=[10] host, b=[11] host plus its Full tier."""
        core.set_hicache_enabled()
        core.write_through_threshold = 1
        core.is_write_back = False
        a = TestRustTreeCoreCpuParity._mamba_host_only_node(
            core, cache, t, list(range(2000, 2000 + PAGE)), 10, "a"
        )
        b = TestRustTreeCoreCpuParity._mamba_host_only_node(
            core, cache, t, list(range(3000, 3000 + PAGE)), 11, "b"
        )
        for node in (a, b):
            _drain(cache, t, "demote", core.demote(node))
        core.match_prefix(MatchPrefixParams(key=_key(list(range(2000, 2000 + PAGE)))))
        _drain(cache, t, "reclaim_mamba", core.drive_host_eviction(MAMBA, 1))
        core.sanity_check([], [])

    def test_mamba_host_reclaim_spares_a_matched_state(self):
        entries = self._assert_parity(self._mamba_refresh_script)
        # The cold leaf goes atomically, so its Full host tier is reclaimed too.
        # (The redundant-checkpoint case above is an internal tombstone: Mamba
        # alone.)
        self.assertEqual(entries["reclaim_mamba"][0], {MAMBA.name: 1, FULL.name: PAGE})
        # The untouched leaf goes atomically: its mamba slot and its Full host tier.
        self.assertEqual(entries["reclaim_mamba"][2][MAMBA.name], [11])
        self.assertEqual(len(set(entries["reclaim_mamba"][2][FULL.name])), PAGE)


if __name__ == "__main__":
    unittest.main()
