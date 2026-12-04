"""Storage backup acks settle at the rank-agreed written prefix: beliefs and
release accounting cover only what was written and the shortfall is counted;
an un-backed tail is never advertised as a complete restorable span. CPU
only: the tree, the controller and the file backend are real (temporary
directories); the D2H engine is faked (no device streams). The two-rank case
runs the settlement MIN over gloo.

Adapted from sgl-project/sglang#47626 (written-prefix settlement) onto the
3.2rc1 base. The buffer-mode entry shape here carries one KV span per backup
(``intent.hash_values``), so the requested length is read from that; the
existence beliefs themselves are buffer-mode state and are exercised on the
pipeline directly (cache-mode nodes hold their host copy as the L2 tier).
"""

import contextlib
import importlib.util
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from array import array
from datetime import timedelta
from pathlib import Path
from unittest import mock

import torch

from sglang.srt.managers.cache_controller import StorageOperation
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorage,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "urc_fixtures", _ROOT / "unit/mem_cache/test_unified_radix_cache_unittest.py"
)
_urc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_urc)

CacheConfig = _urc.CacheConfig
build_fixture = _urc.build_fixture

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# Three write batches (128, 128, 44 pages); the failing one is the second.
_PAGES = 2 * STORAGE_BATCH_SIZE + 44
_TAIL = _PAGES - STORAGE_BATCH_SIZE
_CFG = CacheConfig(
    page_size=1,
    components=(ComponentType.FULL,),
    kv_size=1024,
    max_context_len=1024,
)
# Multi-token pages: the tail is sliced by pages * page_size and the agreed
# count must stay page-aligned.
_CFG_PAGED = CacheConfig(
    page_size=4,
    components=(ComponentType.FULL,),
    kv_size=2048,
    max_context_len=2048,
)
_CACHE_LOGGER = "sglang.srt.mem_cache.unified_radix_cache"


class _FakeEvent:
    def record(self, *args, **kwargs):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass

    def wait(self, *args, **kwargs):
        pass


class _FakeL2Engine:
    """Completes every submission at once, without device streams."""

    def submit_device_to_host(self, transfers):
        return TransferCompletion(_FakeEvent(), _FakeEvent(), False)

    def submit_host_to_device(self, transfers, **kwargs):
        return TransferCompletion(_FakeEvent(), _FakeEvent(), False)


class _FailingBatchBackend(HiCacheStorage):
    """The real backend, failing the write batch that carries ``fail_keys``
    for the first ``budget`` such batches (None: every time)."""

    def __init__(self, backend, fail_keys, budget):
        self._backend = backend
        self._fail_keys = set(fail_keys)
        self._budget = budget
        self.failed_batches = 0

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        if any(key in self._fail_keys for key in keys) and (
            self._budget is None or self._budget > 0
        ):
            if self._budget is not None:
                self._budget -= 1
            self.failed_batches += 1
            return False
        return self._backend.batch_set(keys, values, target_locations, target_sizes)


_FailingBatchBackend.__abstractmethods__ = frozenset()


def _build_cache(
    cleanup: contextlib.ExitStack,
    *,
    storage_dir=None,
    cfg: CacheConfig = _CFG,
):
    """A real UnifiedRadixCache + HybridCacheController on CPU, with the file
    L3 backend when ``storage_dir`` is given and a faked D2H engine. The
    parallel topology stays single-rank; a two-rank test installs the gloo
    world as the cache's TP group itself."""
    import sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler as assembler

    # The fixture resolves its device through get_device(), which on a
    # CUDA-less runner raises unless the CPU engine is selected; these tests
    # only need CPU tensors, so pin the device without touching anything else.
    with mock.patch.object(_urc, "get_device", return_value="cpu"):
        cache, allocator, req_to_token_pool = build_fixture(cfg)
    # Host pools pin through CUDA; keep them pageable on this runner.
    pinned_cls = assembler.get_mha_host_pool_cls

    def unpinned_cls(device_pool):
        host_pool_cls = pinned_cls(device_pool)

        def make(*args, **kwargs):
            kwargs["pin_memory"] = False
            return host_pool_cls(*args, **kwargs)

        return make

    cleanup.enter_context(
        mock.patch.object(assembler, "get_mha_host_pool_cls", side_effect=unpinned_cls)
    )
    cleanup.enter_context(
        get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1)
    )
    # The pools' host-RAM budget reads the live machine; these tests allocate
    # kilobytes. Fix the budget so a busy runner cannot change the outcome.
    import sglang.srt.mem_cache.pool_host.base as pool_host_base
    import sglang.srt.mem_cache.pool_host.mha as pool_host_mha

    cleanup.enter_context(
        mock.patch.object(
            pool_host_base, "host_memory_budget_bytes", return_value=1 << 30
        )
    )
    cleanup.enter_context(
        mock.patch.object(
            pool_host_mha, "host_memory_budget_bytes", return_value=1 << 30
        )
    )
    extra_config = None
    if storage_dir is not None:
        cleanup.enter_context(
            _urc.envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(storage_dir)
        )
        extra_config = json.dumps({"prefetch_threshold": cfg.page_size})
    server_args = ServerArgs(
        model_path="dummy",
        page_size=cfg.page_size,
        enable_hierarchical_cache=True,
        hicache_ratio=2.0,
        hicache_io_backend="direct",
        hicache_mem_layout="page_first_direct",
        hicache_write_policy="write_through",
        hicache_storage_backend=None if storage_dir is None else "file",
        hicache_storage_backend_extra_config=extra_config,
        hicache_storage_prefetch_policy="wait_complete",
    )
    server_args._mamba_cache_chunk_size = max(_urc.FLA_CHUNK_SIZE, cfg.page_size)
    set_global_server_args_for_scheduler(server_args)
    cache.init_hicache(server_args, cache.cache_init_params)
    cleanup.callback(cache.release_host_resources)
    cc = cache.cache_controller
    cc.l2_transfer_engine = _FakeL2Engine()
    cache.write_through_threshold = 1 << 30
    return cache, allocator, req_to_token_pool


def _insert_span(cache, allocator, num_tokens):
    tokens = array("q", range(1, 1 + num_tokens))
    value = allocator.alloc(num_tokens)
    cache.insert(InsertParams(key=RadixKey(tokens), value=value))
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens))).last_device_node


def _backup_to_host(cache, node_id):
    """Write-through D2H of ``node_id`` through to its ack, which enqueues
    the L3 write in cache mode."""
    written = cache._execute_and_commit_kv_backup(
        cache.tree_core._build_backup_kv_action(cache.tree_core.node_by_id(node_id))
    )
    assert written > 0
    cache.writing_check(write_back=True)


def _rebackup(cache, leaf):
    """Send the node's host copy to storage again (the scheduler-side entry
    point of the write-through cycle, the same one the D2H ack uses)."""
    cache.write_backup_storage(leaf)


def _tick_until(cache, predicate, timeout: float = 20.0):
    """Drain through the metrics-enabled scheduler tick (what writing_check /
    check_hicache_events does in a live server); the local detach drain runs
    the same settlement with log_metrics off."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        cache.writing_check()
        cache.loading_check()
        cache.drain_storage_control_queues()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("the HiCache drain did not reach the expected state")


def _host_lock_ref(cache, node_id):
    total = 0
    node = cache.tree_core.node_by_id(node_id)
    while node is not None and node is not cache.tree_core.root_node:
        total += node.component_data[ComponentType.FULL].host_lock_ref
        node = node.parent
    return total


def _write_spans(writes):
    return [(len(c.args[0]), len(c.args[2])) for c in writes.call_args_list]


class _SettlementCase(unittest.TestCase):
    """Cache mode on ``cfg``: a real cache with the file backend, one span of
    _PAGES pages inserted and backed to host, storage writes spied."""

    cfg = _CFG

    def setUp(self):
        self._cleanup = contextlib.ExitStack()
        self.addCleanup(self._cleanup.close)
        self.storage_dir = tempfile.mkdtemp(prefix="hicache-backup-settle-")
        self.addCleanup(shutil.rmtree, self.storage_dir, ignore_errors=True)
        self.cache, allocator, _ = _build_cache(
            self._cleanup, storage_dir=self.storage_dir, cfg=self.cfg
        )
        self.cc = self.cache.cache_controller
        self.leaf = _insert_span(self.cache, allocator, _PAGES * self.cfg.page_size)
        self.chain = self.cache.tree_core.get_hash_values(self.leaf)
        self.assertEqual(len(self.chain), _PAGES)
        self.beliefs = self.cache.storage_existence_cache
        # init_hicache resolved both from the (metrics-less) server args;
        # publish the mock collector through the same fields the drain reads.
        self.cache.storage_metrics_collector = self.collector = mock.Mock()
        self.cache.enable_storage_metrics = True
        self.writes = mock.Mock(side_effect=self.cc.write_storage)
        self.cc.write_storage = self.writes

    def _fail_second_batch(self, budget):
        backend = _FailingBatchBackend(
            self.cc.storage_backend,
            self.chain[STORAGE_BATCH_SIZE : 2 * STORAGE_BATCH_SIZE],
            budget,
        )
        self.cc.storage_backend = backend
        return backend

    def _backuped_tokens(self):
        return [c.args[0] for c in self.collector.log_backuped_tokens.call_args_list]

    def _shortfall_tokens(self):
        return [
            c.args[0]
            for c in self.collector.log_storage_backup_failed_tokens.call_args_list
        ]

    def _settle_short_write(self, budget):
        """One backup whose second batch fails: settled at the first batch,
        nothing retried, the lock released, the tail counted."""
        page_size = self.cfg.page_size
        backend = self._fail_second_batch(budget)
        _backup_to_host(self.cache, self.leaf)
        self.assertEqual(self.writes.call_count, 1)
        self.assertEqual(len(self.cache.ongoing_backup), 1)
        self.assertEqual(len(self.cache._backup_requested_tokens), 1)

        with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
            _tick_until(self.cache, lambda: not self.cache.ongoing_backup)
        self.assertEqual(sum("tail stays un-backed" in line for line in logs.output), 1)

        self.assertEqual(_host_lock_ref(self.cache, self.leaf), 0)
        self.assertEqual(self.cache._backup_requested_tokens, {})
        self.assertEqual(self.writes.call_args.args[2], self.chain)  # one write
        self.assertEqual(backend.failed_batches, 1)
        self.assertEqual(self._backuped_tokens(), [STORAGE_BATCH_SIZE * page_size])
        self.assertEqual(self._shortfall_tokens(), [_TAIL * page_size])
        # Nothing is queued past the settlement.
        for _ in range(3):
            self.cache.drain_storage_control_queues_local()
        self.assertEqual(self.writes.call_count, 1)
        self.assertEqual(self.cc.backup_queue.qsize(), 0)
        self.cache.sanity_check()
        return backend


class TestStorageBackupSettlement(_SettlementCase):
    """A short write settles once at its agreed prefix; the tail is not
    held, not hidden, and the next write-through through the path covers it."""

    def test_short_write_settles_the_prefix_and_counts_the_tail(self):
        self._settle_short_write(budget=1)

        # The node is sent again by the next storage write of the same span;
        # only the first failure was budgeted, so this one completes whole
        # and the tail is no longer short. (Cache mode keeps the node's host
        # copy as L2; the belief slice for the un-backed tail is buffer-mode
        # state, exercised in TestBufferModeBeliefSlicing.)
        _rebackup(self.cache, self.leaf)
        _tick_until(self.cache, lambda: not self.cache.ongoing_backup)
        self.assertEqual(self.writes.call_count, 2)
        self.assertEqual(self._shortfall_tokens(), [_TAIL])
        self.assertEqual(self._backuped_tokens(), [STORAGE_BATCH_SIZE, _PAGES])
        self.assertEqual(_host_lock_ref(self.cache, self.leaf), 0)
        self.cache.sanity_check()

    def test_persistent_failure_counts_once_per_settlement(self):
        self._settle_short_write(budget=None)
        _rebackup(self.cache, self.leaf)
        _tick_until(self.cache, lambda: not self.cache.ongoing_backup)
        # Settled short again: counted again, still nothing retried or held.
        self.assertEqual(self.writes.call_count, 2)
        self.assertEqual(self._shortfall_tokens(), [_TAIL, _TAIL])
        self.assertEqual(_host_lock_ref(self.cache, self.leaf), 0)
        self.cache.sanity_check()

    def test_a_write_with_no_record_settles_whole(self):
        """Reset drops the scheduler-side record; the late ack must still
        settle (whole) and the record must not survive the reset."""
        _backup_to_host(self.cache, self.leaf)
        self.cache.reset()
        self.assertEqual(self.cache._backup_requested_tokens, {})
        self.assertEqual(self.cache.ongoing_backup, {})
        operation = StorageOperation(torch.arange(_PAGES), [])
        operation.hash_value = list(self.chain)
        operation.completed_tokens = STORAGE_BATCH_SIZE
        self.cc.ack_backup_queue.put(operation)
        # No requested record: the whole span settles, nothing is counted.
        self.cache.drain_storage_control_queues_local()
        self.assertEqual(self.cache._backup_requested_tokens, {})
        self.collector.log_storage_backup_failed_tokens.assert_not_called()

    def test_drain_raises_on_a_nonsensical_written_count(self):
        _backup_to_host(self.cache, self.leaf)
        self.assertEqual(len(self.cache._backup_requested_tokens), 1)
        operation = StorageOperation(torch.arange(_PAGES), [])
        operation.hash_value = list(self.chain)
        # The tracked operation, redelivered with a nonsense count.
        operation.id = next(iter(self.cache._backup_requested_tokens))
        # Below zero: no prefix of any span is that long, whatever the
        # backend actually wrote.
        operation.completed_tokens = -1
        self.cc.backup_queue.queue.clear()
        self.cc.ack_backup_queue.put(operation)
        with self.assertRaises(RuntimeError):
            self.cache.drain_storage_control_queues_local()

    def _track_backup_without_worker(self, operation_id=555):
        """A tracked storage write whose backup worker never runs: the spy
        swallows the enqueue, so the injected ack below cannot race a real
        one."""
        self.writes.side_effect = None
        self.writes.return_value = operation_id
        _backup_to_host(self.cache, self.leaf)
        self.assertEqual(
            self.cache._backup_requested_tokens,
            {operation_id: _PAGES * self.cfg.page_size},
        )
        return operation_id

    def _drain_one_tracked_ack(self, operation_id, completed_tokens, **attrs):
        """Deterministically inject one ack for the tracked write and run
        the normal (metrics-enabled) scheduler drain."""
        operation = StorageOperation(torch.arange(_PAGES), [])
        operation.id = operation_id
        operation.hash_value = list(self.chain)
        operation.completed_tokens = completed_tokens
        for name, value in attrs.items():
            setattr(operation, name, value)
        self.cc.ack_backup_queue.queue.clear()
        self.cc.ack_backup_queue.put(operation)
        self.cache.drain_storage_control_queues()
        return operation

    def test_skip_rank_withholds_its_vouch_for_a_failed_sidecar(self):
        """A backup_skip rank vouches the span only while its required
        rank-sharded sidecar came back complete: a failed one means no
        proved checkpoint here, and a per-rank overbelief would diverge
        admission (and suppress the buffer-mode repair)."""
        operation_id = self._track_backup_without_worker()
        self.cc.backup_skip = True
        with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
            self._drain_one_tracked_ack(operation_id, 0, sidecar_backed=False)
        self.assertEqual(self._shortfall_tokens(), [_PAGES * self.cfg.page_size])
        self.assertEqual(self._backuped_tokens(), [0])
        self.assertEqual(_host_lock_ref(self.cache, self.leaf), 0)
        self.assertTrue(any("wrote 0 of" in line for line in logs.output))

    def test_skip_rank_still_vouches_without_a_required_sidecar(self):
        """With no required sidecar the skipped-KV rank stays neutral: the
        vouch settles the span whole and counts no shortfall."""
        operation_id = self._track_backup_without_worker()
        self.cc.backup_skip = True
        # completed_tokens carries no KV evidence here: the vouch, not the
        # (zero) ack count, decides.
        self._drain_one_tracked_ack(operation_id, 0)
        self.collector.log_storage_backup_failed_tokens.assert_not_called()
        # The drain ran with metrics on: the vouched span settled.
        self.assertEqual(self._backuped_tokens(), [0])
        self.assertEqual(self.cache._backup_requested_tokens, {})
        self.assertEqual(_host_lock_ref(self.cache, self.leaf), 0)

    def test_trailing_sidecar_beyond_a_short_prefix_withholds_the_span(self):
        """A Flash-Next Mamba snapshot covers only the chain end: with the
        KV span settled short, the snapshot boundary lies beyond the agreed
        prefix and the backend cannot serve that prefix, so the whole span
        is withheld rather than crediting the partial prefix."""
        operation_id = self._track_backup_without_worker()
        mamba = PoolTransfer(
            name=PoolName.MAMBA,
            keys=[self.chain[-1]],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        result = PoolTransferResult(
            kv_hit_pages=_PAGES, extra_pool_hit_pages={PoolName.MAMBA.value: 1}
        )
        with self.assertLogs(_CACHE_LOGGER, level="WARNING") as logs:
            self._drain_one_tracked_ack(
                operation_id,
                STORAGE_BATCH_SIZE,  # the first KV batch landed, the second failed
                pool_transfers=[mamba],
                pool_storage_result=result,
            )
        # Settled at zero, not at the 128-page KV prefix: the trailing
        # state's proved boundary is the chain end.
        self.assertEqual(self._backuped_tokens(), [0])
        self.assertEqual(self._shortfall_tokens(), [_PAGES * self.cfg.page_size])
        self.assertTrue(any("wrote 0 of" in line for line in logs.output))
        self.assertEqual(self.cache._backup_requested_tokens, {})
        self.assertEqual(_host_lock_ref(self.cache, self.leaf), 0)

    def test_trailing_sidecar_at_the_end_of_a_whole_span_credits_normally(self):
        """The withhold is boundary-scoped: a full-span write whose chain-end
        snapshot landed credits whole."""
        operation_id = self._track_backup_without_worker()
        mamba = PoolTransfer(
            name=PoolName.MAMBA,
            keys=[self.chain[-1]],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        result = PoolTransferResult(
            kv_hit_pages=_PAGES, extra_pool_hit_pages={PoolName.MAMBA.value: 1}
        )
        self._drain_one_tracked_ack(
            operation_id,
            _PAGES * self.cfg.page_size,
            pool_transfers=[mamba],
            pool_storage_result=result,
        )
        self.collector.log_storage_backup_failed_tokens.assert_not_called()


class TestStorageBackupSettlementPagedKeys(_SettlementCase):
    """page_size 4: the agreed token count is page-aligned and settled in
    pages of the hash chain."""

    cfg = _CFG_PAGED

    def test_short_write_settles_in_pages(self):
        self._settle_short_write(budget=1)
        # tokens, not pages: 128 pages of 4 tokens vs a 172-page tail.
        self.assertEqual(self._backuped_tokens(), [STORAGE_BATCH_SIZE * 4])
        self.assertEqual(self._shortfall_tokens(), [_TAIL * 4])


class TestBufferModeBeliefSlicing(unittest.TestCase):
    """The buffer-mode ack believes only the written prefix: an un-backed
    tail must stay out of the existence cache, or admission skips its write
    and the storage chain keeps a permanent hole."""

    def _pipeline(self, cache, page_size):
        from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline

        cache.token_to_kv_pool_allocator = mock.Mock()
        cache.token_to_kv_pool_allocator.get_kvcache.return_value.size = 1 << 20
        pipeline = BufferModePipeline(
            cache=cache, swa_window_pages=0, write_backlog_cap=1 << 20
        )
        cache.buffer_pipeline = pipeline
        return pipeline

    def _entry(self, pipeline, hashes, span_tokens):
        from sglang.srt.mem_cache.buffer_mode.pipeline import (
            _UnifiedBackupIntent,
            _UnifiedBufferBackupEntry,
        )

        node = mock.Mock(id=5, hash_value=list(hashes))
        intent = _UnifiedBackupIntent(
            node=node,
            node_id=node.id,
            hash_values=list(hashes),
            key=RadixKey(array("q")),
        )
        entry = _UnifiedBufferBackupEntry(
            intent=intent,
            host_indices=torch.arange(span_tokens),
            aux_xfers=[],
            lock_params=DecLockRefParams(),
        )
        pipeline.write_staged_tokens_ = span_tokens
        pipeline.ongoing_backup[77] = entry
        for h in hashes:
            pipeline.inflight_backup_hashes[h] = 1
        return entry

    def _cache_stub(self):
        from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
            StorageExistenceCache,
        )

        cache = mock.Mock()
        cache.storage_existence_cache = StorageExistenceCache()
        cache.enable_storage_metrics = False
        cache.tree_core.node_by_id.return_value = mock.Mock()
        return cache

    def _settle(self, written_pages):
        # Import for the module load itself (buffer_mode registration); the
        # name is unused here because self._pipeline() builds the object.
        from sglang.srt.mem_cache.buffer_mode.pipeline import (  # noqa: F401
            BufferModePipeline,
        )

        hashes = [f"h{i}" for i in range(_PAGES)]
        cache = self._cache_stub()
        pipeline = self._pipeline(cache, page_size=1)
        self._entry(pipeline, hashes, _PAGES)
        pipeline.finish_storage_write_ack(77, written_pages=written_pages)
        return cache, pipeline, hashes

    def test_short_write_believes_only_the_written_prefix(self):
        cache, pipeline, hashes = self._settle(STORAGE_BATCH_SIZE)
        beliefs = cache.storage_existence_cache
        self.assertTrue(beliefs.contains_all(PoolName.KV, hashes[:STORAGE_BATCH_SIZE]))
        self.assertFalse(beliefs.contains(PoolName.KV, hashes[STORAGE_BATCH_SIZE]))
        self.assertFalse(beliefs.contains_all(PoolName.KV, hashes))
        self.assertEqual(pipeline.write_staged_tokens_, 0)
        self.assertEqual(pipeline.ongoing_backup, {})
        self.assertEqual(pipeline.inflight_backup_hashes, {})

    def test_full_write_believes_the_whole_chain(self):
        cache, pipeline, hashes = self._settle(_PAGES)
        self.assertTrue(cache.storage_existence_cache.contains_all(PoolName.KV, hashes))

    def test_write_without_a_count_believes_everything(self):
        cache, pipeline, hashes = self._settle(None)
        self.assertTrue(cache.storage_existence_cache.contains_all(PoolName.KV, hashes))

    def test_the_drain_feeds_the_written_prefix_into_the_pipeline(self):
        """End to end on a real cache: the drain's agreed token count reaches
        finish_storage_write_ack as whole written pages."""
        cleanup = contextlib.ExitStack()
        try:
            storage_dir = tempfile.mkdtemp(prefix="hicache-backup-settle-")
            cleanup.callback(shutil.rmtree, storage_dir, ignore_errors=True)
            cache, allocator, _ = _build_cache(cleanup, storage_dir=storage_dir)
            leaf = _insert_span(cache, allocator, _PAGES)
            chain = cache.tree_core.get_hash_values(leaf)
            pipeline = mock.Mock()
            entry = mock.Mock()
            entry.intent.hash_values = list(chain)
            pipeline.ongoing_backup = {77: entry}
            cache.buffer_pipeline = pipeline
            cc = cache.cache_controller
            cc.backup_skip = False
            cc.write_storage = mock.Mock(return_value=77)
            operation = StorageOperation(torch.arange(_PAGES), [])
            operation.id = 77
            operation.hash_value = list(chain)
            operation.completed_tokens = STORAGE_BATCH_SIZE
            cc.ack_backup_queue.put(operation)
            cache.drain_storage_control_queues_local()
            pipeline.finish_storage_write_ack.assert_called_once_with(
                77, written_pages=STORAGE_BATCH_SIZE
            )
        finally:
            cleanup.close()


class TestHybridSidecarFailureAccounting(unittest.TestCase):
    """A backup_skip rank writes no KV: its completed_tokens carries no KV
    evidence and it vouches for the whole span, so a failed rank-sharded
    sidecar must zero the span (un-backed) and say so."""

    def test_failed_sidecar_zeroes_the_span_and_is_logged(self):
        cc = HybridCacheController.__new__(HybridCacheController)
        cc.page_size = 2
        cc.backup_skip = True
        cc.storage_backend_type = "file"
        cc.storage_stop_event = threading.Event()
        # TP-sharded state: written on every rank even when KV is not.
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=["h0", "h1"])
        operation = mock.Mock(id=9, pool_transfers=[transfer], host_indices=None)
        operation.hash_value = ["h0", "h1"]
        operation.completed_tokens = 0
        cc.storage_backend = mock.Mock(
            batch_set_v2=mock.Mock(return_value={PoolName.MAMBA: [True, False]})
        )
        logger = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with self.assertLogs(logger, level="WARNING") as logs:
            cc._page_backup(operation)
        self.assertEqual(operation.completed_tokens, 0)
        self.assertIs(operation.sidecar_backed, False)
        self.assertTrue(any("sidecar span stays un-backed" in m for m in logs.output))

    def test_writer_rank_failed_sidecar_withholds_the_kv_span(self):
        """A writer rank whose KV batches all land but whose required
        trailing state comes back partial has no proved checkpoint either:
        the whole span is withheld, not just the sidecar."""
        cc = HybridCacheController.__new__(HybridCacheController)
        cc.page_size = 2
        cc.backup_skip = False
        cc.storage_backend_type = "file"
        cc.storage_stop_event = threading.Event()
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=["h0", "h1"])
        operation = mock.Mock(
            id=9,
            pool_transfers=[transfer],
            host_indices=torch.arange(4),
            prefix_keys=None,
        )
        operation.hash_value = ["h0", "h1"]
        operation.completed_tokens = 0
        cc.storage_backend = mock.Mock(
            batch_set_v2=mock.Mock(return_value={PoolName.MAMBA: [True, False]})
        )
        # The KV write itself succeeds for the whole span.
        cc.page_set_func = mock.Mock(return_value=True)
        logger = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with self.assertLogs(logger, level="WARNING"):
            cc._page_backup(operation)
        # The KV loop wrote 4 of 4 tokens; the incomplete trailing state
        # (the extra_pool_hit_pages restore contract requires >= 1 Mamba
        # page) withholds the span instead of reporting the KV progress.
        self.assertEqual(cc.page_set_func.call_count, 1)
        self.assertEqual(operation.completed_tokens, 0)
        self.assertIs(operation.sidecar_backed, False)


def _two_rank_settlement(rank, rendezvous_dir, skip_rank):
    try:
        _two_rank_settlement_inner(rank, rendezvous_dir, skip_rank)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise


def _two_rank_settlement_inner(rank, rendezvous_dir, skip_rank):
    """One rank's backend fails the second batch. With ``skip_rank`` rank 1
    is not the KV storage writer (replicated MLA KV: it writes nothing and
    acks with completed_tokens 0) and rank 0 is the failing writer; otherwise
    rank 1 fails its own write while rank 0 writes everything. Both ranks
    must settle the same prefix and count the same shortfall."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous_dir}/gloo",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    cleanup = contextlib.ExitStack()
    try:
        storage_dir = os.path.join(rendezvous_dir, f"rank{rank}")
        os.makedirs(storage_dir)
        cache, allocator, _ = _build_cache(cleanup, storage_dir=storage_dir)
        cache.tp_group = torch.distributed.group.WORLD
        cache.tp_world_size = 2
        cache.storage_metrics_collector = mock.Mock()
        cache.enable_storage_metrics = True
        cc = cache.cache_controller
        leaf = _insert_span(cache, allocator, _PAGES)
        chain = cache.tree_core.get_hash_values(leaf)
        failing_rank = 0 if skip_rank else 1
        backend = _FailingBatchBackend(
            cc.storage_backend,
            (
                chain[STORAGE_BATCH_SIZE : 2 * STORAGE_BATCH_SIZE]
                if rank == failing_rank
                else ()
            ),
            budget=None,
        )
        cc.storage_backend = backend
        writer = not (skip_rank and rank == 1)
        if not writer:
            cc.backup_skip = True
        writes = mock.Mock(side_effect=cc.write_storage)
        cc.write_storage = writes
        _backup_to_host(cache, leaf)
        assert len(cache.ongoing_backup) == 1
        assert _host_lock_ref(cache, leaf) == 1

        for step in range(5000):
            # The rank-agreed drain: both ranks reduce the same queue counts
            # and pair the acks by position, so the async backup worker cannot
            # let one rank drain ahead of the other.
            cache.check_hicache_events()
            # The in-flight operation ids and every enqueued span must match
            # on both ranks after every drain: the ack drain pairs
            # operations by position.
            snapshot = (sorted(cache.ongoing_backup), _write_spans(writes))
            peers = [None, None]
            torch.distributed.all_gather_object(peers, snapshot)
            assert peers[0] == peers[1], (step, peers)
            settled = torch.tensor([int(not cache.ongoing_backup)])
            torch.distributed.all_reduce(settled, op=torch.distributed.ReduceOp.MIN)
            if settled.item():
                break
            time.sleep(0.01)
        else:
            raise AssertionError("the storage backups did not settle")

        collector = cache.storage_metrics_collector
        outcome = (
            _write_spans(writes),
            [
                c.args[0]
                for c in collector.log_storage_backup_failed_tokens.call_args_list
            ],
            _host_lock_ref(cache, leaf),
            dict(cache._backup_requested_tokens),
        )
        peers = [None, None]
        torch.distributed.all_gather_object(peers, outcome)
        # Same settlement on both ranks: nothing re-enqueued, the shortfall
        # counted once from the agreed prefix, the lock released.
        assert peers[0] == peers[1], peers
        assert outcome == ([(_PAGES, _PAGES)], [_TAIL], 0, {}), outcome
        # Backed-up tokens are what this rank wrote of the agreed prefix: the
        # non-writer wrote nothing, every writer the agreed first batch.
        assert [c.args[0] for c in collector.log_backuped_tokens.call_args_list] == [
            STORAGE_BATCH_SIZE if writer else 0
        ]
        assert backend.failed_batches == (1 if rank == failing_rank else 0)
        if not writer:
            # The non-writer vouched for the whole span but stored nothing.
            assert backend.batch_exists(chain) == 0
        # (No disk-shape assert for the writers: the file backend's set()
        # may have written pages of a failed batch before failing; the
        # settlement, not the file count, is what must agree.)
        cache.sanity_check()
    finally:
        cleanup.close()
        torch.distributed.destroy_process_group()


class TestTwoRankSettlement(unittest.TestCase):
    def _spawn(self, skip_rank):
        with tempfile.TemporaryDirectory(prefix="hicache-backup-settle-") as directory:
            torch.multiprocessing.spawn(
                _two_rank_settlement, args=(directory, skip_rank), nprocs=2, join=True
            )

    def test_rank_local_failure_settles_both_ranks_at_the_agreed_prefix(self):
        self._spawn(skip_rank=False)

    def test_non_writer_rank_vouches_for_the_span(self):
        self._spawn(skip_rank=True)


if __name__ == "__main__":
    unittest.main()
