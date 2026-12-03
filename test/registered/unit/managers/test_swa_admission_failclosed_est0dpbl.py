"""est-0dpbl: engine-level qualification of the fail-closed SWA admission patch.

Hunk A charges a chunked request's OWN pending SWA host load-back
(_swa_reserved_tokens(0, _swa_new_tokens(req), req.swa_host_hit_length)) at the
chunked-resume gate in PrefillAdder.add_chunked_req; hunk B re-gates the planned
chunk against the LIVE swa pool after the waiting loop in
Scheduler._get_new_batch_prefill_raw (cross-request init_load_backs land in
between). The uncharged gate is the field escape of 2026-10-27 (est-euu5y) and
2026-11-16T14:03:54Z (this row): RuntimeError "Prefill out of memory" -> SIGQUIT
-> kill_process_tree -> exit 137.

Everything executed here is shipped source: the real PrefillAdder, the real
Scheduler._get_new_batch_prefill_raw, and REAL cache/allocator objects
(SWARadixCache + SWATokenToKVPoolAllocator + SWAKVPool + ReqToTokenPool, built
like test/registered/unit/mem_cache/test_swa_unittest.py). No offline model.
The single fixture seam is _SWARadixLoadBack.init_load_back: it performs the
real device allocation a load-back is (an H2D copy does not change accounting);
the serving class implements the same seam in
unified_radix_cache.py:2634 (init_load_back -> tree_core.load_back).

Numbers mirror the 2026-11-16T14:03:54Z field dump (alloc 64b63440):
page 64; escaping admission 209,361 tokens with its whole 204,544-token prefix
on host (device=0); planned chunk 4,096; allocator at failure: swa available
3,072 + evictable 0 while full KV had 122,624 — SWA governs, full is ample.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.schedule_batch import Range, Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.swa_radix_cache import SWARadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# Field-dump constants (est-0dpbl, 2026-11-16T14:03:54Z)
PAGE = 64
WINDOW = 2048            # unit-fixture sliding window (serving: 34,304; not load-bearing)
HH = 204_544             # escaping request: whole-prefix host hit (device=0)
INPUT_LEN = 209_361      # escaping request length
CHUNK = 4096             # chunked_prefill_size at the crash
FULL_TOTAL = 32768       # full-KV pool: generous — never the governor (field: 122,624 free)


class _SWARadixLoadBack(SWARadixCache):
    """Real SWARadixCache plus the production init_load_back device-allocation
    semantics (base_prefix_cache.init_load_back is abstract). The H2D copy the
    serving class also performs does not change slot accounting, which is all
    the admission gates read."""

    def init_load_back(self, params: InitLoadBackParams):
        n = params.host_hit_length
        a = self.token_to_kv_pool_allocator
        if self.page_size == 1:
            indices = a.alloc(n)  # swa.py:188 asserts page_size == 1
        else:
            # Production page>1 seam, CPU-capable form: the paged sub-allocators'
            # page-aligned alloc (allocator/paged.py:149-169, pure torch; the
            # serving triton alloc_extend_kernel has no driver on a CPU-only
            # box). Identical slot accounting for a page-multiple prefix-0
            # allocation: num_new_pages consumed from BOTH pools, mapping set —
            # which is all the admission gates read.
            full_idx = a.full_attn_allocator.alloc(n)
            swa_idx = a.swa_attn_allocator.alloc(n)
            assert full_idx is not None and swa_idx is not None
            a.set_full_to_swa_mapping(full_idx, swa_idx)
            indices = full_idx
        assert indices is not None, "fixture load-back found no room"
        return indices, params.req.last_node


def _build_swa_stack(swa_total: int):
    dtype = torch.bfloat16
    device = torch.device("cpu")
    head_num, head_dim, num_layers, global_interval = 8, 128, 24, 4
    full_ids = list(range(0, num_layers, global_interval))
    swa_ids = [i for i in range(num_layers) if i not in set(full_ids)]
    req_to_token_pool = ReqToTokenPool(
        size=8, max_context_len=1 << 18, device=device, enable_memory_saver=False
    )
    kv_pool = SWAKVPool(
        size=FULL_TOTAL,
        size_swa=swa_total,
        page_size=PAGE,
        dtype=dtype,
        head_num=head_num,
        head_dim=head_dim,
        swa_attention_layer_ids=swa_ids,
        full_attention_layer_ids=full_ids,
        device=device,
    )
    allocator = SWATokenToKVPoolAllocator(
        size=FULL_TOTAL,
        size_swa=swa_total,
        page_size=PAGE,
        dtype=dtype,
        device=device,
        kvcache=kv_pool,
        need_sort=False,
    )
    tree = _SWARadixLoadBack(
        params=CacheInitParams(
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            disable=False,
            is_eagle=False,
            sliding_window_size=WINDOW,
            enable_kv_cache_events=False,
        ),
    )
    return tree, allocator, req_to_token_pool


def _swa_alloc(allocator, need_size):
    """Page-aligned SWA-pool alloc (mirrors test_swa_unittest._swa_alloc)."""
    assert need_size % allocator.page_size == 0
    full_indices = allocator.full_attn_allocator.alloc(need_size)
    swa_indices = allocator.swa_attn_allocator.alloc(need_size)
    assert full_indices is not None and swa_indices is not None
    allocator.full_to_swa_index_mapping[full_indices] = swa_indices
    return full_indices


def _swa_free(allocator, indices):
    allocator.full_attn_allocator.free(indices)
    allocator.swa_attn_allocator.free(allocator.full_to_swa_index_mapping[indices])


def _make_chunked_req(swa_host_hit=0):
    req = Req(
        rid="est0dpbl-chunked",
        origin_input_text="",
        origin_input_ids=array("q", range(INPUT_LEN)),
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    req.prefix_indices = torch.zeros(0, dtype=torch.int64)  # field shape: device=0
    req.swa_host_hit_length = swa_host_hit
    req.full_untruncated_fill_ids = array("q", range(INPUT_LEN))
    req.extend_range = None
    req.output_ids = array("q")
    return req


def _make_drain_req(host_hit, fresh=PAGE, swa_host_hit=WINDOW):
    """A waiting request whose prefix is on host: at the charged waiting gate its
    SWA-window charge (swa_host_hit) is smaller than what its load-back occupies
    in the coupled SWA slots (whole host hit, 1:1 mapping) — the tombstone/
    windowed-hit asymmetry the field instances showed (11-17: host_hit
    9,792-97,088 admissions landing while SWA headroom governed the chunk)."""
    req = Req(
        rid="est0dpbl-drain",
        origin_input_text="",
        origin_input_ids=array("q", range(host_hit + fresh)),
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    req.output_ids = array("q")
    req._est = (host_hit, swa_host_hit)

    orig = req.init_next_round_input

    def _init(tree_cache=None, **kw):
        orig(tree_cache=tree_cache, **kw)
        req.host_hit_length, req.swa_host_hit_length = req._est

    req.init_next_round_input = _init
    return req


class _Base(CustomTestCase):
    SWA_TOTAL = 4160  # gate-time live SWA (field pass)

    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        rc.reset_context()
        ctx = rc.publish(ServerArgs(model_path="dummy"), role="test")
        ctx.override("test", pp_max_micro_batch_size=64)
        self.tree, self.allocator, self.req_pool = _build_swa_stack(self.SWA_TOTAL)
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL)

    def tearDown(self):
        rc.reset_context()

    def _adder(self, **over):
        kwargs = dict(
            page_size=PAGE,
            tree_cache=self.tree,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=ScheduleBatch(reqs=[]),
            new_token_ratio=1.0,
            rem_input_tokens=1 << 20,
            rem_chunk_tokens=CHUNK,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )
        kwargs.update(over)
        return PrefillAdder(**kwargs)

    def _scheduler(self, chunked, waiting):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_hierarchical_cache = False
        s.enable_priority_preemption = False
        s.is_hybrid_swa = True
        s.waiting_queue = waiting
        s.chunked_req = chunked
        s.min_free_slots_delayer = None
        s.policy = Mock()
        s.enable_dynamic_chunking = False
        s.chunked_prefill_size = CHUNK
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.page_size = PAGE
        s.tree_cache = self.tree
        s.token_to_kv_pool_allocator = self.allocator
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 64
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = DisaggregationMode.NULL
        s.enable_hicache_storage = False
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.server_args = Mock()
        s.req_to_token_pool = self.req_pool
        return s

    def _run_raw(self, s, running_batch):
        class _BatchBuilt(Exception):
            pass

        def capture(reqs, *a, **kw):
            # init_new's first positional is the can_run_list itself
            # (scheduler.py:3660) — a list, not the batch.
            raise _BatchBuilt(list(reqs))

        with (
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            try:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
            except _BatchBuilt as built:
                return built.args[0]
        return None  # no batch formed (park / purge-empty path)


class TestHunkAChunkGate(_Base):
    """Hunk A: the chunked-resume gate must charge the request's own host hit."""

    def test_hunk_a_parks_whole_prefix_host_hit(self):
        # C-own field leg: charge = min(0+1, WINDOW) + PAGE + ceil_paged(204,544)
        # = 204,609 > 4,160 - 64  ->  PARK. Bare tree admits 4,096 (the escape).
        adder = self._adder()
        req = _make_chunked_req(swa_host_hit=HH)
        adder.add_chunked_req(req)
        self.assertNotIn(req, adder.can_run_list)
        self.assertIsNone(req.extend_range)  # stash-park contract: no planned range
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL)

    def test_hunk_a_still_admits_host_hit_free_chunk(self):
        adder = self._adder()
        req = _make_chunked_req(swa_host_hit=0)
        adder.add_chunked_req(req)
        self.assertIn(req, adder.can_run_list)
        # charge without host hit = 1 + 64 -> chunk capped at 4,160-65-64 = 4,031.
        # Bare tree (no charge at all) admits 4,096: this discriminates A alone.
        self.assertEqual(req.extend_range.length, self.SWA_TOTAL - 65 - PAGE)


class TestTailRegate(_Base):
    """Hunk B: after the waiting loop the planned chunk is re-clamped to the LIVE
    swa pool. Drives the real Scheduler._get_new_batch_prefill_raw with the real
    PrefillAdder; the drain is an A-3-shaped waiting request whose init_load_back
    lands and whose chunk-budget rejection follows (no rollback)."""

    SWA_TOTAL = 8320  # 130 pages: gate-time headroom so the drain passes its charged gate

    def test_cross_req_drain_shrinks_planned_chunk(self):
        chunked = _make_chunked_req(swa_host_hit=0)  # hh invisible at gate (field attribution)
        drain = _make_drain_req(host_hit=4352, swa_host_hit=2048)  # lands 4,352 slots
        s = self._scheduler(chunked, [drain])
        rb = ScheduleBatch(reqs=[])
        can_run = self._run_raw(s, rb)
        # A-3: the load-back is held even though the req was not admitted...
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL - 4352)
        # ...and the tail re-gate must see it: live 3,968 -> allowed 3,904.
        # Bare tree keeps the gate-time 4,096 (unallocatable: the field crash).
        self.assertIsNotNone(can_run)
        self.assertEqual(chunked.extend_range.length, (self.SWA_TOTAL - 4352 - PAGE) // PAGE * PAGE)
        # The escape at allocator level on bare: a 4,096+page alloc cannot be met.
        # On the patched tree the shrunk plan fits exactly.
        plan = chunked.extend_range.length + PAGE
        got = _swa_alloc(self.allocator, plan)
        self.assertIsNotNone(got)

    def test_tail_unpark_when_no_page_left(self):
        chunked = _make_chunked_req(swa_host_hit=0)
        drain = _make_drain_req(host_hit=self.SWA_TOTAL - PAGE, swa_host_hit=2048)
        s = self._scheduler(chunked, [drain])
        rb = ScheduleBatch(reqs=[])
        can_run = self._run_raw(s, rb)
        self.assertEqual(self.allocator.swa_available_size(), PAGE)
        # Tail allowed = (64 - 64) // 64 * 64 = 0 -> UNPARK: chunked req dropped
        # from this pass, ownership handed back to waiting_queue, chunked_req
        # cleared, plan reset. Bare: batch builds with a 4,096 chunk against 64
        # live slots (the field crash shape).
        self.assertIsNone(can_run)
        self.assertIsNone(s.chunked_req)
        self.assertEqual(chunked.extend_range.start, chunked.extend_range.end)
        # Ownership (maintainer review 2026-12-03): the resume pass had purged the
        # req from waiting_queue at first-chunk admission, so the unpark must
        # re-queue it — the req is queued exactly once, and no copy rides in the
        # dropped batch list.
        self.assertEqual(s.waiting_queue.count(chunked), 1)

    def test_tail_unpark_req_resumes_when_swa_capacity_returns(self):
        # Regression per maintainer review 2026-12-03: "add a regression that
        # verifies the request resumes after SWA capacity is available again".
        # Pass 1 parks via the tail re-gate (the drain's load-back lands every
        # SWA slot but one page). Pass 2 releases the drain's KV and re-runs the
        # real scheduler method on the SAME state: the requeued req must be
        # re-admitted from waiting_queue through the waiting loop's chunk branch,
        # resuming as the chunked_req with a planned chunk.
        chunked = _make_chunked_req(swa_host_hit=0)
        drain = _make_drain_req(host_hit=self.SWA_TOTAL - PAGE, swa_host_hit=2048)
        s = self._scheduler(chunked, [drain])
        rb = ScheduleBatch(reqs=[])
        self.assertIsNone(self._run_raw(s, rb))
        self.assertIsNone(s.chunked_req)
        self.assertEqual(s.waiting_queue.count(chunked), 1)
        # Resume state as the scheduler keeps it: earlier chunks' KV is
        # device-resident (prefix carried on the req; the resume pass calls
        # init_next_round_input() with no tree cache, so the prefix stands).
        # 12,288-token prompt, 4,096 prefilled — the pending tail exceeds one
        # chunk, so re-admission must take the chunk branch (fixture full pool
        # is 32,768; a zero-prefix 209k re-admission would legitimately
        # NO_TOKEN on the full gate).
        prefix = 4096
        chunked.prefix_indices = torch.zeros(prefix, dtype=torch.int64)
        chunked.full_untruncated_fill_ids = array("q", range(12288))
        chunked.origin_input_ids = array("q", range(12288))
        # Capacity returns: the drain's batch releases its KV (allocator-level
        # reset — the same accounting transition a real batch release walks).
        self.allocator.clear()
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL)
        s.waiting_queue = [chunked]
        can_run2 = self._run_raw(s, ScheduleBatch(reqs=[]))
        self.assertIsNotNone(can_run2)
        self.assertEqual(can_run2, [chunked])
        self.assertIs(s.chunked_req, chunked)
        # The fixture's radix tree holds no copy of the earlier chunks' KV (a
        # real resume re-matches the stashed prefix), so the chunk branch
        # re-plans from offset 0 — the resumption itself is the claim: the
        # parked req is out of waiting_queue, back in the batch, with a live
        # planned chunk.
        self.assertGreater(chunked.extend_range.length, 0)
        self.assertEqual(s.waiting_queue, [])  # ownership now with the scheduler

    def test_tail_guards_parked_chunk_with_room(self):
        # Field C-own through the real method: hunk A parks while the live pool
        # (post an already-landed load-back) still affords pages. The re-gate
        # must tolerate a parked chunk: extend_range is None (never planned) and
        # the req was never added to can_run_list.
        _swa_alloc(self.allocator, 1088)  # an earlier load-back landed this window
        chunked = _make_chunked_req(swa_host_hit=HH)
        s = self._scheduler(chunked, [])
        rb = ScheduleBatch(reqs=[])
        can_run = self._run_raw(s, rb)
        self.assertIsNone(can_run)
        self.assertIsNone(chunked.extend_range)  # park contract preserved, no attribute crash
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL - 1088)


class TestA3NoRollback(_Base):
    """A-3: an in-add init_load_back is NOT rolled back when the same-iteration
    gate later rejects; the patched gate must not double-charge it and must not
    leak it. (Worst case disclosed at QUALIFICATION.md §5; tested here on real
    allocator accounting.)"""

    def test_inadd_loadback_survives_gate_reject_without_leak(self):
        loaded = _swa_alloc(self.allocator, 1088)  # the in-add load-back's device alloc
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL - 1088)
        req = _make_chunked_req(swa_host_hit=HH)
        adder = self._adder()
        adder.add_chunked_req(req)
        self.assertNotIn(req, adder.can_run_list)  # PARK (needs hunk A)
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL - 1088)
        # Re-entering the gate next pass: same verdict, pool untouched (no
        # double-count of the same host hit).
        adder2 = self._adder()
        adder2.add_chunked_req(req)
        self.assertNotIn(req, adder2.can_run_list)
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL - 1088)
        # No leak: releasing the load-back returns the pool exactly.
        _swa_free(self.allocator, loaded)
        self.assertEqual(self.allocator.swa_available_size(), self.SWA_TOTAL)


if __name__ == "__main__":
    unittest.main()
