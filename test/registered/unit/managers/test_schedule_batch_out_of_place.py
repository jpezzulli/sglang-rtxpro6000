import dataclasses
import types
import unittest
from array import array
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import schedule_batch  # noqa: E402
from sglang.srt.managers.schedule_batch import (  # noqa: E402
    Req,
    ScheduleBatch,
    split_cached_prefix_by_tier,
)
from sglang.srt.managers.scheduler_components.output_streamer import (  # noqa: E402
    SchedulerOutputStreamer,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

AUTO_FILL_EXCLUDED_FIELDS = ["reqs"]


class TestCachedPrefixTierAttribution(unittest.TestCase):
    def test_split_cached_prefix_by_tier(self):
        cases = [
            # Legacy: no span start — storage clamped into the host hit.
            (
                {"prefix_len": 100, "host_hit_len": 70, "storage_hit_len": 20},
                (30, 50, 20),
            ),
            # Truncated FILE range: span starts at/after the admitted prefix.
            (
                {
                    "prefix_len": 80,
                    "host_hit_len": 50,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (30, 50, 0),
            ),
            # Successful restore, evicted FILE tail clipped by prefix_len.
            (
                {
                    "prefix_len": 90,
                    "host_hit_len": 60,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (30, 50, 10),
            ),
            # Buffer-mode staging: the materialized host hit IS storage.
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 70,
                    "storage_hit_len": 70,
                    "host_hit_is_storage": True,
                },
                (30, 0, 70),
            ),
            # Declined load-back with a nonzero GPU match: the FILE span
            # never entered the admitted prefix; the GPU match stays device.
            (
                {
                    "prefix_len": 64,
                    "host_hit_len": 0,
                    "storage_hit_len": 64,
                    "storage_hit_start": 64,
                },
                (64, 0, 0),
            ),
            # Warm GPU overlap with a declined load-back: the stale span
            # overlaps the already-warm prefix, but nothing materialized,
            # so the overlap stays device (zero transfer, zero FILE).
            (
                {
                    "prefix_len": 96,
                    "host_hit_len": 0,
                    "storage_hit_len": 64,
                    "storage_hit_start": 64,
                },
                (96, 0, 0),
            ),
            # Mamba-only successful restore: init_load_back re-surfaced the
            # device-resident FULL span (completed FULL transfer zero, so
            # host_loaded_length is zero), which credits no KV host/FILE hit.
            (
                {
                    "prefix_len": 128,
                    "host_hit_len": 0,
                    "storage_hit_len": 64,
                    "storage_hit_start": 64,
                },
                (128, 0, 0),
            ),
            # Genuine restore of the whole FILE span (still host-backed).
            (
                {
                    "prefix_len": 128,
                    "host_hit_len": 64,
                    "storage_hit_len": 64,
                    "storage_hit_start": 64,
                },
                (64, 0, 64),
            ),
            # Mixed range: only the tail materialized through host; the
            # span's device-resident head stays a device hit.
            (
                {
                    "prefix_len": 128,
                    "host_hit_len": 32,
                    "storage_hit_len": 64,
                    "storage_hit_start": 64,
                },
                (96, 0, 32),
            ),
            # Staged FILE range spliced onto a device prefix (buffer mode).
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 0,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                    "host_hit_is_storage": True,
                },
                (80, 0, 20),
            ),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                self.assertEqual(split_cached_prefix_by_tier(**kwargs), expected)


class TestPerRequestTierLogging(unittest.TestCase):
    """The optional per-request timing log reports the cache tiers behind the
    total it already reported, from the same authoritative state the API's
    ``cached_tokens_details`` publishes."""

    _OUTPUT_STREAMER = "sglang.srt.managers.scheduler_components.output_streamer"

    def _req(self, **state) -> Req:
        req = Req("rid", "", array("q", range(16)), SamplingParams())
        req.cached_tokens = req.cached_tokens_device = 60
        for name, value in state.items():
            setattr(req, name, value)
        return req

    def _fields(self, **state) -> str:
        backend = state.pop("backend", None)
        return self._req(**state).cached_tier_log_fields(backend)

    def test_a_hit_on_every_tier_is_reported_by_tier(self):
        self.assertEqual(
            self._fields(
                cached_tokens_device=10,
                cached_tokens_host=20,
                cached_tokens_storage=30,
                storage_hit_length=30,
                backend="HiCacheFile",
            ),
            ", cached_device_len=10, cached_host_len=20, cached_storage_len=30,"
            " storage_backend=HiCacheFile",
        )

    def test_a_cache_hit_that_restored_nothing_reports_no_tiers(self):
        # Nothing cached at all, and a device-only hit (no HiCache at all): the
        # total alone is the whole truth, so the line stays as it was.
        self.assertEqual(self._fields(), "")
        self.assertEqual(self._fields(backend="HiCacheFile"), "")

    def test_a_loaded_span_the_prefix_does_not_reach_reports_its_shortfall(self):
        """An L3 prefetch that loaded tokens the admitted prefix never used is a
        fetched-but-unused hit, not a restore."""
        self.assertEqual(
            self._fields(cached_tokens_device=60, storage_hit_length=20),
            ", cached_device_len=60, cached_host_len=0, cached_storage_len=0,"
            " storage_loaded_len=20",
        )
        self.assertIn(
            " storage_loaded_len=20",
            self._fields(
                cached_tokens_host=20,
                cached_tokens_storage=10,
                storage_hit_length=20,
            ),
        )
        # The loaded count is not frozen with a retraction's first-attempt split,
        # so a retracted request claims no shortfall it cannot attribute.
        self.assertNotIn(
            "storage_loaded_len",
            self._fields(
                cached_tokens_host=20,
                cached_tokens_storage=10,
                storage_hit_length=500,
                retracted_stain=True,
            ),
        )

    def test_the_tier_detail_extends_the_existing_prefix(self):
        req = self._req(cached_tokens_device=55, cached_tokens_host=5)
        with self.assertLogs(schedule_batch.logger, level="INFO") as captured:
            req.log_time_stats("HiCacheFile")
        [line] = captured.output
        # The new keys append inside the existing parentheses, after the last
        # field the line has always ended with, so old readers still match.
        self.assertIn(
            "ReqTimeStats(rid=rid, input_len=16, cached_input_len=60,"
            " output_len=0, attempts=0, type=",
            line,
        )
        self.assertIn(
            ", cached_device_len=55, cached_host_len=5, cached_storage_len=0,"
            " storage_backend=HiCacheFile):",
            line,
        )

    def test_the_streamer_names_only_an_attached_backend(self):
        for backend, attached, expected in (
            ("HiCacheFile", True, "HiCacheFile"),
            ("HiCacheFile", False, None),
        ):
            with self.subTest(attached=attached):
                reported = []
                streamer = types.SimpleNamespace(
                    ps=types.SimpleNamespace(attn_tp_rank=0),
                    _get_storage_backend_type=lambda: backend,
                    enable_hicache_storage=lambda: attached,
                )
                req = types.SimpleNamespace(
                    finished=lambda: True, log_time_stats=reported.append
                )
                with patch(
                    f"{self._OUTPUT_STREAMER}.get_observability",
                    return_value=types.SimpleNamespace(
                        enable_request_time_stats_logging=True
                    ),
                ):
                    SchedulerOutputStreamer._maybe_log_time_stats(streamer, req=req)
                self.assertEqual(reported, [expected])


def make_schedule_batch(bs: int, **overrides) -> ScheduleBatch:
    batch = ScheduleBatch(reqs=overrides.pop("reqs"))
    for field in dataclasses.fields(ScheduleBatch):
        name = field.name
        if name in overrides or name in AUTO_FILL_EXCLUDED_FIELDS:
            continue
        annotation = str(field.type)
        if "List" in annotation or "list[" in annotation:
            setattr(batch, name, [f"{name}-{i}" for i in range(bs)])
        elif "Tensor" in annotation:
            setattr(batch, name, torch.arange(bs, dtype=torch.int64))
    for name, value in overrides.items():
        setattr(batch, name, value)
    return batch


def _snapshot_mutable_fields(batch):
    snapshot = []
    for field in dataclasses.fields(batch):
        value = getattr(batch, field.name, None)
        if isinstance(value, MagicMock):
            continue
        if isinstance(value, list):
            snapshot.append((field.name, value, list(value)))
        elif isinstance(value, torch.Tensor):
            snapshot.append((field.name, value, value.clone()))
    return snapshot


def _assert_snapshot_not_mutated(test_case, snapshot):
    for name, obj, value_copy in snapshot:
        if isinstance(obj, list):
            test_case.assertEqual(obj, value_copy, f"field {name} was mutated in place")
        else:
            test_case.assertTrue(
                torch.equal(obj, value_copy), f"field {name} was mutated in place"
            )


class _FakeReq:
    def __init__(self, rid, origin_len, output_len):
        self.rid = rid
        self.origin_input_ids = list(range(origin_len))
        self.output_ids = list(range(output_len))
        self.full_untruncated_fill_ids = list(range(origin_len + output_len))
        self.extend_range = None

    def _refresh_fill_ids(self):
        self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids

    def set_extend_range(self, start, end):
        self.extend_range = Range(start, end)


class TestMergeBatchOutOfPlace(unittest.TestCase):
    def test_merge_batch_rebinds_lists_without_mutating_either_side(self):
        """merge_batch must build new list objects; no field of either side may be mutated in place."""
        self_batch = make_schedule_batch(
            2,
            reqs=[types.SimpleNamespace(rid="a"), types.SimpleNamespace(rid="b")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=True,
            top_logprobs_nums=[1, 2],
            token_ids_logprobs=[[10], [20]],
        )
        other_batch = make_schedule_batch(
            1,
            reqs=[types.SimpleNamespace(rid="c")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=True,
            top_logprobs_nums=[3],
            token_ids_logprobs=[[30]],
        )

        self_reqs_before = self_batch.reqs
        self_top_before = self_batch.top_logprobs_nums
        self_snapshot = _snapshot_mutable_fields(self_batch)
        other_snapshot = _snapshot_mutable_fields(other_batch)

        self_batch.merge_batch(other_batch)

        self.assertEqual([r.rid for r in self_batch.reqs], ["a", "b", "c"])
        self.assertEqual(self_batch.top_logprobs_nums, [1, 2, 3])
        self.assertEqual(self_batch.token_ids_logprobs, [[10], [20], [30]])
        self.assertIsNot(self_batch.reqs, self_reqs_before)
        self.assertIsNot(self_batch.top_logprobs_nums, self_top_before)
        _assert_snapshot_not_mutated(self, self_snapshot)
        _assert_snapshot_not_mutated(self, other_snapshot)


class TestMixWithRunningOutOfPlace(unittest.TestCase):
    def test_mix_with_running_rebinds_extend_fields_without_mutating_either_side(self):
        """mix_with_running must append via rebound lists; no field of either side may be mutated in place."""
        extend_batch = make_schedule_batch(
            2,
            reqs=[types.SimpleNamespace(rid="e1"), types.SimpleNamespace(rid="e2")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=False,
            forward_mode=ForwardMode.EXTEND,
            enable_overlap=False,
            is_prefill_only=True,
            out_cache_loc=torch.arange(6, dtype=torch.int64),
            prefix_lens=[0, 0],
            extend_lens=[3, 3],
            extend_num_tokens=6,
            extend_logprob_start_lens=[0, 0],
        )
        running_batch = make_schedule_batch(
            1,
            reqs=[_FakeReq("r1", origin_len=4, output_len=2)],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=False,
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=torch.arange(6, 7, dtype=torch.int64),
        )

        extend_prefix_before = extend_batch.prefix_lens
        extend_lens_before = extend_batch.extend_lens
        extend_snapshot = _snapshot_mutable_fields(extend_batch)
        running_snapshot = _snapshot_mutable_fields(running_batch)

        extend_batch.mix_with_running(running_batch)

        self.assertEqual(extend_batch.forward_mode, ForwardMode.MIXED)
        self.assertIs(extend_batch.mix_running_indices, running_batch.req_pool_indices)
        self.assertEqual([r.rid for r in extend_batch.reqs], ["e1", "e2", "r1"])
        self.assertTrue(
            torch.equal(extend_batch.out_cache_loc, torch.arange(7, dtype=torch.int64))
        )
        # delta is -1 without overlap: 4 origin + 2 output - 1
        self.assertEqual(extend_batch.prefix_lens, [0, 0, 5])
        self.assertEqual(extend_batch.extend_lens, [3, 3, 1])
        self.assertEqual(extend_batch.extend_num_tokens, 7)
        self.assertEqual(extend_batch.extend_logprob_start_lens, [0, 0, 0])
        self.assertFalse(extend_batch.is_prefill_only)
        self.assertIsNot(extend_batch.prefix_lens, extend_prefix_before)
        self.assertIsNot(extend_batch.extend_lens, extend_lens_before)
        _assert_snapshot_not_mutated(self, extend_snapshot)
        _assert_snapshot_not_mutated(self, running_snapshot)


class TestPrepareEncoderInfoExtendOutOfPlace(unittest.TestCase):
    def test_prepare_encoder_info_extend_rebinds_lens_without_mutating_old_lists(self):
        """prepare_encoder_info_extend must strip encoder tokens via rebound lists; old list objects stay intact."""
        req_with_image = types.SimpleNamespace(
            rid="img",
            multimodal_inputs=types.SimpleNamespace(num_image_tokens=2),
            prefix_indices=[],
            extend_range=Range(0, 5),
            logprob_start_len=0,
        )
        req_text_only = types.SimpleNamespace(
            rid="txt",
            multimodal_inputs=None,
            prefix_indices=[],
            extend_range=Range(0, 4),
            logprob_start_len=0,
        )
        batch = make_schedule_batch(
            2,
            reqs=[req_with_image, req_text_only],
            device="cpu",
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.arange(9, dtype=torch.int64),
            prefix_lens=[0, 0],
            extend_lens=[5, 4],
            extend_num_tokens=9,
            extend_logprob_start_lens=[0, 0],
            extend_input_logprob_token_ids=torch.arange(9, dtype=torch.int64),
        )

        prefix_before = batch.prefix_lens
        extend_before = batch.extend_lens
        logprob_start_before = batch.extend_logprob_start_lens
        snapshot = _snapshot_mutable_fields(batch)

        batch.prepare_encoder_info_extend(
            input_ids=[array("q", range(5)), array("q", range(4))],
            seq_lens=[5, 4],
        )

        self.assertEqual(batch.encoder_lens_cpu, [2, 0])
        self.assertEqual(batch.encoder_cached, [False, True])
        self.assertEqual(batch.extend_lens, [3, 4])
        self.assertEqual(batch.prefix_lens, [0, 0])
        self.assertEqual(batch.extend_num_tokens, 7)
        self.assertTrue(
            torch.equal(batch.out_cache_loc, torch.arange(2, 9, dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(batch.encoder_out_cache_loc, torch.arange(2, dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(batch.seq_lens_cpu, torch.tensor([3, 4], dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(
                batch.extend_input_logprob_token_ids,
                torch.arange(2, 9, dtype=torch.int64),
            )
        )
        self.assertEqual(batch.extend_logprob_start_lens, [0, 0])
        self.assertIsNot(batch.prefix_lens, prefix_before)
        self.assertIsNot(batch.extend_lens, extend_before)
        self.assertIsNot(batch.extend_logprob_start_lens, logprob_start_before)
        _assert_snapshot_not_mutated(self, snapshot)


if __name__ == "__main__":
    unittest.main()
