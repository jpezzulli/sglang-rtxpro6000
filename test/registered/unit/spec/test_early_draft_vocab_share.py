"""When the draft gets its hot-vocabulary weights (``SGLANG_PENNY_EARLY_DRAFT_SHARE``).

``EagleDraftWorker`` has always handed the draft its hot-vocabulary
embed/lm_head at the end of ``alloc_memory_pool`` -- after ``Scheduler``
measured free memory and sized the KV pool -- so the full BF16 tables the
transfer passes through (248,320 rows x hidden on Flash-Next, twice) are
charged against that capacity even though they are garbage as soon as the
selected rows are installed. The test cap is pinned explicitly here, so the
pool size is fixed and the transfer's timing is the only variable.

``SGLANG_PENNY_EARLY_DRAFT_SHARE`` (private dev flag, default off) runs the
same two methods, unchanged, at the end of draft construction instead: both
models are loaded there and ``Scheduler.init_memory_pools`` has not run yet,
so the transients are freed before sizing measures free memory.

These tests pin the ORDER and the exactly-once property, and that every other
shape keeps the order it always had. The transfer itself -- values and rowwise
FP8 scales selected together, TP shard boundaries, the logits-allgather
contract -- is pinned by ``test_online_fp8_lm_head_sharing.py`` and
``test_hot_vocab_shard_selection.py``, which this test does not duplicate: the
two methods are stubbed here by a call spy. CPU-only, stand-in self holding
the real methods (same harness style as those two files).
"""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.distributed.parallel_state_wrapper import ParallelState
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

QWEN_MTP_ARCH = "Qwen4ExpForCausalLMMTP"
TOKEN_MAP = "/fake/hot_map.json"
MAX_TOTAL_TOKENS = 8192
TARGET_VOCAB = 248_320
HOT_ROWS = 65_536


@pytest.fixture
def publish_config():
    """Publish the resolved config the eligibility check reads (bag, not
    ``server_args``), restored after the test."""
    installed = []

    def publish(**fields):
        override = get_context().override_server_args(**fields)
        installed.append(override)
        override.install()

    yield publish
    for override in reversed(installed):
        override.restore()


class _PoolSetup:
    """Stand-in draft ``TpModelWorker``: records that the draft pools were built."""

    def __init__(self, log):
        self._log = log

    def alloc_memory_pool(self, **kwargs):
        self._log.append("draft_pools")


class _Worker:
    """Stand-in self carrying only what the two real methods under test read."""

    _draft_vocab_shared_early = EagleDraftWorker._draft_vocab_shared_early
    _early_draft_share_eligible = EagleDraftWorker._early_draft_share_eligible
    _maybe_share_draft_vocab_early = EagleDraftWorker._maybe_share_draft_vocab_early
    alloc_memory_pool = EagleDraftWorker.alloc_memory_pool

    def __init__(self, *, ps=None, arch=None, algorithm=None):
        self.log = []
        self.ps = ps or ParallelState.trivial()
        self.speculative_algorithm = algorithm or SpeculativeAlgorithm.EAGLE
        self.draft_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    # A real hf_config carries a list here.
                    architectures=[QWEN_MTP_ARCH] if arch is None else arch
                )
            )
        )
        self.draft_worker = _PoolSetup(self.log)
        self.target_worker = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=TARGET_VOCAB)
        )
        self.hot_token_id = None

    # The call spies: what the transfer does is pinned elsewhere.
    def init_token_map(self):
        self.log.append("init_token_map")
        self.hot_token_id = torch.arange(HOT_ROWS)

    def init_lm_head(self):
        self.log.append("init_lm_head")


def _pool_setup(worker):
    worker.alloc_memory_pool(
        memory_pool_config=SimpleNamespace(),
        req_to_token_pool=SimpleNamespace(),
        token_to_kv_pool_allocator=SimpleNamespace(),
    )


def test_eligible_share_moves_the_transfer_before_pool_setup(publish_config):
    publish_config(max_total_tokens=MAX_TOTAL_TOKENS, speculative_token_map=TOKEN_MAP)
    worker = _Worker()

    with envs.SGLANG_PENNY_EARLY_DRAFT_SHARE.override(True):
        # What EagleDraftWorker.__init__ now ends with, before the scheduler
        # reaches init_memory_pools at all.
        worker._maybe_share_draft_vocab_early()
        assert worker.log == ["init_token_map", "init_lm_head"]
        assert worker._draft_vocab_shared_early is True

        _pool_setup(worker)
        # The transfer ran once: pool setup did not redo it.
        assert worker.log == ["init_token_map", "init_lm_head", "draft_pools"]

        _pool_setup(worker)
        assert worker.log == [
            "init_token_map",
            "init_lm_head",
            "draft_pools",
            "draft_pools",
        ]


def test_flag_off_keeps_the_late_order(publish_config, monkeypatch):
    publish_config(max_total_tokens=MAX_TOTAL_TOKENS, speculative_token_map=TOKEN_MAP)
    monkeypatch.delenv(envs.SGLANG_PENNY_EARLY_DRAFT_SHARE.name, raising=False)
    assert envs.SGLANG_PENNY_EARLY_DRAFT_SHARE.get() is False
    worker = _Worker()

    worker._maybe_share_draft_vocab_early()
    assert worker.log == []  # construction touches nothing

    _pool_setup(worker)
    assert worker.log == ["draft_pools", "init_token_map", "init_lm_head"]


# Every shape the experiment is not qualified for: the pair still lands after
# the draft pools, exactly as it did before the flag existed.
FULL_CONFIG = {"max_total_tokens": MAX_TOTAL_TOKENS, "speculative_token_map": TOKEN_MAP}


def _config_without(*keys):
    return {k: v for k, v in FULL_CONFIG.items() if k not in keys}


INELIGIBLE = [
    pytest.param(
        dict(ps=ParallelState.trivial(tp_size=2, attn_tp_size=2)), FULL_CONFIG, id="tp2"
    ),
    pytest.param(
        dict(ps=ParallelState.trivial(tp_size=1, attn_tp_size=2)),
        FULL_CONFIG,
        id="attn_tp2",
    ),
    pytest.param(dict(algorithm=SpeculativeAlgorithm.EAGLE3), FULL_CONFIG, id="eagle3"),
    pytest.param(dict(algorithm=SpeculativeAlgorithm.DFLASH), FULL_CONFIG, id="dflash"),
    pytest.param(
        dict(arch=["Qwen3NextForCausalLMMTP"]), FULL_CONFIG, id="other_mtp_arch"
    ),
    pytest.param(dict(arch=()), FULL_CONFIG, id="no_architectures"),
    # next-plain: EAGLE with no map shares the full head, nothing to move.
    pytest.param(dict(), _config_without("speculative_token_map"), id="no_map"),
    # Sizing was never pinned by the operator: the move is not what decides
    # the pool size here, so leave the order alone.
    pytest.param(dict(), _config_without("max_total_tokens"), id="unpinned_pool_size"),
    pytest.param(
        dict(),
        {**FULL_CONFIG, "max_total_tokens": 0},
        id="non_positive_max_total_tokens",
    ),
    # The target's real weights are committed only after pool sizing here.
    pytest.param(
        dict(),
        {**FULL_CONFIG, "startup_weight_load_mode": "overlap"},
        id="overlapped_startup_weight_load",
    ),
]


@pytest.mark.parametrize("case, config", INELIGIBLE)
def test_ineligible_shapes_keep_the_late_order(publish_config, case, config):
    publish_config(**config)
    worker = _Worker(**case)

    with envs.SGLANG_PENNY_EARLY_DRAFT_SHARE.override(True):
        assert worker._early_draft_share_eligible() is False
        worker._maybe_share_draft_vocab_early()
        assert worker.log == []
        assert worker._draft_vocab_shared_early is False

        _pool_setup(worker)
        assert worker.log == ["draft_pools", "init_token_map", "init_lm_head"]


def test_early_share_does_not_bypass_the_reject_sampling_vocab_check(publish_config):
    """Chain sampling still refuses a reduced draft vocab, moved or not."""
    publish_config(
        max_total_tokens=MAX_TOTAL_TOKENS,
        speculative_token_map=TOKEN_MAP,
        speculative_use_rejection_sampling=True,
    )
    worker = _Worker()

    with envs.SGLANG_PENNY_EARLY_DRAFT_SHARE.override(True):
        worker._maybe_share_draft_vocab_early()
        with pytest.raises(ValueError, match="share one vocab"):
            _pool_setup(worker)
