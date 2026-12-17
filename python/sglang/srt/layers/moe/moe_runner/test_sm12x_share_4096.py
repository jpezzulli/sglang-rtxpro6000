"""Offline checks for the private 4096 packed-target intermediate pool.

Runs on a CPU build of torch with no FlashInfer: the runner wrapper is loaded
from this file's own directory with stubs for the imports this path does not use,
and the donor's ``SM12xNvfp4Runner`` is stood up by :class:`FakeRunner`, which
caches scratch the way ``_native_workspace`` does (one tuple per ``(bucket,
hidden, m64)`` key for the life of the layer, a fresh metadata object with
``torch.empty`` ``q`` and zero-initialised ``sf`` on a miss, an M64 FC1 tile only
for the packed default at the qualified shape, and a refusal to allocate during
capture).  The two ``torch.cuda`` reads the pool makes -- the stream identity and
the capture flag -- are stood up by :class:`Cuda`.

What has to hold: 48 fixture layers of the qualified geometry come to one pair of
bytes; the route metadata stays layer-private and the pool holds nothing but that
pair, so the output each call gets is still the buffer the donor allocated for it;
a shape change does not disturb any of that; capture reuses the pointers its
warmup bound; and every control -- another bucket, the uncompressed dispatch, a
layer of another geometry, a second model (the draft worker), the switch off --
still owns its own scratch.

Run with ``python test_sm12x_share_4096.py``, or pytest.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import types
from unittest import mock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "models", "qwen4_exp.py")
)

# --- the exact bytes this is about -------------------------------------------
HIDDEN, INTER, EXPERTS, TOP_K = 2560, 640, 512, 10
ROWS = 4096
ROWS_WITH_ROUTING = ROWS * TOP_K  # padded routed rows in one 4096 bucket
#: flashinfer .../moe_fp4_fc1_act_q1.py::out_sf_shape, i.e.
#: ``compute_padded_offset(rows * top_k, experts, 128)`` rounded rows and one
#: E4M3 byte per 16-column group rounded up to the donor's 4-column scale tile:
#: ``(40960 + 512 * 127) // 128 * 128`` rows by ``ceil(40 / 4) * 4`` columns.
SF_SHAPE = (
    (ROWS_WITH_ROUTING + EXPERTS * (128 - 1)) // 128 * 128,
    math.ceil(math.ceil(INTER / 16) / 4) * 4,
)
Q_BYTES = ROWS_WITH_ROUTING * (INTER // 2)
SF_BYTES = SF_SHAPE[0] * SF_SHAPE[1]
PAIR_BYTES = Q_BYTES + SF_BYTES
ROUTE_META_BYTES = ROWS_WITH_ROUTING * 4 * 4  # 4 int32/fp32 maps of the routed rows
LAYERS = 48

# (q, sf, pair) bytes of the one dispatch this pools, as the launch reports them.
assert (Q_BYTES, SF_BYTES, PAIR_BYTES, SF_SHAPE) == (
    13107200,
    4239360,
    17346560,
    (105984, 40),
), (Q_BYTES, SF_BYTES, PAIR_BYTES, SF_SHAPE)


class Cuda:
    """``torch.cuda``'s two stream reads, for a launch with no GPU under it."""

    def __init__(self, stream=11, capturing=False):
        self.stream = stream
        self.capturing = capturing

    @property
    def cuda_stream(self):
        return self.stream

    def __enter__(self):
        here = self
        self._patches = [
            mock.patch.object(
                torch.cuda, "current_stream", lambda device=None: here
            ),
            mock.patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                lambda: here.capturing,
            ),
        ]
        for patch in self._patches:
            patch.start()
        return self

    def __exit__(self, *exc):
        for patch in self._patches:
            patch.stop()


class _Flag:
    def __init__(self, value=False):
        self._value = value

    def get(self):
        return self._value


def _stub(name: str, **attrs) -> types.ModuleType:
    if importlib.util.find_spec(name) is not None:
        return importlib.import_module(name)
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _load_wrapper():
    """Import the runner wrapper from this directory with its unused imports stubbed.

    A name is stubbed only when this interpreter cannot resolve it, so the same
    file runs against the real tree where the real modules import cleanly.
    """

    class MoeQuantInfo:
        pass

    class MoeRunnerConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def register_fused_func(*_args):
        def decorator(func):
            return func

        return decorator

    _stub("sglang")
    _stub("sglang.srt")
    _stub("sglang.srt.distributed", get_tp_group=lambda: None)
    _stub("sglang.srt.distributed.device_communicators")
    _stub(
        "sglang.srt.distributed.device_communicators.pynccl_allocator",
        use_symmetric_memory=lambda *args, **kwargs: None,
    )
    _stub("sglang.srt.layers")
    _stub("sglang.srt.layers.dp_attention", is_allocation_symmetric=lambda: False)
    _stub("sglang.srt.layers.moe")
    _stub("sglang.srt.layers.moe.moe_runner")
    _stub(
        "sglang.srt.layers.moe.moe_runner.base",
        MoeQuantInfo=MoeQuantInfo,
        MoeRunnerConfig=MoeRunnerConfig,
        register_fused_func=register_fused_func,
    )
    _stub(
        "sglang.srt.layers.moe.moe_runner.sm12x_csf",
        CSF_LAUNCH=1,
        ScaleGeometry=None,
        Sm12xCompressedScales=None,
    )
    _stub(
        "sglang.srt.environ",
        envs=types.SimpleNamespace(
            SGLANG_PENNY_M16_BOTH=_Flag(),
            SGLANG_QSA_STALL_DIAGNOSTICS=_Flag(),
        ),
    )
    _stub(
        "sglang.srt.runtime_context",
        cutedsl_moe_max_num_tokens=lambda: 8192,
        get_exec=lambda: None,
        get_forward=lambda: None,
        get_server_args=lambda: None,
    )
    _stub("sglang.srt.utils", is_flashinfer_available=lambda: False)
    # ``_bound_scratch`` imports this by name when it runs.
    _stub("flashinfer")
    _stub("flashinfer.fused_moe")
    _stub(
        "flashinfer.fused_moe.utils",
        map_to_hybrid_bucket=lambda x, max_num_tokens: max(1, min(x, max_num_tokens)),
    )

    global MOD, CONFIG_CLS
    spec = importlib.util.spec_from_file_location(
        "wrapper_under_test", os.path.join(HERE, "flashinfer_sm12x_nvfp4.py")
    )
    module = importlib.util.module_from_spec(spec)
    # ``@dataclass`` resolves annotations through ``cls.__module__``.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, module.MoeRunnerConfig


MOD, CONFIG_CLS = _load_wrapper()


class FakeRouteMeta:
    """Stand-in for the donor's route-metadata workspace: one per layer, per bucket."""

    def __init__(self, tag, bucket):
        self.tag = tag
        self.bucket = bucket
        self.worklist = None
        self.workcount = None
        # What the metadata costs the layer, which pooling must not account as freed.
        self.bytes = torch.empty(ROUTE_META_BYTES, dtype=torch.uint8)


class FakeRunner:
    """The donor's ``_native_workspace`` caching rule, with no kernel behind it."""

    def __init__(self, tag):
        self._workspaces: dict = {}
        self._native_workspaces: dict = {}
        self.tag = tag

    def _packed_fc1_m64(self, x):
        return tuple(x.shape) + (INTER, EXPERTS, TOP_K) == (
            ROWS,
            HIDDEN,
            INTER,
            EXPERTS,
            TOP_K,
        )

    def _native_workspace(self, x, ids, packed=False):
        m64 = bool(packed and self._packed_fc1_m64(x))
        key = tuple(x.shape) + (m64,)
        scratch = self._native_workspaces.get(key)
        if scratch is not None:
            return scratch
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"native workspace for {key} must be warmed first")
        q = torch.empty(ids.numel(), INTER // 2, dtype=torch.uint8)
        sf = torch.zeros(SF_SHAPE, dtype=torch.uint8)
        fc1_tile = (64 if m64 else 32, 128, 128)
        scratch = (FakeRouteMeta(self.tag, key[0]), q, sf, fc1_tile, (128, 128, 128), None)
        self._native_workspaces[key] = scratch
        return scratch


class FakeMoE(torch.nn.Module):
    """A layer carrying the one config the model's post-load hook can stamp."""

    def __init__(self, hidden_size=HIDDEN, intermediate_size=INTER):
        super().__init__()
        self.moe_runner_config = CONFIG_CLS(
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            num_local_experts=EXPERTS,
            top_k=TOP_K,
        )


def _launch(experts, rows, packed=True, hidden=HIDDEN):
    """One modular launch's scratch request, as ``_forward_native`` makes it."""
    x = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    ids = torch.zeros(rows, TOP_K, dtype=torch.int32)
    experts._bound_scratch(rows)
    return experts.runner._native_workspace(x, ids, packed)


def _model(layers=LAYERS):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(FakeMoE() for _ in range(layers))
    return model


def _bound_experts(pool, layers=LAYERS):
    """``layers`` experts of the qualified geometry, bound to ``pool`` at build."""
    experts = []
    for index in range(layers):
        runner = FakeRunner(index)
        keys = MOD._install_shared_4096(
            runner,
            pool,
            num_local_experts=EXPERTS,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
        )
        experts.append(
            MOD.Sm12xNvfp4Experts(
                runner=runner, max_num_tokens=8192, _shared_4096_scratch=keys
            )
        )
    return experts


def test_sharing_across_48_layers():
    with Cuda() as cuda:
        model = _model()
        os.environ[MOD.SHARE_4096_ENV] = "1"
        assert MOD.stamp_shared_4096_scratch(model) == LAYERS
        pool = model._penny_moe_4096_scratch
        experts = _bound_experts(pool)
        assert pool.bound == LAYERS

        scratches = [_launch(expert, ROWS) for expert in experts]
        assert {id(scratch[1]) for scratch in scratches} == {id(scratches[0][1])}
        assert {id(scratch[2]) for scratch in scratches} == {id(scratches[0][2])}

        # One pair for one stream, and nothing else in it: no output buffer, no
        # metadata, so a layer cannot hand another its state.
        assert list(pool._pairs) == [cuda.stream] and len(pool._pairs[cuda.stream]) == 2
        q, sf = pool._pairs[cuda.stream]
        assert q.dtype is torch.uint8 and tuple(q.shape) == (ROWS_WITH_ROUTING, INTER // 2)
        assert sf.dtype is torch.uint8 and tuple(sf.shape) == SF_SHAPE
        assert q.is_contiguous() and sf.is_contiguous()
        assert q.numel() == Q_BYTES and sf.numel() == SF_BYTES
        # The padded scale slots are the reason the donor zeroes its own.
        assert int(sf.byte().sum()) == 0
        assert q.data_ptr() % 16 == 0 and sf.data_ptr() % 16 == 0

        # Layer-private: its own route metadata for the bucket, its own tiles, and
        # the bytes the metadata costs are still there after pooling.
        metas = {id(scratch[0]) for scratch in scratches}
        assert len(metas) == LAYERS
        pooled = [t for pair in pool._pairs.values() for t in pair]
        assert all(scratch[0] not in pooled for scratch in scratches), (
            "nothing but q and sf is shared: the metadata and the output are not"
        )
        for expert, scratch in zip(experts, scratches):
            assert expert.runner._native_workspaces[(ROWS, HIDDEN, True)] is scratch
            assert scratch[0].tag == expert.runner.tag
            assert scratch[3:] == ((64, 128, 128), (128, 128, 128), None)
            assert scratch[0].bytes.numel() == ROUTE_META_BYTES
        assert sum(scratch[0].bytes.numel() for scratch in scratches) == (
            LAYERS * ROUTE_META_BYTES
        )


def test_shape_change_and_capture():
    with Cuda() as cuda:
        model = _model()
        os.environ[MOD.SHARE_4096_ENV] = "1"
        MOD.stamp_shared_4096_scratch(model)
        experts = _bound_experts(model._penny_moe_4096_scratch)
        pool = model._penny_moe_4096_scratch
        shared = [_launch(expert, ROWS) for expert in experts]
        pair_11, meta_before = shared[0][1], {
            id(expert): scratch[0] for expert, scratch in zip(experts, shared)
        }

        # A narrower forward on the same layers: the bucket binding retires other
        # buckets and leaves the pooled entry, whose rest is this layer's metadata.
        for expert in experts:
            _launch(expert, 64)
        for expert in experts:
            native = expert.runner._native_workspaces
            assert (64, HIDDEN, False) in native
            assert not [
                key
                for key in native
                if key not in ((ROWS, HIDDEN, True), (64, HIDDEN, False))
                and key[0] not in expert._captured_buckets
            ]
            pooled = native[(ROWS, HIDDEN, True)]
            assert pooled[1] is pair_11 and pooled[2] is shared[0][2]
            assert pooled[0] is meta_before[id(expert)], (
                "the layer keeps its own route metadata for the pooled bucket"
            )

        # A second stream's launch takes its own pair, so neither stream can be
        # overwriting what the other is still reading.
        cuda.stream = 22
        second = [_launch(expert, ROWS) for expert in experts[:3]]
        assert {scratch[1] for scratch in second} == {pool._pairs[22][0]}
        assert pool._pairs[22][0] is not pair_11
        assert len(pool._pairs) == 2
        cuda.stream = 11
        assert _launch(experts[0], ROWS)[1] is pair_11

        # Capture on a warmed stream records the pair that stream already had.
        cuda.capturing = True
        assert _launch(experts[0], ROWS)[1] is pair_11
        # Capture on a stream with no pair cannot allocate one, and keeps the pair
        # its own warmup bound rather than bytes from the graph's private pool.
        cuda.stream = 33
        entry = experts[1].runner._native_workspaces[(ROWS, HIDDEN, True)]
        assert _launch(experts[1], ROWS) is entry
        assert len(pool._pairs) == 2, "capture must not allocate a pair"

        # The cap bounds how many pairs one model holds.  A layer whose entry
        # already carries a pair keeps launching on it, and a layer that warms
        # after the cap is full falls back to the donor's scratch it has today.
        cuda.capturing = False
        for handle in (44, 55):
            cuda.stream = handle
            _launch(experts[0], ROWS)
        assert len(pool._pairs) == MOD.SHARE_4096_MAX_STREAMS
        cuda.stream = 66
        assert _launch(experts[0], ROWS)[1] is pool._pairs[55][0]
        cuda.stream = 77
        assert _launch(experts[3], ROWS)[1] is pair_11
        cold = _bound_experts(pool, layers=1)[0]
        own = _launch(cold, ROWS)
        assert own[1] is not pair_11 and own[2] is not shared[0][2]
        assert cold.runner._native_workspaces[(ROWS, HIDDEN, True)] is own
        assert len(pool._pairs) == MOD.SHARE_4096_MAX_STREAMS


def test_controls_keep_their_own_scratch():
    with Cuda() as cuda:
        model = _model()
        os.environ[MOD.SHARE_4096_ENV] = "1"
        MOD.stamp_shared_4096_scratch(model)
        pool = model._penny_moe_4096_scratch
        experts = _bound_experts(pool)
        pooled = _launch(experts[0], ROWS)
        assert pool._pairs[cuda.stream][0] is pooled[1]

        # Another bucket, and the uncompressed dispatch of the qualified bucket.
        for rows, packed in ((64, True), (2048, True), (8192, True), (ROWS, False)):
            scratch = _launch(experts[0], rows, packed=packed)
            if (rows, packed) != (ROWS, False):
                assert scratch[1] is not pooled[1]
            assert scratch[3][0] != 64, "only the packed M64 dispatch is pooled"
        assert _launch(experts[0], ROWS)[1] is pooled[1]
        assert len(pool._pairs) == 1

        # A layer of another geometry declines, and keeps what it allocated.
        runner = FakeRunner("other")
        other = MOD.Sm12xNvfp4Experts(
            runner=runner,
            max_num_tokens=8192,
            _shared_4096_scratch=MOD._install_shared_4096(
                runner,
                pool,
                num_local_experts=EXPERTS,
                top_k=TOP_K,
                hidden_size=HIDDEN,
                intermediate_size=1024,
            ),
        )
        assert other._shared_4096_scratch == frozenset()
        assert other.runner._native_workspace.__name__ == "_native_workspace"
        assert _launch(other, ROWS)[1] is not pooled[1]
        assert len(pool._pairs) == 1

        # A second model of the same geometry (the draft worker) is never offered
        # this pool: it stamps its own, and its layers bind to those bytes.
        draft = _model(1)
        assert (
            getattr(draft.layers[0].moe_runner_config, MOD.SHARE_4096_STAMP, None)
            is None
        )
        assert MOD.stamp_shared_4096_scratch(draft) == 1
        draft_pool = draft._penny_moe_4096_scratch
        assert draft_pool is not pool
        draft_experts = _bound_experts(draft_pool, layers=1)
        assert _launch(draft_experts[0], ROWS)[1] is not pooled[1]
        assert len(draft_pool._pairs) == 1 and len(pool._pairs) == 1

        # Switch off: nothing is stamped, so no runner is offered a pool at all.
        del os.environ[MOD.SHARE_4096_ENV]
        off = _model()
        assert MOD.stamp_shared_4096_scratch(off) == 0
        assert (
            getattr(off.layers[0].moe_runner_config, MOD.SHARE_4096_STAMP, None)
            is None
        )

        # A reload re-stamps the same model and reuses its pool, so one model never
        # holds two pairs and its graphs keep their pointers.
        os.environ[MOD.SHARE_4096_ENV] = "1"
        assert MOD.stamp_shared_4096_scratch(model) == LAYERS
        assert model._penny_moe_4096_scratch is pool


def test_hot_path_and_model_wiring():
    import inspect

    hot = inspect.getsource(MOD.Shared4096Intermediate) + inspect.getsource(
        MOD._install_shared_4096
    )
    for forbidden in ("synchronize", "record_stream", "Event(", ".cpu()", ".item()"):
        assert forbidden not in hot, forbidden
    assert hot.count("torch.zeros_like") == 1, "sf is zero-initialised once, per stream"

    source = open(MODEL_FILE).read()
    hook = source[source.index("def post_load_weights") :]
    assert "stamp_shared_4096_scratch(self)" in hook
    stamp = hook.index("stamp_shared_4096_scratch(self)")
    assert stamp < hook.index("if not online_fp8_enabled()"), (
        "the stamp must survive this hook's online-FP8 early return"
    )
    assert hook[:stamp].count("def ") == 1, "the stamp is the first thing the hook does"


def main():
    for name in sorted(globals()):
        if name.startswith("test_"):
            globals()[name]()
            print(f"ok  {name}")
    print(
        f"\n{LAYERS} layers x {PAIR_BYTES} B of intermediate = {LAYERS * PAIR_BYTES} B "
        f"retained before, {PAIR_BYTES} B per stream after; "
        f"{LAYERS * ROUTE_META_BYTES} B of route metadata stays layer-private"
    )


if __name__ == "__main__":
    main()