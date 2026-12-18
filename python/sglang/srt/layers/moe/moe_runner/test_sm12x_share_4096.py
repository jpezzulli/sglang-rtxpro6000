"""Offline checks for the private packed-target intermediate pool.

Runs on a CPU build of torch with no FlashInfer: the runner wrapper is loaded
from this file's own directory with stubs for the imports this path does not use,
and the donor's ``SM12xNvfp4Runner`` is stood up by :class:`FakeRunner`, which
caches scratch the way the installed ``_native_workspace`` does (one tuple per
``(physical rows, hidden, packed and _packed_fc1_m64(x))`` key for the life of
the layer -- so at every smaller bucket the packed and the raw dispatch share one
slot -- a fresh metadata object with ``torch.empty`` ``q`` and zero-init ``sf``
on a miss, an M64 FC1 tile only for the packed default at 4096 and M32 elsewhere,
and the warm-first refusal to allocate during capture).  The pool caches its
tuples in that same dict under ``(rows, hidden, "penny_packed_pool", stream)``:
every admitted stream gets its own entry and its own fresh route metadata, the
raw slot is only ever borrowed (popped for the donor call and restored in
``finally``), and a cold capture of an eligible bucket refuses before anything
allocates.  The ``torch.cuda`` reads the pool makes -- the stream identity and
the capture flag -- are stood up by :class:`Cuda`.

What has to hold: 48 fixture layers of the qualified geometry come to one
full-size pair of bytes; the smaller modular packed buckets (1792, 2048, 2560,
3072, 3584) launch on leading-row views of that same pair -- storage, not view
identity -- in any order and mixed across layers, the backing sized full on the
first eligible call even when that call is small, and packed-only traffic
retains no active donor pair per layer.  A stream's warmup never retires
another's entry: after a capture on one stream, warming another keeps the
captured tuple and its metadata alive (weakref), and the same-stream recapture
still works at both sizes.  Raw keeps the donor's slot in both directions --
stable pointers, no re-zeroing, captured references kept across packed round
trips -- and raw-first leaves three distinct metadata objects for raw, stream
11 and stream 22, which a cold capture cannot steal.  A packed route the pool
declines keeps the donor tuple it was built with, under that stream's own
fallback key: the same pair comes back at the same pointers on every eager call
and on a warm capture -- with no pooled pair anywhere, and no raw slot adopted
-- while raw, stream 11 and stream 22 each hold their own metadata and their own
writable bytes, the donor's slot is given back untouched, and the one four-stream
cap counts a pooled stream and a retained fallback alike.  Any bucket a capture
did not record retires that tuple, marker and pin being the donor's rather than
the pool's.  Route metadata stays layer- and stream-private, smaller pooled
entries evict with the bucket ladder and rebuild without a second backing, the
4096 pooled entries of every admitted stream are pinned, over-cap streams get
the donor's own reuse and warm capture, and every control -- an unpooled bucket,
the uncompressed dispatch, a layer of another geometry, a second model (the
draft worker), the switch off -- still owns its own scratch.

Run with ``python test_sm12x_share_4096.py``, or pytest.
"""

from __future__ import annotations

import gc
import importlib.util
import math
import os
import sys
import types
import weakref
from unittest import mock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "models", "qwen4_exp.py")
)

# --- the exact bytes this is about -------------------------------------------
HIDDEN, INTER, EXPERTS, TOP_K = 2560, 640, 512, 10
FULL_ROWS = 4096
SMALL_ROWS = (1792, 2048, 2560, 3072, 3584)
BUCKETS = SMALL_ROWS + (FULL_ROWS,)
FULL_ROUTED = FULL_ROWS * TOP_K  # padded routed rows in one full bucket


def q_shape(rows):
    """The donor's Q1 output for a physical bucket: FP4-packed routed rows."""
    return (rows * TOP_K, INTER // 2)


def sf_shape(rows):
    """The donor's block-scale buffer: ``compute_padded_offset``-rounded rows by
    one E4M3 byte per 16-column group rounded up to the 4-column scale tile."""
    return (
        (rows * TOP_K + EXPERTS * (128 - 1)) // 128 * 128,
        math.ceil(math.ceil(INTER / 16) / 4) * 4,
    )


def pooled_key(rows, stream=11):
    return (rows, HIDDEN, "penny_packed_pool", stream)


def declined_key(rows, stream=11):
    return (rows, HIDDEN, "penny_packed_declined", stream)


def donor_key(rows, m64):
    return (rows, HIDDEN, m64)


SF_COLS = sf_shape(FULL_ROWS)[1]
Q_BYTES = FULL_ROUTED * (INTER // 2)
SF_BYTES = sf_shape(FULL_ROWS)[0] * SF_COLS
PAIR_BYTES = Q_BYTES + SF_BYTES
ROUTE_META_BYTES = FULL_ROUTED * 4 * 4  # 4 int32/fp32 maps of the routed rows
LAYERS = 48

# (q, sf, pair) bytes of the pooled dispatch at the full bucket, as the launch
# reports them, and the padded scale rows of the first smaller bucket tried.
assert (Q_BYTES, SF_BYTES, PAIR_BYTES, sf_shape(FULL_ROWS)) == (
    13107200,
    4239360,
    17346560,
    (105984, 40),
), (Q_BYTES, SF_BYTES, PAIR_BYTES, sf_shape(FULL_ROWS))
assert sf_shape(3584) == (100864, 40) and q_shape(3584) == (35840, 320)
assert all(sf_shape(r)[0] < 105984 for r in SMALL_ROWS)


def shares(a, b):
    """Whether two tensors are bytes of one allocation (storage, not identity)."""
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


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
            mock.patch.object(torch.cuda, "current_stream", lambda device=None: here),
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
assert MOD.SHARE_4096_POOLED == "penny_packed_pool"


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
    """The installed ``_native_workspace`` caching rule, with no kernel behind it.

    Key ``(rows, hidden, packed and _packed_fc1_m64(x))``, q ``(rows*top_k,
    inter//2)``, zero-init sf at the padded shape, M64 only for the packed
    default at 4096 and M32 otherwise -- so at every smaller bucket the packed
    and the raw dispatch read and write this one dict entry, exactly as under
    the real package.  The wrapper adds its stream-keyed pooled entries to this
    same dict; nothing here knows that key.
    """

    def __init__(self, tag):
        self._workspaces: dict = {}
        self._native_workspaces: dict = {}
        self.tag = tag
        # Tuples this donor has had to make, so a test can say "one pair, reused"
        # instead of "no fresh pair per call", and the buckets whose pair is out of
        # the geometry's spec, which the pool must refuse and leave alone.
        self.allocations = 0
        self.distorted: tuple = ()

    def _packed_fc1_m64(self, x):
        return tuple(x.shape) == (FULL_ROWS, HIDDEN)

    def _native_workspace(self, x, ids, packed=False):
        m64 = bool(packed and self._packed_fc1_m64(x))
        key = tuple(x.shape) + (m64,)
        scratch = self._native_workspaces.get(key)
        if scratch is not None:
            return scratch
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"native workspace for {key} must be warmed first")
        rows = key[0]
        q = torch.empty(*q_shape(rows), dtype=torch.uint8)
        sf = torch.zeros(
            sf_shape(rows)[0] + (1 if rows in self.distorted else 0),
            SF_COLS,
            dtype=torch.uint8,
        )
        self.allocations += 1
        fc1_tile = (64 if m64 else 32, 128, 128)
        scratch = (
            FakeRouteMeta(self.tag, rows),
            q,
            sf,
            fc1_tile,
            (128, 128, 128),
            None,
        )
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


def _pooled_model():
    """A stamped model of ``LAYERS`` qualified layers and its bound experts."""
    model = _model()
    os.environ[MOD.SHARE_4096_ENV] = "1"
    assert MOD.stamp_shared_4096_scratch(model) == LAYERS
    pool = model._penny_moe_4096_scratch
    experts = _bound_experts(pool)
    assert pool.bound == LAYERS
    return model, pool, experts


def _pool_holds(pool, t):
    return any(shares(t, block) for pair in pool._pairs.values() for block in pair)


def _assert_pooled_view(scratch, bucket, backing):
    """One launch's pair is the leading ``bucket`` rows of the pool's one backing."""
    q, sf = scratch[1], scratch[2]
    assert tuple(q.shape) == q_shape(bucket) and tuple(sf.shape) == sf_shape(bucket)
    assert q.dtype is torch.uint8 and sf.dtype is torch.uint8
    assert q.is_contiguous() and sf.is_contiguous()
    # A leading-row view keeps the full pair's pointers, so a graph recording
    # this launch replays onto the same bytes no matter which bucket came first.
    assert q.data_ptr() == backing[0].data_ptr()
    assert sf.data_ptr() == backing[1].data_ptr()
    assert shares(q, backing[0]) and shares(sf, backing[1])


def test_sharing_across_48_layers():
    with Cuda() as cuda:
        _, pool, experts = _pooled_model()

        scratches = [_launch(expert, FULL_ROWS) for expert in experts]
        assert {id(scratch[1]) for scratch in scratches} == {id(scratches[0][1])}
        assert {id(scratch[2]) for scratch in scratches} == {id(scratches[0][2])}

        # One pair for one stream, and nothing else in it: no output buffer, no
        # metadata, so a layer cannot hand another its state.
        assert list(pool._pairs) == [cuda.stream] and len(pool._pairs[cuda.stream]) == 2
        q, sf = pool._pairs[cuda.stream]
        assert q.dtype is torch.uint8 and tuple(q.shape) == (FULL_ROUTED, INTER // 2)
        assert sf.dtype is torch.uint8 and tuple(sf.shape) == sf_shape(FULL_ROWS)
        assert q.is_contiguous() and sf.is_contiguous()
        assert q.numel() == Q_BYTES and sf.numel() == SF_BYTES
        # The padded scale slots are the reason the donor zeroes its own.
        assert int(sf.byte().sum()) == 0
        assert q.data_ptr() % 16 == 0 and sf.data_ptr() % 16 == 0

        # Layer-private: its own route metadata for the bucket, its own tiles,
        # the pooled entry under the stream's own key, the donor's slot given
        # straight back (packed-only traffic retains no active donor pair per
        # layer), and the bytes the metadata costs are still there after pooling.
        metas = {id(scratch[0]) for scratch in scratches}
        assert len(metas) == LAYERS
        pooled = [t for pair in pool._pairs.values() for t in pair]
        assert all(
            scratch[0] not in pooled for scratch in scratches
        ), "nothing but q and sf is shared: the metadata and the output are not"
        for expert, scratch in zip(experts, scratches):
            native = expert.runner._native_workspaces
            assert native[pooled_key(FULL_ROWS)] is scratch
            assert donor_key(FULL_ROWS, True) not in native
            assert scratch[0].tag == expert.runner.tag
            assert scratch[3:] == ((64, 128, 128), (128, 128, 128), None)
            assert scratch[0].bytes.numel() == ROUTE_META_BYTES
        assert sum(scratch[0].bytes.numel() for scratch in scratches) == (
            LAYERS * ROUTE_META_BYTES
        )


def test_smaller_buckets_one_backing_any_order():
    """3584 first, then 4096, then 3072, then mixed: one pair, views of it."""
    with Cuda() as cuda:
        _, pool, experts = _pooled_model()

        # First eligible call is a smaller bucket's size: the backing is already
        # sized for the full pair even though nothing bigger ran yet.
        small = [_launch(expert, 3584) for expert in experts]
        assert len(pool._pairs) == 1
        backing = pool._pairs[cuda.stream]
        assert tuple(backing[0].shape) == (FULL_ROUTED, INTER // 2)
        assert tuple(backing[1].shape) == sf_shape(FULL_ROWS)
        assert backing[0].numel() + backing[1].numel() == PAIR_BYTES
        for expert, scratch in zip(experts, small):
            _assert_pooled_view(scratch, 3584, backing)
            native = expert.runner._native_workspaces
            assert native[pooled_key(3584)] is scratch
            assert not [
                k for k in native if k[-1] is False
            ], "the donor's transient pair went straight back, not left per layer"
        # One pair per stream, not one pair per bucket.
        assert sum(t.numel() for t in backing) == PAIR_BYTES

        # Then the full bucket: the same dispatch kind the pool started with, on
        # the same bytes -- and here the launch's tensors ARE the backing.
        full = [_launch(expert, FULL_ROWS) for expert in experts]
        for scratch in full:
            assert scratch[1] is backing[0] and scratch[2] is backing[1]
            assert scratch[3] == (64, 128, 128)

        # Then 3072, then every bucket interleaved across layers: storage is
        # shared even though each view is one reused Python object per stream.
        mid = [_launch(expert, 3072) for expert in experts]
        for scratch in mid:
            _assert_pooled_view(scratch, 3072, backing)
        for index, expert in enumerate(experts):
            bucket = BUCKETS[index % len(BUCKETS)]
            _assert_pooled_view(_launch(expert, bucket), bucket, backing)
        assert len(pool._pairs) == 1
        assert {scratch[1].untyped_storage().data_ptr() for scratch in mid} == {
            backing[0].untyped_storage().data_ptr()
        }
        # Still zero-initialised once: no pooled launch re-zeroes anything.
        assert int(backing[1].byte().sum()) == 0


def test_raw_round_trip_is_the_donors():
    with Cuda() as cuda:
        _, pool, experts = _pooled_model()
        pooled = _launch(experts[0], 3584)
        backing = pool._pairs[cuda.stream]
        native = experts[0].runner._native_workspaces

        # A raw launch of the smaller bucket takes the donor's slot, not a
        # pooled entry: its own pair, at the donor's key, cached like any donor
        # scratch -- and a packed launch after it borrows that key and gives it
        # back, never replacing the raw owner's pointers.
        raw = _launch(experts[0], 3584, packed=False)
        assert tuple(raw[1].shape) == q_shape(3584) and tuple(raw[2].shape) == sf_shape(
            3584
        )
        assert not _pool_holds(pool, raw[1]) and not _pool_holds(pool, raw[2])
        assert native[donor_key(3584, False)] is raw
        assert _pool_holds(pool, pooled[1]), "the pooled entry stays the pool's"

        # Repeats are stable: same pointer, no re-zeroing -- a sentinel byte
        # survives every round trip with the packed dispatch.
        raw[2][0][0] = 7
        assert _launch(experts[0], 3584) is pooled
        again = _launch(experts[0], 3584, packed=False)
        assert again is raw and again[1].data_ptr() == raw[1].data_ptr()
        assert int(raw[2][0][0]) == 7, "the raw pair is reused, not re-zeroed"
        assert _launch(experts[0], 3584, packed=False) is raw

        # A captured raw launch pins its bucket, and the bucket-bound eviction
        # of every other bucket cannot give that reference back.
        cuda.capturing = True
        assert _launch(experts[0], 3584, packed=False) is raw
        assert _launch(experts[0], 3584) is pooled  # warm packed capture too
        cuda.capturing = False
        _launch(experts[0], 3072)  # a narrower forward retires other buckets
        assert native[donor_key(3584, False)] is raw, "the captured raw pair stays"
        assert native[pooled_key(3584)] is pooled, "and so does the captured entry"
        assert _launch(experts[0], 3584, packed=False) is raw


def test_entries_and_metadata_are_per_stream():
    """One stream's warmup never retires another's tuple, metadata or capture."""
    with Cuda() as cuda:
        pool = MOD.Shared4096Intermediate()
        expert = _bound_experts(pool, 1)[0]
        native = expert.runner._native_workspaces

        # Raw first on 3584, then packed on two admitted streams: three
        # distinct metadata objects -- mutable counters must not serve two
        # streams -- and the raw slot keeps its own owner's pointers.
        raw = _launch(expert, 3584, packed=False)
        packed_11 = _launch(expert, 3584)
        cuda.stream = 22
        packed_22 = _launch(expert, 3584)
        assert (
            len({id(t[0]) for t in (raw, packed_11, packed_22)}) == 3
        ), "raw, stream 11 and stream 22 each own their route metadata"
        assert native[donor_key(3584, False)] is raw
        assert not shares(packed_11[1], packed_22[1]), "and each stream its own bytes"

        # A cold capture of an eligible pooled key cannot steal the raw slot:
        # it refuses, allocates nothing and replaces nothing.
        cuda.stream = 33
        cuda.capturing = True
        try:
            _launch(expert, 3584)
            raise AssertionError("cold capture must refuse")
        except RuntimeError as error:
            assert "warmed first" in str(error)
        cuda.capturing = False
        cuda.stream = 22
        assert list(pool._pairs) == [11, 22], "the refusal allocated no backing"
        assert native[donor_key(3584, False)] is raw

        # Capture on 11 while holding only weakrefs to that tuple's metadata,
        # warm the same layer and bucket on 22, and 11's entire original tuple
        # is still alive for the graph that recorded it -- and recapturing on
        # 11 works.  At both sizes.
        for rows in (3584, FULL_ROWS):
            cuda.stream = 11
            held = _launch(expert, rows)
            # Tuples take no weakref; the reviewer's probe is on the metadata
            # object, and the dict identity below proves the tuple standing.
            meta_ref = weakref.ref(held[0])
            cuda.capturing = True
            assert _launch(expert, rows) is held  # warm capture: direct hit
            cuda.capturing = False
            cuda.stream = 22
            _launch(expert, rows)  # its own entry, its own metadata
            gc.collect()
            assert (
                meta_ref() is held[0]
            ), "the second stream's warmup retired nothing of the first's"
            assert native[pooled_key(rows, 11)] is held
            cuda.stream = 11
            cuda.capturing = True
            assert _launch(expert, rows) is held, "recapture on 11 still works"
            cuda.capturing = False


def test_stream_isolation_capture_and_cap():
    with Cuda() as cuda:
        _, pool, experts = _pooled_model()
        [_launch(expert, 3584) for expert in experts]  # stream 11 warms every layer

        # A cold capture on an unwarmed stream fails warm-first at 3584 and at
        # 4096 alike, allocating nothing.
        cuda.stream = 22
        cuda.capturing = True
        for rows in (3584, FULL_ROWS):
            try:
                _launch(experts[1], rows)
                raise AssertionError(f"cold capture at {rows} must refuse")
            except RuntimeError as error:
                assert "warmed first" in str(error)
        cuda.capturing = False
        assert list(pool._pairs) == [11], "the refusals allocated nothing"

        # An admitted second stream warms and captures on its OWN entry; the
        # first stream's launches keep theirs; no donor pair is left behind.
        warmed = _launch(experts[0], 3584)  # this stream's own eager warmup
        assert len(pool._pairs) == 2
        assert not shares(warmed[1], pool._pairs[11][0]), "no foreign pair is ever lent"
        cuda.capturing = True
        assert _launch(experts[0], 3584) is warmed
        cuda.capturing = False
        assert warmed[1].data_ptr() == pool._pairs[22][0].data_ptr()
        cuda.stream = 11
        assert _launch(experts[0], 3584)[1].data_ptr() == pool._pairs[11][0].data_ptr()
        assert donor_key(3584, False) not in experts[0].runner._native_workspaces

        # Past the cap the cache stops growing: a fifth stream launches on its
        # own donor scratch -- stable, warm-capturable, never the fourth's
        # pair -- and creates no pooled entry of its own.
        for handle in (44, 55):
            cuda.stream = handle
            _launch(experts[0], 3584)
        assert len(pool._pairs) == MOD.SHARE_4096_MAX_STREAMS
        cuda.stream = 66
        sixth = _launch(experts[0], 3584)
        assert not _pool_holds(pool, sixth[1]) and not _pool_holds(pool, sixth[2])
        assert _launch(experts[0], 3584) is sixth, "its own donor pair, stable"
        cuda.capturing = True
        assert (
            _launch(experts[0], 3584) is sixth
        ), "a warmed over-cap capture is its own"
        cuda.capturing = False
        assert pooled_key(3584, 66) not in experts[0].runner._native_workspaces
        cuda.stream = 77
        assert not _pool_holds(pool, _launch(experts[3], 3584)[1])

        # A bucket change evicts every smaller entry -- pooled and raw alike, so
        # no bucket ladder accumulates a holder per bucket -- while the 4096
        # pooled entries stay pinned for every admitted stream.
        cuda.stream = 11
        ptrs = {p[0].data_ptr() for p in pool._pairs.values()}
        for expert in experts:
            _launch(expert, FULL_ROWS)
            _launch(expert, 64)
        for expert in experts:
            native = expert.runner._native_workspaces
            assert pooled_key(FULL_ROWS, 11) in native, "the 4096 pooled key is pinned"
            assert (64, HIDDEN, False) in native
            for key in native:
                assert key[0] in expert._captured_buckets | {64, FULL_ROWS}, (
                    "no holder survives except the current bucket, a captured "
                    "one, or a pooled 4096 entry"
                )
                if key[0] == FULL_ROWS:
                    assert (
                        len(key) == 4
                    ), "and at 4096 only the pooled entry stays uncaptured"

        # Rebuilding an evicted smaller bucket is host-side against the SAME
        # backing: no new allocation, no donor pair left, cap unchanged.
        rebuilt = _launch(experts[2], 3584)
        _assert_pooled_view(rebuilt, 3584, pool._pairs[11])
        assert rebuilt[1].data_ptr() in ptrs and len(pool._pairs) == (
            MOD.SHARE_4096_MAX_STREAMS
        )
        native = experts[2].runner._native_workspaces
        assert native[pooled_key(3584, 11)] is rebuilt
        assert not [k for k in native if k[-1] is False and k[0] != 64]


def test_declined_packed_routes_keep_their_donors_scratch():
    """A declined packed route keeps its donor tuple: warm, per stream, unpinned.

    Both declines were found after the donor's slot had been popped, so the
    restore gave the slot back and threw the fresh tuple away: every eager call of
    the bucket built another pair, at a bucket a capture then refused -- including
    on a stream that had already warmed one, because capture may not allocate.
    """
    with Cuda() as cuda:
        pool = MOD.Shared4096Intermediate()
        tile, lopsided, control, ladder = _bound_experts(pool, 4)
        tile.runner._packed_fc1_m64 = lambda x: False  # M32 where 4096 wants M64
        lopsided.runner.distorted = (3584,)  # a pair the shape guard will not take
        native = tile.runner._native_workspaces

        # Decline 1 at the full bucket, with raw owning the colliding slot.
        raw = _launch(tile, FULL_ROWS, packed=False)
        assert native[donor_key(FULL_ROWS, False)] is raw
        wide = _launch(tile, FULL_ROWS)
        assert wide is not raw and wide[3][0] == 32
        assert not shares(wide[1], raw[1]) and not shares(wide[2], raw[2])
        assert native[donor_key(FULL_ROWS, False)] is raw, "the donor's slot given back"
        assert list(pool._pairs) == [], "a decline allocates no pooled pair"
        assert tile.runner.allocations == 2
        for _ in range(3):
            assert _launch(tile, FULL_ROWS) is wide, "no fresh pair per eager call"
            assert _launch(tile, FULL_ROWS, packed=False) is raw
        assert tile.runner.allocations == 2, "one retained pair, not one per call"
        assert native[declined_key(FULL_ROWS)] is wide
        assert native[declined_key(FULL_ROWS)][1].data_ptr() == wide[1].data_ptr()

        # A second stream's decline is its own pair and its own route metadata --
        # never the raw dispatch's and never the first stream's.
        cuda.stream = 22
        wide22 = _launch(tile, FULL_ROWS)
        assert wide22 is not wide and wide22 is not raw
        assert len({id(t[0]) for t in (raw, wide, wide22)}) == 3
        assert not shares(wide22[1], wide[1]) and not shares(wide22[2], wide[2])
        assert not shares(wide22[1], raw[1]) and not shares(wide22[2], raw[2])
        assert native[declined_key(FULL_ROWS, 22)] is wide22
        assert native[donor_key(FULL_ROWS, False)] is raw
        assert list(pool._pairs) == []
        cuda.stream = 11
        assert _launch(tile, FULL_ROWS) is wide, "one stream never retires another's"

        # Warm capture, with no pooled pair anywhere: the exact retained tuple at
        # the exact pointers, allocating nothing, and the raw slot not adopted.
        cuda.capturing = True
        assert _launch(tile, FULL_ROWS) is wide
        assert _launch(tile, FULL_ROWS, packed=False) is raw
        cuda.stream = 22
        assert _launch(tile, FULL_ROWS) is wide22
        cuda.capturing = False
        assert tile.runner.allocations == 3, "a warm capture allocates nothing"

        # Decline 2, a donor pair out of spec at a smaller bucket, with no raw
        # owner beforehand: the donor's key is left empty, so a raw launch takes a
        # pair of its own and the two stay distinct and each warm.
        cuda.stream = 11
        own = _launch(lopsided, 3584)
        assert tuple(own[2].shape) != sf_shape(3584)
        assert tuple(own[1].shape) == q_shape(3584)
        small_native = lopsided.runner._native_workspaces
        assert small_native[declined_key(3584)] is own
        assert donor_key(3584, False) not in small_native
        assert list(pool._pairs) == []
        for _ in range(3):
            assert _launch(lopsided, 3584) is own
        assert lopsided.runner.allocations == 1
        raw_small = _launch(lopsided, 3584, packed=False)
        assert raw_small is not own and not shares(raw_small[1], own[1])
        assert small_native[donor_key(3584, False)] is raw_small
        assert _launch(lopsided, 3584, packed=False) is raw_small
        assert _launch(lopsided, 3584) is own, "the fallback, never raw's pair"
        cuda.capturing = True
        assert _launch(lopsided, 3584) is own
        assert _launch(lopsided, 3584, packed=False) is raw_small
        cuda.capturing = False
        assert lopsided.runner.allocations == 2

        # A cold capture still refuses, even with the pool warmed by another layer
        # and this layer's raw slot there to be adopted: nothing was ever warmed
        # for this bucket on this stream, and a refusal allocates and retains
        # nothing and adopts nothing.
        cuda.stream = 33
        pooled = _launch(control, 3072)
        _assert_pooled_view(pooled, 3072, pool._pairs[33])
        assert list(pool._pairs) == [33]
        cuda.capturing = True
        try:
            _launch(tile, FULL_ROWS)
            raise AssertionError("cold packed capture must refuse")
        except RuntimeError as error:
            assert "warmed first" in str(error)
        cuda.capturing = False
        assert native[donor_key(FULL_ROWS, False)] is raw, "raw was not adopted"
        assert declined_key(FULL_ROWS, 33) not in native, "the refusal retained nothing"
        assert tile.runner.allocations == 3

        # One cap over one set of handles: 11 and 22 hold retained fallbacks and
        # 33 holds a shared pair, so exactly one handle is left and 44 takes it --
        # two limits, one for the pairs and one for the fallbacks, would have left
        # room for six streams here.
        assert set(pool._admitted) == {11, 22, 33}
        cuda.stream = 44
        assert _launch(tile, FULL_ROWS) is native[declined_key(FULL_ROWS, 44)]
        assert set(pool._admitted) == {11, 22, 33, 44}
        assert tile.runner.allocations == 4

        # A stream past the cap is turned onto the donor's path before the pop and
        # before the capture refusal, so it gets the donor's own rules: the pair at
        # the donor's key kept warm for its next call, a capture of it that
        # allocates nothing, and no entry and no handle of its own.
        cuda.stream = 55
        assert _launch(tile, FULL_ROWS) is raw, "the donor's key, not a fresh pair"
        assert _launch(tile, FULL_ROWS) is raw
        cuda.capturing = True
        assert _launch(tile, FULL_ROWS) is raw, "an over-cap warm capture reuses it"
        cuda.capturing = False
        assert declined_key(FULL_ROWS, 55) not in native
        assert tile.runner.allocations == 4, "the over-cap launches allocated nothing"
        assert set(pool._admitted) == {11, 22, 33, 44}

        # Eviction and pinning: the bucket a capture recorded keeps even a retained
        # fallback, a bucket nothing captured does not, and a real pooled 4096 entry
        # of an admitted stream stays pinned where a smaller pooled entry goes with
        # the ladder.
        cuda.stream = 11
        tile.runner.distorted = (3072,)
        small_decline = _launch(tile, 3072)
        assert tuple(small_decline[2].shape) != sf_shape(3072)
        assert native[declined_key(3072)] is small_decline
        _launch(tile, 64)
        assert declined_key(3072, 11) not in native, "an uncaptured bucket gives back"
        assert native[declined_key(FULL_ROWS, 11)] is wide, "a captured bucket keeps it"
        assert (64, HIDDEN, False) in native
        ladder_full = _launch(ladder, FULL_ROWS)
        ladder_small = _launch(ladder, 3072)
        _assert_pooled_view(ladder_small, 3072, pool._pairs[11])
        _launch(ladder, 64)
        assert (
            ladder.runner._native_workspaces[pooled_key(FULL_ROWS, 11)] is ladder_full
        ), "the 4096 pooled entry is pinned"
        assert pooled_key(3072, 11) not in ladder.runner._native_workspaces
        assert list(pool._pairs) == [33, 11]
        assert set(pool._admitted) == {11, 22, 33, 44}

        # The same over-cap stream where nothing was ever warmed at the donor's key
        # -- its own pool, four decline-only streams, and no raw dispatch anywhere:
        # the donor's own caching still gives it one pair on its first call, the
        # same pair on its next, and a capture that allocates nothing, and it adds
        # no handle and no entry of its own.
        lone_pool = MOD.Shared4096Intermediate()
        lone = _bound_experts(lone_pool, 1)[0]
        lone.runner._packed_fc1_m64 = lambda x: False
        lone_native = lone.runner._native_workspaces
        for handle in (11, 22, 33, 44):
            cuda.stream = handle
            warm = _launch(lone, FULL_ROWS)
            assert warm is lone_native[declined_key(FULL_ROWS, handle)]
        assert set(lone_pool._admitted) == {11, 22, 33, 44}
        assert list(lone_pool._pairs) == [], "not one shared pair was allocated"
        assert lone.runner.allocations == 4
        cuda.stream = 55
        over = _launch(lone, FULL_ROWS)
        assert lone.runner.allocations == 5, "its own donor pair, once"
        assert _launch(lone, FULL_ROWS) is over, "reused off the donor's own key"
        cuda.capturing = True
        assert _launch(lone, FULL_ROWS) is over, "and captured with no allocation"
        cuda.capturing = False
        assert lone.runner.allocations == 5
        assert declined_key(FULL_ROWS, 55) not in lone_native


def test_controls_keep_their_own_scratch():
    with Cuda() as cuda:
        model, pool, experts = _pooled_model()
        pooled = _launch(experts[0], FULL_ROWS)
        assert pool._pairs[cuda.stream][0] is pooled[1]

        # An unpooled bucket, and the uncompressed dispatch of a pooled one:
        # both stay the donor's, in the donor's own slot and its own pair.
        for rows, packed in ((64, True), (1024, True), (8192, True), (3072, False)):
            scratch = _launch(experts[0], rows, packed=packed)
            assert not _pool_holds(pool, scratch[1]), f"bucket {rows} packed={packed}"
            assert scratch[3][0] != 64, "only the packed default at 4096 shows M64"
        assert experts[0].runner._native_workspaces[donor_key(3072, False)][1] is (
            scratch[1]
        ), "the raw launch's pair stayed cached for its next call"
        assert _launch(experts[0], FULL_ROWS)[1] is pooled[1]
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
        assert _launch(other, FULL_ROWS)[1] is not pooled[1]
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
        assert _launch(draft_experts[0], FULL_ROWS)[1] is not pooled[1]
        assert len(draft_pool._pairs) == 1 and len(pool._pairs) == 1

        # Switch off: nothing is stamped, so no runner is offered a pool at all.
        del os.environ[MOD.SHARE_4096_ENV]
        off = _model()
        assert MOD.stamp_shared_4096_scratch(off) == 0
        assert (
            getattr(off.layers[0].moe_runner_config, MOD.SHARE_4096_STAMP, None) is None
        )

        # A reload re-stamps the same model and reuses its pool, so one model never
        # holds two pairs and its graphs keep their pointers.
        os.environ[MOD.SHARE_4096_ENV] = "1"
        assert MOD.stamp_shared_4096_scratch(model) == LAYERS
        assert model._penny_moe_4096_scratch is pool


def test_journal_says_sharing_not_launches():
    with Cuda(), mock.patch.object(MOD.logger, "info") as info:
        _, pool, experts = _pooled_model()
        _launch(experts[0], 3584)
        _launch(experts[1], 3584)
        _launch(experts[2], 3072)
        smaller = [
            call.args[0] % call.args[1:]
            for call in info.call_args_list
            if "reusing shared" in call.args[0]
        ]
        assert smaller == [
            "SGLANG_PENNY_SHARE_MOE_4096: packed MoE %d rows reusing shared "
            "4096-row Q/SF storage" % bucket
            for bucket in (3584, 3072)
        ], "once per smaller bucket, storage only, no prelaunch success claims"
        _launch(experts[3], 3584)
        assert (
            sum("reusing shared" in call.args[0] for call in info.call_args_list) == 2
        ), "once only"


def test_hot_path_and_model_wiring():
    import inspect

    hot = inspect.getsource(MOD.Shared4096Intermediate) + inspect.getsource(
        MOD._install_shared_4096
    )
    for forbidden in (
        "synchronize",
        "record_stream",
        "Event(",
        ".cpu()",
        ".item()",
        "zeros_like",  # nothing but the pool's one allocation is ever zeroed
        "empty_like",
    ):
        assert forbidden not in hot, forbidden
    assert hot.count("torch.zeros(") == 1, "sf is zero-initialised once, per stream"

    source = open(MODEL_FILE).read()
    hook = source[source.index("def post_load_weights") :]
    assert "stamp_shared_4096_scratch(self)" in hook
    stamp = hook.index("stamp_shared_4096_scratch(self)")
    assert stamp < hook.index(
        "if not online_fp8_enabled()"
    ), "the stamp must survive this hook's online-FP8 early return"
    assert hook[:stamp].count("def ") == 1, "the stamp is the first thing the hook does"


def main():
    for name in sorted(globals()):
        if name.startswith("test_"):
            globals()[name]()
            print(f"ok  {name}")
    print(
        f"\n{LAYERS} layers x {len(BUCKETS)} buckets of donor pair, pooled to "
        f"{PAIR_BYTES} B (the full pair) per stream; every smaller bucket "
        f"(smallest donor pair {q_shape(1792)[0] * (INTER // 2) + sf_shape(1792)[0] * SF_COLS} B) "
        f"a view of it; {LAYERS * ROUTE_META_BYTES} B of route metadata stays layer-private"
    )


if __name__ == "__main__":
    main()
