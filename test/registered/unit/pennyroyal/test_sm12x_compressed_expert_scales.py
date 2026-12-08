"""CPU-only checks for the startup-selected SM12x packed expert block scales.

The selector (``--moe-runner-backend flashinfer_sm12x_nvfp4_penny``) replaces a
Flash-Next TP1 layer's resident block scales with a 4-bit range-plus-literal container,
and what holds it together is not one behaviour but four invariants, all of them checkable
without a device:

* the *format*: a packed layer expands back to the bytes it was packed from, bit for
  bit, through the same operations the prefill path runs -- including a layer whose
  matrices split between encoded and raw, and a matrix whose literals sit outside any
  window (non-canonical E4M3 patterns and the escape seam included);
* the *ownership*: the container is the layer's only resident copy, the canonical
  scratch is one allocation claimed once per device, and the second geometry that would
  want a second one is refused rather than quietly allocated;
* the *dispatch*: a container is never handed to a launch mask that would cp.async the
  bytes it meant to decode, and the gate refuses the topologies whose concurrency the
  single scratch cannot survive;
* the *stock path*: under the prepared selector nothing is packed, nothing is released,
  and the layer's registered parameters stay the kernel's view, exactly as before -- and a
  stale copy of the retired private flag cannot move that line.

Kernel numerics, graph capture and the served token rate are qualified on the RTX PRO
6000; nothing here claims them.  What is claimed is that the bytes are right, that the
memory accounting is honest, and that the launch that reads them is handed a container it
can decode.
"""

import contextlib
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
MANIFEST = REPO / "scripts" / "pennyroyal" / "flashinfer" / "accepted-sources.json"
CSF_PATCH = "patches/sm12x-csf-source.patch"
DONOR_MOE = "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_nvfp4_w4a4.py"
DONOR_DESC = "b91b043293176c7cb1e8833c1a86a0197f2d81416071fcbbb34b6b019812127f"
DIGEST = re.compile(r"\A[0-9a-f]{64}\Z")

#: the modular-prefill producers added by the mailbox's second message
MODULAR_SOURCES = [
    "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_fp4_fc1_act_q1.py",
    "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/kernel_moe_fp4_fc1_act_q1.py",
    "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_fp4_fc2_finalize.py",
    "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/kernel_moe_fp4_fc2_finalize.py",
    "flashinfer/fused_moe/cute_dsl/blackwell_sm12x/_moe_utils/sm12x_blockscaled_layout.py",
]

RUNTIME_IMPORT_ERROR = None
try:
    import torch

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.moe_runner import flashinfer_sm12x_nvfp4 as sm12x
    from sglang.srt.layers.moe.moe_runner import sm12x_csf as csf
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )
    from sglang.srt.model_executor.model_runner_components import weight_updater
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        WeightUpdater,
    )
except Exception as error:  # pragma: no cover - an incomplete dev environment
    envs = sm12x = csf = MoeRunnerBackend = None
    ModelOptNvFp4FusedMoEMethod = WeightUpdater = None
    RUNTIME_IMPORT_ERROR = error

needs_runtime = pytest.mark.skipif(
    csf is None, reason=f"sglang.srt is not importable: {RUNTIME_IMPORT_ERROR}"
)

# One shape for both of this mode's test files -- hidden 512, intermediate 512, 16 KiB
# matrices -- because the process deliberately keeps one canonical scale scratch: a second
# geometry in the same process is the refusal the check below pins, not something a second
# test file may trip on its way past.
GEOM = None  # filled in once csf is importable
if csf is not None:
    GEOM = csf.ScaleGeometry(experts=2, hidden_size=512, intermediate_size=512)


# --- fixtures and helpers -------------------------------------------------------------
def prepared(rng, raw=(), escape=0.07, shape=GEOM):
    """Donor-layout prepared scale tensors, mostly inside one window, some forced raw."""
    shape13, shape2 = shape.prepared_shape13(), shape.prepared_shape2()
    w13, w2 = np.zeros(shape13, np.uint8), np.zeros(shape2, np.uint8)
    half = shape13[1] // 2
    for expert in range(shape.experts):
        for kind in (csf.KIND_GATE, csf.KIND_UP):
            src = _matrix(rng, shape.n13, raw=(expert, kind) in raw, escape=escape)
            w13[expert, kind * half : (kind + 1) * half] = src.reshape(half, shape13[2])
        src = _matrix(rng, shape.n2, raw=(expert, csf.KIND_DOWN) in raw, escape=escape)
        w2[expert] = src.reshape(shape2[1], shape2[2])
    return torch.from_numpy(w13), torch.from_numpy(w2)


def _matrix(rng, n, raw, escape):
    if raw:  # flat over the whole byte space: no 15-wide window covers it
        return rng.integers(0, 256, size=n, dtype=np.uint8)
    base = int(rng.integers(0, 242))
    out = (base + rng.integers(0, csf.SPAN, size=n)).astype(np.uint8)
    mask = rng.random(n) < escape
    out[mask] = rng.integers(0, 256, size=int(mask.sum()), dtype=np.uint8)
    return out


class _Runner:
    """A stand-in for the model runner that owns a load's canonical scale scratch."""


def pack(w13, w2, device="cpu", owner=None):
    """Pack one layer the way a weight load does: inside the runner that owns the scratch.

    ``owner`` is how a test asks for a *specific* scope; left out, the pack gets a runner of
    its own, which is what keeps the layer fixtures independent of each other.
    """
    with csf.scale_scratch_owner(owner or _Runner()):
        return csf.Sm12xCompressedScales.pack(
            geom=GEOM,
            w13_sf=w13.view(torch.uint8),
            w2_sf=w2.view(torch.uint8),
            device=torch.device(device),
        )


def target_request(**over):
    """One target preflight call: the maintained FR-Spec launch, overridden field by field."""
    base = dict(
        moe_runner_backend=csf.PACKED_SCALE_SELECTOR if csf is not None else None,
        quantization="modelopt_fp4",
        is_draft_worker=False,
        tp_size=1,
        a2a_backend="none",
        concurrent_streams=False,
        batch_overlap=False,
        weight_cache=False,
        cpu_offload=False,
        speculative_algorithm="NEXTN",
        draft_quantization=None,
    )
    base.update(over)
    return csf.TargetRequest(**base)


def _launch_refusals(target=None, draft=None, tp=1):
    """What a launch carrying these selections is told, through ``ServerArgs``.

    Only a draft asked to pack is refused where arguments resolve. Everything else the
    packed selector asks is answered where the answer is known: the launcher and the runner
    preflight see the topology before a checkpoint is read, the loader preflight sees the
    quantization the model actually has, the layer sees its geometry. The rename added no
    validation matrix of its own to argument resolution.
    """
    from sglang.srt.server_args import ServerArgs

    fields = {"model_path": "dummy", "tp_size": tp}
    if target:
        fields["moe_runner_backend"] = target
    if draft:
        fields["speculative_moe_runner_backend"] = draft
    try:
        ServerArgs(**fields).resolve_once()
    except ValueError as exc:
        return str(exc)
    return None


@contextlib.contextmanager
def _retired_flag_set(value="1"):
    """The private packing flag, present in the environment for one assertion."""
    backup = os.environ.get(csf.RETIRED_PACKED_FLAG)
    os.environ[csf.RETIRED_PACKED_FLAG] = value
    try:
        yield
    finally:
        if backup is None:
            os.environ.pop(csf.RETIRED_PACKED_FLAG, None)
        else:
            os.environ[csf.RETIRED_PACKED_FLAG] = backup


def select(monkeypatch, backend):
    """Put a resolved startup selection in front of the loader.

    Packing is answered by re-reading the selection the launch publishes, not by whatever a
    config object remembers, so a check drives the same flag production consults. Monkeypatch
    takes it back at teardown.
    """
    from sglang.srt.runtime_context import get_flags

    monkeypatch.setattr(get_flags().moe, "runner_backend", backend)


def request(**over):
    base = dict(
        geometry=GEOM,
        is_gated=True,
        swiglu_default=True,
        tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        a2a_backend="none",
        concurrent_streams=False,
        batch_overlap=False,
        weight_cache=False,
        cpu_offload=False,
        speculative_algorithm=None,
        draft_quantization=None,
    )
    base.update(over)
    return csf.CompressionRequest(**base)


# --- the format: bit-exact both ways, raw fallback included ---------------------------
@needs_runtime
def test_packed_layer_expands_byte_exactly():
    rng = np.random.default_rng(11)
    w13, w2 = prepared(rng)
    scales = pack(w13, w2)
    assert scales is not None
    assert scales.stats["raw_entries"] == 0, scales.stats
    scales.expand_into(verify_against=(w13, w2))
    assert torch.equal(scales.views[True].view(torch.uint8), w13.view(torch.uint8))
    assert torch.equal(scales.views[False].view(torch.uint8), w2.view(torch.uint8))


@needs_runtime
def test_mixed_raw_and_compressed_layer_expands_byte_exactly():
    """A layer that is part container, part raw slab, and still exactly itself."""
    rng = np.random.default_rng(12)
    # One gate half and one down matrix of the layer fall back; the other four matrices
    # encode. Any more raw and this geometry would decline the layer as a whole, which is
    # the unprofitable answer the check below the pack makes.
    raw = ((0, csf.KIND_GATE), (1, csf.KIND_DOWN))
    w13, w2 = prepared(rng, raw=raw)
    scales = pack(w13, w2)
    assert scales is not None, scales
    assert scales.stats["raw_entries"] == len(raw), scales.stats
    # Only the raw matrices' own bytes are stored, each at its own projection's size: a
    # gate, an up and a down matrix, not a slab the layer keeps for the fallback.
    assert scales.stats["raw_matrix_bytes"] == sum(
        GEOM.matrix_bytes(kind != csf.KIND_DOWN) for _, kind in raw
    ), scales.stats
    scales.expand_into(verify_against=(w13, w2))
    assert torch.equal(scales.views[True].view(torch.uint8), w13.view(torch.uint8))
    assert torch.equal(scales.views[False].view(torch.uint8), w2.view(torch.uint8))


@needs_runtime
def test_literal_bytes_survive_the_escape_seam_and_non_canonical_patterns():
    """Every byte value round-trips, including the ones E4M3 calls NaN and the seams."""
    n = GEOM.n13
    base = 240  # the window [240, 254]; the wrapped 0xFF and 0x7F are escapes
    w13_sf = np.zeros((GEOM.experts, 2 * n), np.uint8)
    for row in range(GEOM.experts * 2):
        m = (base + np.arange(n, dtype=np.uint16) % csf.SPAN).astype(np.uint8)
        m[7] = m[8] = m[9] = 0xFF
        m[n // 2] = m[n // 2 + 1] = 0x7F
        m[31], m[32] = 0x00, 0x01  # the very bottom of the space, at a group seam
        w13_sf[row // 2, (row % 2) * n : (row % 2 + 1) * n] = m
    w13 = torch.from_numpy(w13_sf.reshape(GEOM.prepared_shape13()))
    _, w2 = prepared(np.random.default_rng(5))
    scales = pack(w13, w2)
    assert scales is not None, "a 7% escape-rate layer must not be declined"
    assert scales.stats["literal_bytes"] > 0
    scales.expand_into(verify_against=(w13, w2))
    assert torch.equal(scales.views[True].view(torch.uint8), w13.view(torch.uint8))


@needs_runtime
def test_unprofitable_layer_is_declined_and_left_stock():
    """The packer's own raw-fallback rule one level up: no container, no scratch claim.

    A raw matrix keeps its whole prepared copy *and* its placeholder code region, so a
    layer with too few encodable matrices would ship larger than the bytes it replaces.
    """
    everything = tuple((e, k) for e in range(GEOM.experts) for k in (0, 1, 2))
    assert pack(*prepared(np.random.default_rng(13), raw=everything)) is None
    assert (
        pack(*prepared(np.random.default_rng(14), raw=everything[:11])) is None
    ), "one encodable matrix in twelve must not be worth a container"
    # A layer with enough left to gain is packed, and says how much it saved.
    some = pack(*prepared(np.random.default_rng(15), raw=everything[:2]))
    assert some is not None and some.stats["raw_entries"] == 2
    assert some.resident_bytes() < some.stats["prepared_bytes"]


@needs_runtime
def test_descriptor_offsets_are_the_uniform_strides_the_expander_reads():
    """The kernel reaches streams by offset and the expander by stride: they agree.

    Raw rows are the exception the rule allows -- their word 0 names their own slab, not
    a code stream -- so the check is made over the rows that were encoded, and it is the
    same check the packer runs on the host before uploading.
    """
    scales = pack(
        *prepared(
            np.random.default_rng(15), raw=((0, csf.KIND_GATE), (1, csf.KIND_DOWN))
        )
    )
    table = scales.desc.view(GEOM.experts, 3, csf.DESC_WORDS).cpu().numpy()
    for kind, w13 in (
        (csf.KIND_GATE, True),
        (csf.KIND_UP, True),
        (csf.KIND_DOWN, False),
    ):
        n = GEOM.matrix_bytes(w13)
        stride, column, flags = n // 2, table[:, kind, 0], table[:, kind, 4]
        encoded = ((flags >> 8) & 0xF) != csf.FMT_RAW
        # One descriptor column per expert, one destination row per expert-matrix: the
        # gate and up columns address alternating rows of the w13 slab.
        destination_rows = (
            2 * np.arange(GEOM.experts) + kind if w13 else np.arange(GEOM.experts)
        )
        want = (
            scales.regions["codes13" if w13 else "codes2"] + stride * destination_rows
        )
        assert np.array_equal(column[encoded], want[encoded]), (kind, column, want)


# --- the shared scratch ---------------------------------------------------------------
@needs_runtime
def test_scratch_is_one_allocation_whose_canonical_region_is_the_prepared_slab():
    scales = pack(*prepared(np.random.default_rng(16)))
    scratch = scales.scratch
    assert scratch.storage.numel() == scratch.retained_bytes
    assert scratch.canonical_bytes == GEOM.slab13() + GEOM.slab2()
    # The published views are windows into the one allocation, not copies of it.
    for view in scales.views.values():
        assert view.data_ptr() >= scratch.storage.data_ptr()
        assert view.data_ptr() < scratch.storage.data_ptr() + scratch.retained_bytes
    assert scratch.lut.numel() == (csf.MAX_BASE + 1) * 256
    assert "in one allocation" in scratch.report()


@needs_runtime
def test_a_second_geometry_refuses_the_shared_scratch_instead_of_growing_it():
    """One owner, one geometry: a second expert shape is a refusal, not a second buffer."""
    owner = _Runner()
    scales = pack(*prepared(np.random.default_rng(17)), owner=owner)
    other = csf.ScaleGeometry(experts=4, hidden_size=512, intermediate_size=256)
    with csf.scale_scratch_owner(owner):
        with pytest.raises(ValueError, match="one canonical scale scratch"):
            csf.scale_scratch(other, torch.device("cpu"))
    assert scales.scratch.geom == GEOM
    assert (
        getattr(owner, csf.SCALE_SCRATCH_ATTR) is scales.scratch
    ), "the refusal grew nothing"


@needs_runtime
def test_the_layer_holds_nothing_but_the_container_after_packing():
    """The registered parameters may be released: nothing here aliases them."""
    rng = np.random.default_rng(18)
    w13, w2 = prepared(rng)
    scales = pack(w13, w2)
    sources = [w13.untyped_storage(), w2.untyped_storage()]
    import weakref

    refs = [weakref.ref(s) for s in sources]
    del w13, w2, sources
    import gc

    gc.collect()
    assert all(
        ref() is None for ref in refs
    ), "the container aliased the prepared scales"
    # What it does keep, and only this:
    assert scales.resident_bytes() == (
        scales.blob.numel()
        + scales.desc.numel()
        + sum(t.numel() * 4 for t in scales.meta.values())
    )


@needs_runtime
def test_expansion_is_idempotent_and_refuses_a_view_it_did_not_publish():
    """The rewrite is a function of the container alone -- and of nothing else.

    Two launches in a row, with the scratch left as some other layer put it, and then a
    destination that is the right shape in the wrong storage: the first must agree with
    the packed bytes both times, the second must be a refusal rather than a silent write
    into somebody else's scales.
    """
    rng = np.random.default_rng(19)
    w13, w2 = prepared(rng)
    scales = pack(w13, w2)
    # Dirty the canonical region: those are the bytes the rewrite must fully replace. The
    # code-byte table rides in the tail of the same allocation and is derived once at build.
    scales.scratch.storage.narrow(0, 0, scales.scratch.canonical_bytes).fill_(0xA5)
    for _ in range(2):
        scales.expand(scales.views[True], scales.views[False])
        assert torch.equal(scales.views[True].view(torch.uint8), w13.view(torch.uint8))
        assert torch.equal(scales.views[False].view(torch.uint8), w2.view(torch.uint8))
    stranger = torch.zeros_like(scales.views[True])
    with pytest.raises(ValueError, match="canonical scale scratch"):
        scales.expand(stranger, scales.views[False])
    with pytest.raises(ValueError, match="canonical scale scratch"):
        scales.expand(scales.views[False], scales.views[False])


# --- the gate and the dispatch contract ----------------------------------------------
@needs_runtime
def test_gate_accepts_the_maintained_launch_only():
    assert csf.launch_rejection_reason(request()) is None
    next_geom = csf.ScaleGeometry.for_layer(
        num_experts=512, hidden_size=2560, intermediate_size=640
    )
    assert csf.launch_rejection_reason(request(geometry=next_geom)) is None
    for field, reason in (
        ("tp_size", "tp_size=2"),
        ("moe_tp_size", "moe_tp_size=2"),
        ("moe_ep_size", "moe_ep_size=2"),
        ("a2a_backend", "moe_a2a_backend"),
        ("concurrent_streams", "--enable-pdmux"),
        ("batch_overlap", "overlap"),
        ("weight_cache", "--weight-cache-mode"),
        ("cpu_offload", "--cpu-offload-gb"),
        ("swiglu_default", "clamped"),
        ("is_gated", "ungated"),
    ):
        over = {
            field: (
                2
                if field.endswith("size")
                else ("deepep" if field == "a2a_backend" else True)
            )
        }
        if field == "is_gated":
            over = {"is_gated": False}
        if field == "swiglu_default":
            over = {"swiglu_default": False}
        got = csf.launch_rejection_reason(request(**over))
        assert got and reason in got, (field, got)


@needs_runtime
def test_gate_keeps_a_quantized_draft_on_the_stock_path():
    reason = csf.launch_rejection_reason(
        request(speculative_algorithm="NEXTN", draft_quantization="modelopt_fp4")
    )
    assert reason and "draft" in reason, reason
    for unquant in ("unquant", "unquantized", None, ""):
        assert (
            csf.launch_rejection_reason(
                request(speculative_algorithm="NEXTN", draft_quantization=unquant)
            )
            is None
        )


@needs_runtime
def test_container_is_not_handed_to_a_mask_it_cannot_decode():
    scales = pack(*prepared(np.random.default_rng(20)))
    assert scales.dispatch_check() is None  # the mask this integration packs for
    assert scales.dispatch_check(csf.CSF_LAUNCH | csf.CSF_GATE_TILE) is None
    assert (
        scales.dispatch_check(csf.CSF_DOWN) is not None
    )  # tiled gate/up, physical mask
    assert scales.dispatch_check(csf.CSF_GATE_TILE | csf.CSF_UP_TILE) is not None
    assert scales.arguments()[0] == csf.CSF_LAUNCH
    assert scales.arguments() == (
        csf.CSF_LAUNCH,
        scales.blob,
        scales.desc,
    ), "a layer that kept its prepared slab speaks the three-item protocol it always spoke"


@needs_runtime
def test_the_stand_in_licence_needs_the_pairing_check_and_the_release():
    """The licence is earned twice over: a proven order pairing, and a released slab.

    A launch may bind 16 bytes in place of the prepared scales only for a mask whose stored
    orders the container proved, and the packaged launch cannot work that out for itself --
    the format nibbles live behind the descriptor on the device, and reading them back per
    launch is what the mode exists to avoid. So :meth:`arguments` keeps its established three
    items for every caller that still holds the slab (a carrier that predates the licence
    cannot even tell the difference), and attaches the proven mask as a fourth only for the
    route that gave the slab up -- and only for that exact mask, not for one whose bits
    merely cover every projection.
    """
    scales = pack(*prepared(np.random.default_rng(35)))
    assert scales.dispatch_check(7) is not None  # physical gate/up, tile-ordered bytes
    assert scales.verified_launch == 0, "a refused check proves nothing"
    assert len(scales.arguments()) == len(scales.arguments(7)) == 3
    assert scales.dispatch_check(csf.CSF_LAUNCH) is None
    assert scales.verified_launch == csf.CSF_LAUNCH
    assert (
        len(scales.arguments()) == 3
    ), "the slab is resident, so there is nothing to licence"
    scales.release_scratch()
    assert scales.arguments() == (
        csf.CSF_LAUNCH,
        scales.blob,
        scales.desc,
        csf.CSF_LAUNCH,
    )
    assert len(scales.arguments(7)) == 3, "the licence is for the mask that was checked"
    assert (
        len(scales.arguments(csf.CSF_LAUNCH | 1 | 2)) == 3
    ), "and it is not a subset claim: 31 also decodes everything, and was never checked"


# --- the stock path and the refusal of hot mutation ----------------------------------
@needs_runtime
def test_launch_refusal_is_early_and_names_the_startup_only_selection():
    """Every update path asks the packed layer before it touches anything, and names
    the selector that made the layer packed rather than the flag that used to."""
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    layer = SimpleNamespace(_sm12x_nvfp4_scales_packed=True, quant_method=method)
    for op in (
        "update_weights_from_disk",
        "update_weights_from_tensor (flattened bucket)",
        "update_weights_from_distributed",
        "update_weights_from_ipc",
    ):
        reason = method.rejects_weight_update(layer, op)
        assert reason and op in reason, (op, reason)
        assert csf.PACKED_SCALE_SELECTOR in reason
        assert (
            csf.RETIRED_PACKED_FLAG not in reason
        ), "the refusal still blames the flag"
    assert (
        method.rejects_weight_update(SimpleNamespace(), "update_weights_from_disk")
        is None
    )

    asked = []

    class Model:
        """One packed MoE layer: the answer lives on the layer, as it does in the model."""

        def named_modules(self):
            yield "model.layers.0.mlp.experts", layer

    updater = WeightUpdater(
        tp_rank=0,
        device="cuda",
        gpu_id=0,
        model_config=SimpleNamespace(),
        custom_weight_loaders={},
        get_model=lambda: Model(),
        update_model_fields=lambda **kwargs: asked.append(kwargs),
        recapture_cuda_graph=lambda: asked.append("recapture"),
        get_model_runner=lambda: SimpleNamespace(
            server_args=SimpleNamespace(weight_cache_mode="off")
        ),
    )
    assert weight_updater._packed_scale_rejection(
        updater.get_model(), "update_weights_from_disk"
    )
    ok, message = updater.update_weights_from_disk(
        model_path="/tmp/whatever", load_format="auto"
    )
    assert not ok and "packed" in message, message
    assert asked == [], f"a refused update moved engine state: {asked}"
    ok, message = updater.update_weights_from_tensor(
        [("model.layers.0.mlp.experts.w1_weight", object())]
    )
    assert not ok and "packed" in message, message
    ok, message = updater.update_weights_from_distributed(
        ["model.layers.0.mlp.experts.w1_weight"], [torch.uint8], [(1,)], "g"
    )
    assert not ok and "packed" in message, message


@needs_runtime
def test_stock_launch_is_unchanged_and_packs_nothing(monkeypatch):
    """The prepared selector is the incumbent behaviour, and the retired flag is inert.

    The name of the selector decides the representation; the private flag that used to
    decide it is read by nothing in the runtime, so a stale copy in an operator's shell
    leaves this launch exactly the launch it would otherwise have been.
    """
    assert not hasattr(envs, csf.RETIRED_PACKED_FLAG), "the flag came back as a setting"
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    method._moe_runner_backend = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4
    select(monkeypatch, MoeRunnerBackend.FLASHINFER_SM12X_NVFP4)
    layer = SimpleNamespace(
        num_local_experts=GEOM.experts,
        moe_tp_size=1,
        moe_ep_size=1,
        hidden_size=GEOM.hidden_size,
    )
    config = SimpleNamespace(
        is_gated=True, gemm1_clamp_limit=None, swiglu_limit=None, gemm1_alpha=None
    )
    monkeypatch.setenv("SGLANG_DISABLE_CUDNN_CHECK", "1")
    monkeypatch.setenv(csf.RETIRED_PACKED_FLAG, "1")
    assert method._sm12x_compression_requested(
        layer, config, GEOM.hidden_size, GEOM.intermediate_size
    ) == (
        False,
        None,
    ), "a stale flag moved the scale format under the prepared selector"
    experts = sm12x.Sm12xNvfp4Experts(runner=object(), max_num_tokens=8)
    assert experts.scales is None, "an expert object that never packed grew scales"


@needs_runtime
def test_packed_prefill_expansion_touches_every_byte_of_the_scratch():
    """Raw entries are rewritten too: no stale byte from a previous layer may survive.

    The whole canonical region is the claim, so the whole canonical region is dirted; the
    derived code-byte table in the allocation's tail is built once, not expanded.
    """
    rng = np.random.default_rng(21)
    w13, w2 = prepared(rng, raw=((0, 0), (1, 1)))
    scales = pack(w13, w2)
    # Dirty the canonical region: those are the bytes the rewrite must fully replace. The
    # code-byte table rides in the tail of the same allocation and is derived once at build.
    scales.scratch.storage.narrow(0, 0, scales.scratch.canonical_bytes).fill_(0xA5)
    scales.expand(scales.views[True], scales.views[False])
    for view, want in ((scales.views[True], w13), (scales.views[False], w2)):
        bytes_ = view.view(torch.uint8)
        assert torch.equal(bytes_, want.view(torch.uint8))
        assert (bytes_ != 0xA5).all() or torch.equal(bytes_, want.view(torch.uint8))


# --- the source carry ---------------------------------------------------------------
@needs_runtime
def test_the_packed_scale_staging_is_a_declared_part_of_the_flashinfer_identity():
    import json

    source = json.loads(MANIFEST.read_text())
    by_name = {entry["patch"]: entry for entry in source["patches"]}
    assert set(by_name) == {
        "patches/moe-source.patch",
        "patches/gdn-source.patch",
        CSF_PATCH,
        "patches/asan-include-compat.patch",
    }
    # The two fingerprinted fixes stay the pair; the build guard stays last.
    assert list(by_name).index("patches/asan-include-compat.patch") == len(by_name) - 1
    entry = by_name[CSF_PATCH]
    assert entry["root"] == "..", entry
    assert [spec["path"] for spec in entry["files"]] == [
        DONOR_MOE,
        "flashinfer/fused_moe/runners.py",
        *MODULAR_SOURCES,
    ]
    assert entry["files"][0]["stock_sha256"] == DONOR_MOE_SHA
    for spec in entry["files"]:
        assert DIGEST.match(spec["stock_sha256"]) and DIGEST.match(
            spec["accepted_sha256"]
        )
        assert spec["stock_sha256"] != spec["accepted_sha256"], spec["path"]
    mailbox = (REPO / "scripts/pennyroyal/flashinfer" / entry["patch"]).read_text()
    assert (
        "19ec240100aba8b94c27df7e6f0604ceca740cc0" in mailbox
        or "19ec240100aba8b94c27df7e6f0604ceca740cc0" in entry["attribution"]
    )
    for commit in entry["commits"]:
        assert mailbox.count(f"From {commit} ") == 1, commit
    # The accepted sources of all three messages, and only those: one diff per file per
    # message that touches it (runners.py moves in all three, and the modular staging and
    # the stand-in bindings each move the five CuTe-DSL files), and no other backend here.
    assert mailbox.count("diff --git") == 14, mailbox
    assert "fused_moe/cute_dsl/blackwell_sm12x" in mailbox
    assert "trtllm" not in mailbox and "cutlass_fused_moe" not in mailbox


DONOR_MOE_SHA = DONOR_DESC


# --- the preflight, the common refusal, the owner, the launcher -------------------------
@needs_runtime
def test_an_incompatible_request_is_refused_before_anything_is_built_or_mutated(
    monkeypatch,
):
    """A profitable layer, the packed selector, a TP2 launch: nothing may happen at all.

    The distinction this check exists for is the one between *incompatible* (refuse) and
    *not worth it* (log and stay stock): the same input tensors, with the same encoder,
    answer differently, and the refusal must arrive before the pack, before the runner is
    built, before the weights are reordered and before a scale parameter is given up.
    """
    rng = np.random.default_rng(23)
    w13, w2 = prepared(rng)
    scales = pack(w13, w2)
    assert (
        scales is not None
    ), "the input has to be worth packing, or the test proves nothing"

    built = []
    monkeypatch.setattr(
        sm12x.Sm12xNvfp4Experts,
        "build",
        staticmethod(lambda **kwargs: built.append(kwargs) or object()),
    )
    layer = SimpleNamespace(
        num_local_experts=GEOM.experts,
        moe_tp_size=2,
        moe_ep_size=1,
        top_k=2,
        moe_runner_config=SimpleNamespace(
            is_gated=True, gemm1_clamp_limit=None, swiglu_limit=None, gemm1_alpha=None
        ),
        w13_weight=torch.zeros(
            GEOM.experts,
            2 * GEOM.intermediate_size,
            GEOM.hidden_size // 2,
            dtype=torch.uint8,
        ),
        w2_weight=torch.zeros(
            GEOM.experts,
            GEOM.hidden_size,
            GEOM.intermediate_size // 2,
            dtype=torch.uint8,
        ),
        w13_weight_scale=w13.view(GEOM.prepared_shape(True)),
        w2_weight_scale=w2.view(GEOM.prepared_shape(False)),
        w13_weight_scale_2=torch.ones(GEOM.experts, dtype=torch.float32),
        w2_weight_scale_2=torch.ones(GEOM.experts, dtype=torch.float32),
        w13_input_scale_quant=torch.ones(1, dtype=torch.float32),
        w2_input_scale_quant=torch.ones(1, dtype=torch.float32),
    )
    before = (layer.w13_weight.data_ptr(), layer.w13_weight_scale.data_ptr())
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    # The refusal is the selector's answer, so the layer is built on the Penny name and no
    # environment variable is set at all.
    method._moe_runner_backend = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY
    select(monkeypatch, MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY)
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(
        rc,
        "get_server_args",
        lambda: SimpleNamespace(
            tp_size=2,
            enable_pdmux=False,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            weight_cache_mode="off",
            cpu_offload_gb=0,
            offload_group_size=0,
            speculative_algorithm="NEXTN",
            speculative_draft_model_quantization=None,
            dtype="bf16",
        ),
    )
    import sglang.srt.layers.moe.utils as mu

    monkeypatch.setattr(
        mu, "get_moe_a2a_backend", lambda: SimpleNamespace(value="none")
    )
    with pytest.raises(ValueError, match="flashinfer_sm12x_nvfp4_penny"):
        method._prepare_sm12x_nvfp4_experts(layer)
    assert built == [], "the runner was built before the launch was found incompatible"
    assert (layer.w13_weight.data_ptr(), layer.w13_weight_scale.data_ptr()) == before
    assert not hasattr(layer, "_sm12x_nvfp4_scales_packed")
    assert (
        layer.w13_weight_scale.numel() == w13.numel()
    ), "the scales were given up anyway"


@needs_runtime
def test_the_opt_in_leaves_a_layer_that_resolved_elsewhere_alone(monkeypatch):
    """The maintained launch's draft keeps CUTLASS: the switch is the target's answer.

    ``_speculative_moe_runner_default`` resolves an SM12x launch's draft to
    flashinfer_cutlass because the packing backend has no weights for it, and a target
    that resolved to any other backend is already refused by the preflight (pinned by
    :func:`test_the_target_preflight_refuses_another_target_and_lets_the_draft_alone`),
    so a layer built on the draft's own choice has to construct and pack nothing instead
    of refusing the boot -- which is the failure the Flash-Next recipe took.
    """
    import sglang.srt.layers.moe.utils as mu
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.runtime_context import get_flags

    # The target's own selection, packed: the switch is on for this launch.
    select(monkeypatch, MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY)
    # The resolved value the recipe's overrides record produce for the draft, installed the
    # way a draft worker installs it rather than by faking the accessor.
    monkeypatch.setattr(
        get_flags().moe,
        "speculative_runner_backend",
        MoeRunnerBackend.FLASHINFER_CUTLASS,
    )
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    config = SimpleNamespace(
        is_gated=True,
        gemm1_clamp_limit=None,
        swiglu_limit=None,
        gemm1_alpha=None,
        top_k=2,
        activation="silu",
    )
    layer = SimpleNamespace(
        moe_tp_size=1,
        moe_ep_size=1,
        hidden_size=512,
        intermediate_size_per_partition=128,
    )
    with mu.speculative_moe_backend_context():
        method.create_moe_runner(layer, config)
    assert method._moe_runner_backend.value == "flashinfer_cutlass"
    assert method.runner.runner_backend.value == "flashinfer_cutlass"
    assert not method.enable_flashinfer_sm12x_nvfp4_moe, "a CUTLASS layer would pack"


@needs_runtime
def test_a_packed_target_refuses_the_update_before_the_draft_is_written(monkeypatch):
    """The scheduler's entry is the common one: it must refuse before either worker moves.

    The real tensor endpoint hands the request to the *draft* first (``draft_worker or
    tp_worker``), and EAGLE/NEXTN's own endpoint deserializes the IPC tensors before it
    reaches the target's guarded updater -- so a guard that lives only in the target's
    updater rejects the update after the draft already has new weights.
    """
    from sglang.srt.managers.scheduler_components import weight_updater as scb

    calls = []
    # The refusal still joins the other ranks on the request's own CPU group; the
    # collective itself is not what this check is about.
    monkeypatch.setattr(torch.distributed, "barrier", lambda **kwargs: None)

    class Worker:
        def __init__(self, name, model):
            self.name, self.model = name, model
            self.model_runner = SimpleNamespace(model=model)

        def __getattr__(self, item):
            if item.startswith("update_weights_from"):
                return lambda *args, **kwargs: calls.append((self.name, item)) or (
                    True,
                    "ok",
                )
            raise AttributeError(item)

    packed = SimpleNamespace(
        _sm12x_nvfp4_scales_packed=True,
        quant_method=ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod),
    )

    class Model:
        def __init__(self, layers):
            self.layers = layers

        def named_modules(self):
            for index, layer in enumerate(self.layers):
                yield f"model.layers.{index}.mlp.experts", layer

    stock_model = Model([SimpleNamespace(quant_method=None)])
    packed_model = Model([packed])
    manager = scb.SchedulerWeightUpdaterManager(
        tp_worker=Worker("target", packed_model),
        draft_worker=SimpleNamespace(
            draft_model_runner=SimpleNamespace(model=stock_model)
        ),
        tp_cpu_group="cpu-group",
        memory_saver_adapter=None,
        flush_cache=lambda **kwargs: True,
        is_fully_idle=lambda: True,
        scheduler=SimpleNamespace(record_weight_version_change=lambda **kwargs: None),
        metrics_collector=None,
    )
    for name, req in (
        (
            "update_weights_from_disk",
            SimpleNamespace(weight_version=None, flush_cache=False),
        ),
        (
            "update_weights_from_distributed",
            SimpleNamespace(weight_version=None, flush_cache=False),
        ),
        (
            "update_weights_from_tensor",
            SimpleNamespace(
                weight_version=None, flush_cache=False, disable_draft_model=False
            ),
        ),
        (
            "update_weights_from_ipc",
            SimpleNamespace(weight_version=None, flush_cache=False),
        ),
    ):
        out = getattr(manager, name)(req)
        assert out.success is False, name
        assert csf.PACKED_SCALE_SELECTOR in out.message, name
        assert calls == [], f"{name} reached a worker: {calls}"

    # A stock launch keeps every one of those paths open.
    manager.tp_worker = Worker("target", stock_model)
    out = manager.update_weights_from_tensor(
        SimpleNamespace(
            weight_version=None, flush_cache=False, disable_draft_model=True
        )
    )
    assert out.success is True and calls == [
        ("target", "update_weights_from_tensor")
    ], calls


@needs_runtime
@needs_runtime
def test_two_layers_of_one_load_share_the_scratch_and_two_loads_do_not():
    """The scratch belongs to the runner whose weight load claimed it, and to nobody else.

    Three claims, same device, same geometry: two layers of one load, then a layer of a
    different load.  The first two must be the same allocation -- that is the memory story of
    the mode -- and the third must be a *separate* one: a module-level registry would hand it
    the first load's buffer and keep that 212 MiB resident after the runner that needed it was
    gone, which is what "process-level" ownership silently means for a reloaded engine.
    """
    first_load, second_load = _Runner(), _Runner()
    w13_a, w2_a = prepared(np.random.default_rng(24))
    w13_b, w2_b = prepared(np.random.default_rng(25), raw=((1, 0),))
    a = pack(w13_a, w2_a, owner=first_load)
    b = pack(w13_b, w2_b, owner=first_load)
    assert (
        a.scratch is b.scratch
    ), "a second canonical region would be the bug this checks"
    assert getattr(first_load, csf.SCALE_SCRATCH_ATTR) is a.scratch
    assert not hasattr(
        second_load, csf.SCALE_SCRATCH_ATTR
    ), "the other runner already has one"

    c = pack(*prepared(np.random.default_rng(26)), owner=second_load)
    assert c.scratch is not a.scratch, (
        "a second load acquired the first load's scratch: the same device and geometry is "
        "not the same owner"
    )
    assert (
        c.scratch.storage.data_ptr() != a.scratch.storage.data_ptr()
    ), "two owners, one allocation, and one of them is wrong about its size"

    # Interleaved rewrites inside one owner: each layer's launch reads *its* bytes.
    for scales, (w13, w2) in ((a, (w13_a, w2_a)), (b, (w13_b, w2_b))):
        scales.expand(scales.views[True], scales.views[False])
        assert torch.equal(scales.views[True].view(torch.uint8), w13.view(torch.uint8))
        assert torch.equal(scales.views[False].view(torch.uint8), w2.view(torch.uint8))

    # And a pack with no owner at all is a refusal, not a process-wide allocation.
    with pytest.raises(RuntimeError, match="no owner"):
        csf.Sm12xCompressedScales.pack(
            geom=GEOM,
            w13_sf=w13_a.view(torch.uint8),
            w2_sf=w2_a.view(torch.uint8),
            device=torch.device("cpu"),
        )


@needs_runtime
def test_the_covered_route_gives_the_whole_scratch_back_at_the_end_of_the_load():
    """The startup-only promise: verify byte-exactly, then hold nothing.

    A layer whose launches all stage from the container publishes the 16-byte stand-in for
    both prepared views, keeps no reference to the canonical region, and the weight load that
    claimed the allocation returns it -- the canonical slabs, the expansion workspace and the
    derived table, all of it, inside ``load_model`` and so before the KV pool is sized.  The
    claim is the weakref: if the container still aliased a byte of the scratch, or the owner
    still named it, the storage would survive and the memory profile would look exactly like
    the one this mode exists to avoid.
    """
    import gc
    import weakref

    owner = _Runner()
    w13, w2 = prepared(np.random.default_rng(31))
    scales = pack(w13, w2, owner=owner)
    scratch = scales.scratch
    assert scratch.holders == 1, "one packed layer, one reference"
    assert not csf.release_scale_scratch(owner), "a held scratch does not go"

    scales.release_scratch()
    assert scales.scratch is None
    assert scratch.holders == 0
    for view in scales.views.values():
        assert view.dtype is torch.float8_e4m3fn and view.numel() == 16
        assert view.data_ptr() % 16 == 0, "the binding the launches promise"
    assert (
        scales.views[True] is scales.views[False]
    ), "one stand-in per device, not one per layer or projection"
    assert scales.resident_bytes() == scales.blob.numel() + scales.desc.numel() + sum(
        t.numel() * 4 for t in scales.meta.values()
    ), "the container gained nothing by releasing"
    assert csf.release_scale_scratch(owner) is True
    assert not hasattr(
        owner, csf.SCALE_SCRATCH_ATTR
    ), "the load still owns the allocation"

    storage = weakref.ref(scratch.storage)
    expand, views = scales.expand, scales.views
    del scratch, scales
    gc.collect()
    assert storage() is None, "something still holds the expansion allocation"
    with pytest.raises(ValueError, match="released"):
        expand(views[True], views[False])


@needs_runtime
def test_one_layer_that_keeps_the_expansion_keeps_the_whole_scratch():
    """The scratch is one allocation, so a partial release keeps all of it resident.

    Two packed layers of one load and one release: the layer that gave its reference back
    publishes the stand-in, the other still reads the canonical region, and the load ends
    holding the allocation exactly as it did before the mode could ever be startup-only.
    """
    owner = _Runner()
    a = pack(*prepared(np.random.default_rng(32)), owner=owner)
    b = pack(*prepared(np.random.default_rng(33)), owner=owner)
    assert a.scratch is b.scratch and b.scratch.holders == 2
    a.release_scratch()
    assert b.scratch.holders == 1
    assert (
        csf.release_scale_scratch(owner) is False
    ), "a layer still publishes the region"
    assert getattr(owner, csf.SCALE_SCRATCH_ATTR) is b.scratch
    assert b.views[True].data_ptr() == b.scratch.canonical_view(w13=True).data_ptr()
    with pytest.raises(ValueError, match="canonical scale scratch"):
        a.expand(a.views[True], a.views[False])


@needs_runtime
def test_the_scratch_owner_scope_is_what_returns_the_allocation():
    """The release happens where the load ends, not on a caller's say-so.

    The same ``with`` block ``ModelRunner.load_model`` uses: pack, verify, release, and the
    exit of the scope is what gives the device its memory back -- so a load that packed a
    layer and never got to the release still keeps the scratch it published.
    """
    owner, retained = _Runner(), _Runner()
    w13, w2 = prepared(np.random.default_rng(34))
    with csf.scale_scratch_owner(owner):
        scales = csf.Sm12xCompressedScales.pack(
            geom=GEOM,
            w13_sf=w13.view(torch.uint8),
            w2_sf=w2.view(torch.uint8),
            device=torch.device("cpu"),
        )
        scales.expand_into(verify_against=(w13.view(torch.uint8), w2.view(torch.uint8)))
        scales.release_scratch()
        assert hasattr(owner, csf.SCALE_SCRATCH_ATTR), "released too early"
    assert not hasattr(owner, csf.SCALE_SCRATCH_ATTR)
    with csf.scale_scratch_owner(retained):
        kept = csf.Sm12xCompressedScales.pack(
            geom=GEOM,
            w13_sf=w13.view(torch.uint8),
            w2_sf=w2.view(torch.uint8),
            device=torch.device("cpu"),
        )
        kept.expand_into(verify_against=(w13.view(torch.uint8), w2.view(torch.uint8)))
    assert getattr(retained, csf.SCALE_SCRATCH_ATTR) is kept.scratch
    assert torch.equal(
        kept.views[True].view(torch.uint8), w13.view(torch.uint8)
    ), "the incumbent path still publishes the bytes it was verified against"

    # A packed selection is what makes the scope answer the question at all: the same
    # scope, entered by a draft or by a launch that kept its prepared scales, says nothing,
    # and one entered by the packed selector that found no eligible expert layer refuses the
    # load rather than booting a model that packed nothing.
    asked = _Runner()
    with pytest.raises(ValueError, match="packed no layer"):
        with csf.scale_scratch_owner(asked, required=True):
            pass
    quiet = _Runner()
    with csf.scale_scratch_owner(quiet):
        pass

    # Cleanup and error order, which is the whole of why the question is asked past the
    # `finally`: a load that failed after a layer gave its scratch back still hands the bytes
    # back, and is reported with the failure it hit rather than with this check's opinion
    # about packing.
    broken = _Runner()
    with pytest.raises(RuntimeError, match="the checkpoint blew up"):
        with csf.scale_scratch_owner(broken, required=True):
            scales = csf.Sm12xCompressedScales.pack(
                geom=GEOM,
                w13_sf=w13.view(torch.uint8),
                w2_sf=w2.view(torch.uint8),
                device=torch.device("cpu"),
            )
            scales.release_scratch()
            raise RuntimeError("the checkpoint blew up")
    assert not hasattr(broken, csf.SCALE_SCRATCH_ATTR), "a failed load kept the scratch"

    # A load that claimed a scratch and came back is silent about it: the claim it made, and
    # the release of it, are the answer -- which is why no flag about this load is remembered.
    packed_load = _Runner()
    with csf.scale_scratch_owner(packed_load, required=True):
        scales = csf.Sm12xCompressedScales.pack(
            geom=GEOM,
            w13_sf=w13.view(torch.uint8),
            w2_sf=w2.view(torch.uint8),
            device=torch.device("cpu"),
        )
        scales.release_scratch()
    assert not hasattr(packed_load, csf.SCALE_SCRATCH_ATTR)

    # And the scope is the one the real load enters, so the release is inside the weight
    # load -- before the scheduler gets to init_memory_pools, which is the boundary the
    # whole 212.6 MiB has to be back by.
    runner_source = Path(
        REPO / "python/sglang/srt/model_executor/model_runner.py"
    ).read_text()
    loaded = runner_source[runner_source.index("def load_model(") :]
    scope = loaded.index("scale_scratch_owner(")
    assert (
        "required=" in loaded[scope : scope + 400]
    ), "the packed selection is not asked of the load that has to serve it"
    assert scope < loaded.index("load_model_with_memory_saver(")
    assert loaded[:scope].count("def ") == 1, "the scope is inside load_model itself"
    scheduler = Path(REPO / "python/sglang/srt/managers/scheduler.py").read_text()
    assert scheduler.index("self.init_tp_model_worker()") < scheduler.index(
        "self.init_memory_pools()"
    ), "the pool is sized after the load that released the scratch"


@needs_runtime
def test_the_pack_time_gate_asks_the_installed_package_first(monkeypatch):
    """The stock runner takes ``w_scale_csf`` and ignores it, so the probe is the guard.

    The refusal must arrive before the pack, before the view is published and before the
    layer's registered scales are given up: a packed layer whose kernel ignores its container
    reads whichever layer the *last* expansion wrote, with every digest in the packaging
    correct and nothing in the log.
    """
    monkeypatch.setattr(
        csf,
        "packaging_rejection_reason",
        lambda: "the runner does not read w_scale_csf",
    )
    rng = np.random.default_rng(27)
    w13, w2 = prepared(rng)
    layer = SimpleNamespace(
        num_local_experts=GEOM.experts,
        moe_tp_size=1,
        moe_ep_size=1,
        top_k=2,
        moe_runner_config=SimpleNamespace(
            is_gated=True, gemm1_clamp_limit=None, swiglu_limit=None, gemm1_alpha=None
        ),
        w13_weight=torch.zeros(
            GEOM.experts,
            2 * GEOM.intermediate_size,
            GEOM.hidden_size // 2,
            dtype=torch.uint8,
        ),
        w2_weight=torch.zeros(
            GEOM.experts,
            GEOM.hidden_size,
            GEOM.intermediate_size // 2,
            dtype=torch.uint8,
        ),
        w13_weight_scale=w13.view(GEOM.prepared_shape(True)),
        w2_weight_scale=w2.view(GEOM.prepared_shape(False)),
        w13_weight_scale_2=torch.ones(GEOM.experts, dtype=torch.float32),
        w2_weight_scale_2=torch.ones(GEOM.experts, dtype=torch.float32),
        w13_input_scale_quant=torch.ones(1, dtype=torch.float32),
        w2_input_scale_quant=torch.ones(1, dtype=torch.float32),
    )
    built = []
    monkeypatch.setattr(
        sm12x.Sm12xNvfp4Experts,
        "build",
        staticmethod(lambda **kwargs: built.append(kwargs) or object()),
    )
    import sglang.srt.layers.moe.utils as mu
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(
        mu, "get_moe_a2a_backend", lambda: SimpleNamespace(value="none")
    )
    monkeypatch.setattr(
        rc,
        "get_server_args",
        lambda: SimpleNamespace(
            tp_size=1,
            enable_pdmux=False,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            weight_cache_mode="off",
            cpu_offload_gb=0,
            offload_group_size=0,
            speculative_algorithm="NEXTN",
            speculative_draft_model_quantization=None,
            dtype="bf16",
        ),
    )
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    method._moe_runner_backend = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY
    select(monkeypatch, MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY)
    with pytest.raises(ValueError, match="w_scale_csf"):
        method._prepare_sm12x_nvfp4_experts(layer)
    assert built == [], "the runner was built against a package that cannot serve it"
    assert not hasattr(layer, "_sm12x_nvfp4_scales_packed")
    assert layer.w13_weight_scale.numel() == w13.numel()


@needs_runtime
def test_the_container_launcher_forwards_the_opt_in(tmp_path):
    """``run.sh`` passes the selector through, and only when the caller exported it.

    The startup file's helper is the answer for a launch that asked for nothing, so the
    default container run stays exactly the command it was. The retired flag is not
    forwarded either: it is a name with nothing behind it, and shipping it would advertise
    the second switch this release does without.
    """
    import subprocess

    launch = Path(__file__).resolve().parents[4] / "docker/pennyroyal/launch/run.sh"
    if not launch.is_file():  # pragma: no cover - an odd test root
        pytest.skip("the container launcher is not next to this test")
    record = tmp_path / "argv"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "docker"
    stub.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\" > %s\n" % ("%s", record))
    stub.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        HOST_MODELS_ROOT=str(tmp_path),
        HOST_CACHE_BASE=str(tmp_path),
        HOST_NIXL_STORAGE_BASE=str(tmp_path),
        PENNYROYAL_STARTUP=str(launch.parent / "config/start-flash-next-frspec.sh"),
    )
    env.pop(csf.RETIRED_PACKED_FLAG, None)
    env.pop("PENNY_MOE_RUNNER_BACKEND", None)
    subprocess.run([str(launch), "--no-nixl"], env=env, check=True, capture_output=True)
    assert (
        "PENNY_MOE_RUNNER_BACKEND" not in record.read_text()
    ), "an ordinary container launch gained a selector it did not ask for"
    subprocess.run(
        [str(launch), "--no-nixl"],
        env={**env, csf.RETIRED_PACKED_FLAG: "1"},
        check=True,
        capture_output=True,
    )
    assert (
        csf.RETIRED_PACKED_FLAG not in record.read_text()
    ), "the retired flag is still forwarded to the container"
    subprocess.run(
        [str(launch), "--no-nixl"],
        env={**env, "PENNY_MOE_RUNNER_BACKEND": csf.PACKED_SCALE_SELECTOR},
        check=True,
        capture_output=True,
    )
    lines = record.read_text().split("\n")
    assert lines[lines.index("-e") + 1] == (
        f"PENNY_MOE_RUNNER_BACKEND={csf.PACKED_SCALE_SELECTOR}"
    ), lines
    helper = (
        Path(__file__).resolve().parents[4] / "configs/pennyroyal/qfn-execution.sh"
    ).read_text()
    assert csf.PACKED_SCALE_SELECTOR in helper


@needs_runtime
def test_a_launch_assembled_from_arguments_is_answered_the_same_way():
    """A launch built in Python gets the command line's answer, and no other.

    The one thing argument resolution refuses is a draft asked to pack -- there is no
    downstream code that would ever ask a draft that question, so the request would quietly
    select another runner. Where a name arrived makes no difference: argparse and kwargs are
    offered the same list, and the check is asked of the value the caller gave. Shapes that
    were always launchable stay launchable, including the ones the platform rules have
    always picked for a launch that named no runner, and a packed target above one device
    reaches resolution intact because the topology answer is the launcher's and the
    loader preflight's, made with the checkpoint and the device count in hand.
    """
    from sglang.srt.server_args import ServerArgs

    def resolve(**fields):
        args = ServerArgs(model_path="dummy", **fields)
        args.resolve_once()
        return args.resolved_dict()

    for fields in (
        dict(moe_runner_backend=csf.PACKED_SCALE_SELECTOR),
        dict(moe_runner_backend=csf.PREPARED_SCALE_SELECTOR, tp_size=2),
        dict(moe_runner_backend="flashinfer_cutlass", tp_size=4),
        dict(speculative_moe_runner_backend="cutlass"),
        dict(speculative_moe_runner_backend=csf.PREPARED_SCALE_SELECTOR),
        dict(),
    ):
        try:
            resolve(**fields)
        except ValueError as exc:
            raise AssertionError(
                f"refused an admissible launch {fields}: {exc}"
            ) from None
    for kwargs in (
        dict(speculative_moe_runner_backend=csf.PACKED_SCALE_SELECTOR),
        dict(
            moe_runner_backend=csf.PACKED_SCALE_SELECTOR,
            speculative_moe_runner_backend=csf.PACKED_SCALE_SELECTOR,
        ),
    ):
        with pytest.raises(ValueError, match=re.escape(csf.PACKED_SCALE_SELECTOR)):
            resolve(**kwargs)
    assert resolve()["moe_runner_backend"] == "auto"
    assert (
        resolve(moe_runner_backend=csf.PACKED_SCALE_SELECTOR)["moe_runner_backend"]
        == csf.PACKED_SCALE_SELECTOR
    ), "the packed name must resolve to the name it was given"
    assert (
        resolve(moe_runner_backend=csf.PREPARED_SCALE_SELECTOR)["moe_runner_backend"]
        == csf.PREPARED_SCALE_SELECTOR
    ), "the prepared name must too"


@needs_runtime
def test_the_retired_flag_is_read_by_nothing_in_the_supported_flow():
    """A name can be retired only if nothing on the path still looks at it.

    The flag is the spelling this selector replaces, and the release does not carry both:
    no server-side field, no launcher case, no Compose or configurator forwarding, no
    migration message. An operator who still exports it gets the launch that variable would
    always have produced on its own -- nothing -- rather than a second answer invented for
    the sake of the old name. The one thing that is *not* inert is an explicit packed
    request on an image that cannot carry it, and that is refused by name.
    """
    root = Path(__file__).resolve().parents[4]
    assert not hasattr(
        envs, csf.RETIRED_PACKED_FLAG
    ), "the flag is still a server setting"
    assert not hasattr(csf, "legacy_packed_request"), "the flag still selects something"
    carried = [
        relative
        for relative in (
            "configs/pennyroyal/qfn-execution.sh",
            "configs/pennyroyal/serve-flash-next-frspec.sh",
            "configs/pennyroyal/serve-flash-next.sh",
            "configs/pennyroyal/pennyroyal.env.example",
            "docker/pennyroyal/compose.yaml",
            "docker/pennyroyal/.env.example",
            "docker/pennyroyal/entrypoint.sh",
            "docker/pennyroyal/launch/run.sh",
            "docker/pennyroyal/launch/config/start-flash-next-frspec.sh",
            "docker/pennyroyal/launch/config/start-flash-next.sh",
            "scripts/pennyroyal/penny_config.py",
        )
        if csf.RETIRED_PACKED_FLAG in (root / relative).read_text()
    ]
    assert carried == [], f"the retired flag is still forwarded by {carried}"
    with _retired_flag_set("1"):
        assert (
            _launch_refusals(target=csf.PREPARED_SCALE_SELECTOR) is None
        ), "a stale flag must not refuse a launch that selected the prepared scales"


@needs_runtime
def test_the_only_scale_refusal_argument_resolution_makes_is_the_draft():
    """One rule at resolution; the rest of the answers stay where they were already given.

    The rename added no quantization matrix and no topology table of its own: a checkpoint
    the kernels cannot read and a TP the packed representation cannot serve are refused by
    the loader preflight, which knows the model this load has, and by the launcher, which
    knows TP before a server exists. What argument resolution has to refuse is a *draft*
    asked to pack -- nothing downstream would ever ask a draft that question, so the
    request would silently select a different runner.
    """
    assert csf.draft_selector_rejection(csf.PACKED_SCALE_SELECTOR)
    for admissible in (None, "", "auto", "cutlass", csf.PREPARED_SCALE_SELECTOR):
        assert csf.draft_selector_rejection(admissible) is None, admissible
    assert csf.PACKED_SCALE_SELECTOR in _launch_refusals(
        draft=csf.PACKED_SCALE_SELECTOR
    )
    import sglang.srt.arg_groups.overrides as overrides

    assert not hasattr(overrides, "_packed_scale_selector_value"), (
        "the mxfp8 rule grew a selector case of its own again: it should keep the "
        "warning-and-override it had before this selector existed"
    )
    assert MoeRunnerBackend("triton").is_flashinfer_sm12x_nvfp4_penny() is False


@needs_runtime
def test_the_target_preflight_refuses_another_target_and_lets_the_draft_alone():
    """The switch is answered where the target was chosen, not only by the ModelOpt method.

    ``ModelOptNvFp4FusedMoEMethod.create_moe_runner`` is reached only when the target already
    *is* ModelOpt NVFP4; an FP8 launch that named the packed selector would otherwise load,
    never pack, and present the memory profile the operator asked to avoid.  And the
    maintained launch's draft is unquantized: refusing it for that would refuse the launch.
    """

    def ask(**over):
        return csf.target_rejection_reason(target_request(**over))

    assert ask() is None
    assert "quantization" in ask(
        quantization="fp8"
    ), "an FP8 target must not accept the flag"
    assert "quantization" in ask(quantization=None)
    assert "backend" in ask(moe_runner_backend="flashinfer_cutlass")
    # The family's other name is the prepared representation: asking the preflight why
    # that launch packs nothing answers with the selector that does.
    prepared = ask(moe_runner_backend=csf.PREPARED_SCALE_SELECTOR)
    assert prepared and csf.PACKED_SCALE_SELECTOR in prepared, prepared
    assert "tensor parallelism" in ask(tp_size=2)
    assert "all-to-all" in ask(a2a_backend="deepep")
    assert "pdmux" in ask(concurrent_streams=True)
    assert "batch overlap" in ask(batch_overlap=True)
    assert "weight cache" in ask(weight_cache=True)
    assert "offload" in ask(cpu_offload=True)
    # The unquantized draft of the maintained launch: its own runner is not the target, and
    # it is not asked to pack anything.
    assert (
        ask(is_draft_worker=True) is None
    ), "the normal NEXTN draft must stay admissible"
    assert "draft" in ask(is_draft_worker=True, draft_quantization="modelopt_fp4")
    assert "draft" in ask(draft_quantization="modelopt_fp4")


@needs_runtime
def test_the_runner_preflight_refuses_tp_above_one_before_the_model_exists(monkeypatch):
    """``--moe-runner-backend flashinfer_sm12x_nvfp4_penny --tp 2`` cannot load anything.

    The refusal comes from the runner that picked the model, not from the layer that would
    have packed: a TP shard of the qualified TP1 bytes is not the shard this launch loaded,
    and one canonical scratch per process is the mode's whole memory story.  The prepared
    selector is asked no rule here at any topology its own geometry rules allow -- including
    the two-device route an operator can take today -- and a draft is exempt, because the
    maintained launch's draft is unquantized and its runner is not the target's.
    """
    model_runner = pytest.importorskip(
        "sglang.srt.model_executor.model_runner", reason="the runner needs uvicorn"
    )
    import sglang.srt.layers.moe as moe_api
    import sglang.srt.layers.moe.utils as mu

    server_args = SimpleNamespace(
        enable_pdmux=False,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        weight_cache_mode="off",
        cpu_offload_gb=0,
        offload_group_size=0,
        speculative_algorithm="NEXTN",
        speculative_draft_model_quantization=None,
    )

    def ask(backend, tp_size=1, draft=False, quantization="modelopt_fp4"):
        runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
        runner.server_args = server_args
        runner.model_config = SimpleNamespace(quantization=quantization)
        runner.ps = SimpleNamespace(tp_size=tp_size)
        runner.is_draft_worker = draft
        monkeypatch.setattr(moe_api, "get_moe_runner_backend", lambda: backend)
        monkeypatch.setattr(mu, "get_moe_runner_backend", lambda: backend)
        monkeypatch.setattr(
            mu, "get_moe_a2a_backend", lambda: SimpleNamespace(value="none")
        )
        return runner._reject_unservable_compressed_scales()

    penny = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY
    prepared = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4
    assert ask(penny) is None, "the qualified shape must reach the loader"
    with pytest.raises(ValueError, match="tensor parallelism is 2"):
        ask(penny, tp_size=2)
    with pytest.raises(ValueError, match="quantization"):
        ask(penny, quantization="fp8")
    assert (
        ask(prepared) is None
    ), "the prepared launch answers no rule of the packed one"
    assert ask(prepared, tp_size=2) is None, "the prepared route kept its topology"
    assert ask(penny, draft=True) is None, "a draft has nothing of its own to pack"
    with _retired_flag_set("1"):
        assert ask(penny) is None
        assert ask(prepared) is None, "a stale flag is not a conflict; it is nothing"

    # And the call is where the target was chosen: inside the load, before the model is
    # built, from one method that reads the selection this runner resolved.
    source = Path(REPO / "python/sglang/srt/model_executor/model_runner.py").read_text()
    body = source[source.index("def load_model(") :]
    body = body[: body.index("def _reject_unservable_compressed_scales")]
    preflight = body.index("_reject_unservable_compressed_scales()")
    assert preflight < body.index("self.model = "), "answered after the model existed"
    asked = source[source.index("def _reject_unservable_compressed_scales") :]
    asked = asked[: asked.index("    def _load_format_scope")]
    for seam in ("is_flashinfer_sm12x_nvfp4_penny", "target_rejection_reason"):
        assert seam in asked, f"the preflight no longer asks {seam}"
    assert csf.RETIRED_PACKED_FLAG not in asked, "the preflight reads the flag again"


@needs_runtime
def test_the_packed_selector_packs_and_the_prepared_selector_does_not(monkeypatch):
    """The one difference between the two names, at the layer built on each.

    Same geometry, same TP1 topology, same installed package: the prepared layer is told
    not to pack and the Penny layer is told to, and neither answer comes from the
    environment. This is the whole of what the new selector does, so it is checked apart
    from the codec that goes on afterwards.
    """
    import sglang.srt.layers.moe.utils as mu
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(csf, "packaging_rejection_reason", lambda: None)
    monkeypatch.setattr(
        mu, "get_moe_a2a_backend", lambda: SimpleNamespace(value="none")
    )
    monkeypatch.setattr(
        rc,
        "get_server_args",
        lambda: SimpleNamespace(
            tp_size=1,
            enable_pdmux=False,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            weight_cache_mode="off",
            cpu_offload_gb=0,
            offload_group_size=0,
            speculative_algorithm="NEXTN",
            speculative_draft_model_quantization=None,
        ),
    )
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    layer = SimpleNamespace(
        num_local_experts=GEOM.experts,
        moe_tp_size=1,
        moe_ep_size=1,
        hidden_size=GEOM.hidden_size,
    )
    config = SimpleNamespace(
        is_gated=True, gemm1_clamp_limit=None, swiglu_limit=None, gemm1_alpha=None
    )
    for backend, expected in (
        (MoeRunnerBackend.FLASHINFER_SM12X_NVFP4, False),
        (MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY, True),
    ):
        method._moe_runner_backend = backend
        select(monkeypatch, backend)
        got = method._sm12x_compression_requested(
            layer, config, GEOM.hidden_size, GEOM.intermediate_size
        )
        assert got == (expected, None), backend
        # Both names are the same kernel: no other branch may tell them apart.
        assert method.enable_flashinfer_sm12x_nvfp4_moe is True
        assert method.enable_flashinfer_sm12x_nvfp4_penny_moe is expected


@needs_runtime
def test_an_export_of_a_packed_model_is_refused_before_it_writes_or_sends(monkeypatch):
    """A placeholder is a parameter, so the exporters would ship it as a checkpoint.

    Three public entries walk ``named_parameters()``: the sharded save, the remote save and the
    broadcast to a decode instance.  The first two would *succeed* -- which is the bad outcome,
    a loadable checkpoint whose expert block scales are one byte -- so the refusal has to come
    from the exporter, before the writer or the collective, and a stock model must not notice.
    """
    from sglang.srt.model_executor.model_runner_components.weight_exporter import (
        WeightExporter,
    )

    wrote = []
    packed = SimpleNamespace(
        _sm12x_nvfp4_scales_packed=True,
        quant_method=ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod),
    )

    class Model:
        def named_modules(self):
            yield "model.layers.0.mlp.experts", packed

        def named_parameters(self):
            wrote.append("broadcast")
            yield "w13_weight_scale", torch.zeros(1, dtype=torch.uint8)

    exporter = WeightExporter(
        tp_rank=0,
        tp_size=1,
        gpu_id=0,
        get_model_path=lambda: "/tmp/does-not-matter",
        get_model=lambda: Model(),
        _weights_send_group={"g": object()},
    )
    import sglang.srt.platforms as _plat  # noqa: F401  (current_platform below)

    monkeypatch.setattr(
        "sglang.srt.model_executor.model_runner_components.weight_exporter.current_platform",
        SimpleNamespace(empty_cache=lambda: None),
    )
    monkeypatch.setattr(
        "sglang.srt.model_executor.model_runner_components.weight_exporter.torch.distributed.broadcast",
        lambda *a, **k: wrote.append("sent"),
    )
    monkeypatch.setattr(
        "sglang.srt.model_executor.model_runner_components.weight_exporter.torch.distributed.is_initialized",
        lambda: True,
    )
    monkeypatch.setattr(
        "sglang.srt.model_executor.model_runner_components.weight_exporter.torch.distributed.barrier",
        lambda **k: wrote.append("barrier"),
    )
    ok, message = exporter.send_weights_to_remote_instance("127.0.0.1", ["1234"], "g")
    assert ok is False and csf.PACKED_SCALE_SELECTOR in message, message
    assert wrote == [], f"the send reached the network: {wrote}"

    import sglang.srt.model_loader.loader as loader

    def save_model(*args, **kwargs):
        wrote.append("written")

    monkeypatch.setattr(
        loader.ShardedStateLoader, "save_model", staticmethod(save_model)
    )
    monkeypatch.setattr(
        loader.RemoteModelLoader, "save_model", staticmethod(save_model)
    )
    with pytest.raises(RuntimeError, match=csf.PACKED_SCALE_SELECTOR):
        exporter.save_sharded_model("/tmp/nope")
    with pytest.raises(RuntimeError, match=csf.PACKED_SCALE_SELECTOR):
        exporter.save_remote_model("http://127.0.0.1:1")
    assert wrote == [], f"a packed export wrote files: {wrote}"

    # A stock model keeps exporting, placeholders and all.
    exporter.get_model = lambda: SimpleNamespace(
        named_modules=lambda: iter([]), named_parameters=lambda: iter([])
    )
    exporter.save_sharded_model("/tmp/nope")
    assert wrote == ["written"], "the guard reached a model it has nothing to say about"


# --- the modular prefill staging (CPU mirror of the packaged producers) ----------------
#
# The kernel-side staging is the same codec the expander verifies above, re-expressed as
# the address arithmetic the two producer warps run: one lane, one 32-byte group, the
# stage tile as the scale TMA would have filled it. The functions below transcribe that
# arithmetic from ``csf_dw``/``csf_group`` and ``copy_b_sfb_gate_csf``/``copy_b_sfb_csf``
# in the packaged tree (second message of the CSF mailbox) and run it over a container
# built at the maintained Flash-Next TP1 geometry -- hidden 2560 (FC1 K, 40 blocks per
# row tile, 20 K stages), intermediate 640 (FC2 K, 10 blocks per row tile, 5 K stages)
# -- with both gate/up parity halves walked, anchor and group-start boundaries crossed,
# and one gate/up and one down matrix deliberately stored raw. This is a CPU check of
# the mapping; that the compiled kernels execute it is a device check (the staged-byte
# dump and the served-launch screen on the RTX PRO 6000).

GEOM_PROD = (
    csf.ScaleGeometry(experts=3, hidden_size=2560, intermediate_size=640)
    if csf is not None
    else None
)


def _group_np(blob_words, blob, dw, gb):
    """The 32 decoded bytes of group ``gb``, mirroring ``csf_group``."""
    fmt = (dw[4] >> 8) & 0xF
    if fmt == csf.FMT_RAW:
        # bytes, physical order, this matrix's own stored length
        at = int(dw[0]) + gb * csf.GROUP
        return blob[at : at + csf.GROUP]
    anchor = (
        int(blob_words[(dw[2] >> 2) + (gb >> 4)]) >> ((gb >> 3) & 1) * 16
    ) & 0xFFFF
    ptr = int(dw[1]) + anchor + int(blob[dw[3] + gb])
    base = int(dw[4]) & 0xFF
    out = np.empty(csf.GROUP, np.uint8)
    at = int(dw[0]) >> 2
    for q in range(4):
        cd = int(blob_words[at + gb * 4 + q])
        for half in (0, 1):
            v = 0
            for j in (0, 1):
                cb = (cd >> (8 * (half * 2 + j))) & 0xFF
                for k, c in enumerate((cb & 0xF, cb >> 4)):
                    b = base + c
                    if c == csf.ESC:
                        b = int(blob[ptr])
                        ptr += 1
                    v |= (b & 0xFF) << (8 * (j * 2 + k))
            out[q * 8 + half * 4 : q * 8 + half * 4 + 4] = np.frombuffer(
                (int(v) & 0xFFFFFFFF).to_bytes(4, "little"), np.uint8
            )
    return out


def _stage_np(scales, blob, blob_words, desc, expert, kind, n_block, kt, k_blocks):
    """One producer stage, mirroring the fused ``..._csf`` copy loops lane by lane.

    Returns the 1024-byte staging tile (the stage's two 4-column blocks, in K
    order) exactly as the shared scale tile holds it after the decode.
    """
    stage = np.zeros(2 * csf.PHYS, np.uint8)
    dw = [
        int(w) for w in desc[(expert * 3 + kind) * csf.DESC_WORDS :][: csf.DESC_WORDS]
    ]
    fmt = (dw[4] >> 8) & 0xF
    for ln in range(32):
        j = (ln >> 4) & 1
        u = ln & 15
        # 16 encoded groups per 512-byte swizzle block (the packer's own
        # GROUPS_PER_BLOCK counts anchor blocks of 256 scales)
        gb = (n_block * k_blocks + j) * (csf.PHYS // csf.GROUP) + u + 2 * kt * 16
        group = _group_np(blob_words, blob, dw, gb)
        if fmt == csf.FMT_CSFT:  # consuming-N-tile order: halves, runs, segments
            for q in range(4):
                at = j * csf.PHYS + (u & 7) * 64 + q * 16 + (u >> 3) * 8
                stage[at : at + 8] = group[q * 8 : q * 8 + 8]
        else:  # physical address order (and the raw matrices, same placement)
            at = j * csf.PHYS + u * csf.GROUP
            stage[at : at + csf.GROUP] = group
    return stage


@needs_runtime
def test_the_modular_staging_mirrors_the_prepared_bytes_at_the_serving_geometry():
    """Every FC1/FC2 producer stage, decoded from the container, is the prepared tile.

    Covers both orderings, the literal-group and anchor boundaries, mixed raw and
    encoded matrices, both gate/up parity halves and every K stage of the maintained
    geometry's N128/K128 tiles -- the mapping the modular dispatch relies on when the
    runner skips ``csf.expand`` for it.
    """
    geom = GEOM_PROD
    rng = np.random.default_rng(20261207)
    raw = ((0, csf.KIND_UP), (2, csf.KIND_DOWN))
    w13, w2 = prepared(rng, raw=raw, escape=0.05, shape=geom)
    with csf.scale_scratch_owner(_Runner()):
        scales = csf.Sm12xCompressedScales.pack(
            geom=geom,
            w13_sf=w13.view(torch.uint8),
            w2_sf=w2.view(torch.uint8),
            device=torch.device("cpu"),
        )
    assert scales is not None, "the serving geometry must be worth packing"
    assert scales.dispatch_check() is None
    blob = scales.blob.numpy()
    blob_words = blob.view(np.uint32)
    desc = scales.desc.numpy().astype(np.int64)
    host13 = w13.view(torch.uint8).numpy().reshape(geom.experts, 2 * geom.n13)
    host2 = w2.view(torch.uint8).numpy().reshape(geom.experts, geom.n2)

    # Tile geometry the staging's block arithmetic assumes, checked against the shape.
    assert geom.hidden_size % 128 == 0 and geom.intermediate_size % 128 == 0
    fc1_blocks, fc1_stages = geom.hidden_size // 64, geom.hidden_size // 128
    fc2_blocks, fc2_stages = geom.intermediate_size // 64, geom.intermediate_size // 128
    assert fc1_stages == 20 and fc2_stages == 5  # the maintained 2560/640 layers

    for expert in range(geom.experts):
        for kind, matrix, rows, blocks, stages in (
            (
                csf.KIND_GATE,
                host13[expert, : geom.n13],
                geom.intermediate_size,
                fc1_blocks,
                fc1_stages,
            ),
            (
                csf.KIND_UP,
                host13[expert, geom.n13 :],
                geom.intermediate_size,
                fc1_blocks,
                fc1_stages,
            ),
            (csf.KIND_DOWN, host2[expert], geom.hidden_size, fc2_blocks, fc2_stages),
        ):
            for n_block in range(rows // 128):
                for kt in range(stages):
                    stage = _stage_np(
                        scales,
                        blob,
                        blob_words,
                        desc,
                        expert,
                        kind,
                        n_block,
                        kt,
                        blocks,
                    )
                    want = np.concatenate(
                        [
                            matrix[b * csf.PHYS : (b + 1) * csf.PHYS]
                            for b in (
                                n_block * blocks + 2 * kt,
                                n_block * blocks + 2 * kt + 1,
                            )
                        ]
                    )
                    assert np.array_equal(
                        stage, want
                    ), f"expert {expert} kind {kind} tile ({n_block}, {kt})"


@needs_runtime
def test_the_modular_staging_group_order_matches_the_packer_permutation():
    """A tile-ordered group decodes to the same swizzled bytes the packer permuted.

    The consuming-N-tile stream is the physical block rewritten as its two parity
    halves (q = 256*parity + 8*run + b from p = 16*run + 8*parity + b); the staging
    walks it lane-by-lane, so one group's answer must equal the physical bytes at the
    corresponding half-run positions, independent of the stage code above.
    """
    rng = np.random.default_rng(20261208)
    matrix = rng.integers(0, 240, size=csf.PHYS, dtype=np.uint8)
    order = csf.torder_bytes(matrix)
    blocks = np.arange(csf.PHYS, dtype=np.int64)
    parity, run, byte = (blocks // 256), (blocks % 256) // 8, blocks % 8
    physical = (run * 16 + parity * 8 + byte).reshape(-1)
    assert np.array_equal(order, matrix[physical])
    # A lane's group (parity, h) holds four aligned segments, one per run of its
    # quarter of the half; that is exactly the staging's write footprint.
    for h in range(csf.BLOCK // csf.GROUP // 2):
        for q in range(4):
            seg = order[h * csf.GROUP : h * csf.GROUP + csf.GROUP][q * 8 : q * 8 + 8]
            assert np.array_equal(
                seg, matrix[(h * 4 + q) * 16 : (h * 4 + q) * 16 + 8]
            ), (h, q)
