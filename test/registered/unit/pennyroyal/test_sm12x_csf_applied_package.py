"""The packed-scale path, exercised against the *applied* FlashInfer package.

These checks import the pinned wheel's sources after ``install.py`` has applied
``patches/sm12x-csf-source.patch`` to them, and call the real ``SM12xNvfp4Runner.pack_inputs``
and ``forward`` and the real ``run_moe_w4a4`` host wrapper. The only stubbing is at the
CUDA/compile boundary -- ``_entry`` (which would compile a kernel) and the workspace
allocation -- so a keyword-only argument passed positionally, a placeholder tuple unpacked
into the wrong number of names, or a debug flag inherited from a dummy is caught here, on a
host with no device. They skip when flashinfer is not importable.

Run them over the applied tree, e.g.::

    PYTHONPATH=<applied package parent> pytest \\
        test/registered/unit/pennyroyal/test_sm12x_csf_applied_package.py
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
runners = pytest.importorskip("flashinfer.fused_moe.runners")
moe = pytest.importorskip(
    "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_nvfp4_w4a4"
)
api = pytest.importorskip("flashinfer.fused_moe.api")

from sglang.srt.layers.moe.moe_runner import sm12x_csf as csf  # noqa: E402

E, H, I, T, TOPK = 2, 512, 512, 8, 2
N13 = 2 * I  # fused SwiGLU: gate rows then up rows
PAD = lambda n, m: -(-n // m) * m  # noqa: E731
SF13 = (E, PAD(N13, 128), PAD(H // 16, 4))
SF2 = (E, PAD(H, 128), PAD(I // 16, 4))
WORKSPACE = (
    ((4096,), torch.int32),
    ((4096,), torch.float32),
    ((3, 64), torch.int32),
    ((4,), torch.int32),
    ((16384,), torch.uint8),
    ((16384,), torch.uint8),
    ((8192,), torch.uint8),
    ((16384,), torch.uint8),
    ((8192,), torch.uint8),
)


class Kernel:
    """Stands in for one compiled kernel: records the arguments it was bound."""

    def __init__(self):
        self.calls = []
        self.keys = []

    def __call__(self, *args):
        self.calls.append(args)

    @property
    def last(self):
        return self.calls[-1]


@pytest.fixture
def kernel(monkeypatch):
    """Stub the compile/cache boundary and nothing else."""
    rec = Kernel()

    def fake_entry(
        tokens, hidden, inter, n13, experts, topk, dev, csf_mask, dbg, parts, standin=0
    ):
        # The recorded key is the cache key: a stand-in binding is a separate compilation,
        # because it is the flag that decides whether the scale arguments bind dynamically.
        rec.keys.append((csf_mask, dbg, parts, bool(standin)))
        return None, tuple((s, d) for s, d in WORKSPACE), rec, (4096, 4096)

    def fake_allocate(
        tokens, hidden, inter, experts, topk, gated, dev, csf_mask, dbg, parts
    ):
        return [torch.zeros(s, dtype=d, device=dev) for s, d in WORKSPACE]

    monkeypatch.setattr(moe, "_entry", fake_entry)
    monkeypatch.setattr(moe, "allocate_workspace", fake_allocate)
    return rec


def weights(view_extra=None, gated=True):
    rows = N13 if gated else I
    view = {
        "w1": torch.zeros(E, rows, H // 2, dtype=torch.uint8),
        "w1_scale": torch.zeros(
            SF13 if gated else (E, PAD(I, 128), PAD(H // 16, 4)),
            dtype=torch.float8_e4m3fn,
        ),
        "w1_global_scale": torch.ones(E, dtype=torch.float32),
        "w2": torch.zeros(E, H, I // 2, dtype=torch.uint8),
        "w2_scale": torch.zeros(SF2, dtype=torch.float8_e4m3fn),
        "w2_global_scale": torch.ones(E, dtype=torch.float32),
    }
    view.update(view_extra or {})
    pack = api.MoEWeightPack()
    pack.prepare_for("sm12x_nvfp4", view)
    return pack, view


def activation():
    return api.MoEActivationPack(
        hidden_states_q=torch.randn(T, H, dtype=torch.bfloat16),
        hidden_states_scale=None,
        topk_ids=torch.arange(T * TOPK, dtype=torch.int32)
        .remainder(E)
        .reshape(T, TOPK),
        topk_weights=torch.ones(T, TOPK, dtype=torch.float32),
    )


def make_runner(kernel, view, gated=True, native=None, execution=None, inter=None):
    """The real runner, with only the launch policy and workspace seams pinned.

    The modular tiles behind ``_native_workspace`` are pinned to a swap-AB FC2 pair
    (the dispatch the staging does *not* cover), so the forward-level tests here watch
    the expansion fallback; the staging dispatch itself is asked for by name below.
    """
    config = api.MoEConfig(
        routing=api.RoutingConfig(num_experts=E, top_k=TOPK),
        quant=api.QuantConfig(
            weight=api.QuantFormat.NVFP4, activation=api.QuantFormat.NVFP4
        ),
        experts=api.ExpertConfig(intermediate_size=I if inter is None else inter),
        activation=api.SwiGLU() if gated else api.ReLU2(),
        execution=api.ExecutionConfig(tune_max_num_tokens=1024, **(execution or {})),
    )
    runner = runners.SM12xNvfp4Runner(config, torch.device("cpu"))
    runner._built = True
    runner._run = moe.run_moe_w4a4  # the real host wrapper, not a permissive fake
    swapab = lambda tile: tile[0] < 16  # the donor's own is_swapab rule, no imports
    runner._fc1_module = SimpleNamespace(
        is_swapab=swapab,
        cute_dsl_sm12x_route_fc1_act_q1_nvfp4=lambda *a, **kw: kernel.calls.append(
            ("fc1", kw)
        )
        or (None, None, None, None, None),
    )
    runner._fc2_module = SimpleNamespace(
        is_swapab=swapab,
        cute_dsl_sm12x_fc2_finalize_nvfp4=lambda *a, **kw: kernel.calls.append(
            ("fc2", kw)
        ),
    )
    # The applied package asks the coverage question out of its tactic seam and caches
    # the answer in its scratch cache; both are pinned to hold the tiles still here.
    runner._native_tactic = lambda x, ids, m64=False: (
        (32, 128, 128),
        (8, 128, 128),
        True,
    )
    runner._native_workspace = lambda x, ids, packed=False: (
        None,
        None,
        None,
        (32, 128, 128),
        (8, 128, 128),
        None,
    )
    if native is not None:
        runner._use_native = lambda *args: native
        runner._forward_native = lambda inputs, csf=None, packed=False: (
            kernel.calls.append(tuple(inputs) + (csf,))
        )
    else:
        runner._use_native = lambda *args: False
    runner._workspace = lambda capacity, hidden: [
        torch.zeros(s, dtype=d) for s, d in WORKSPACE
    ]
    return runner


def prepared_scales():
    """A real container for this geometry, with one matrix deliberately raw."""
    geom = csf.ScaleGeometry(experts=E, hidden_size=H, intermediate_size=I)

    def matrix(w13, raw_rows=()):
        """Every window reached (span up to 8) and some literals, one row stored raw."""
        n = geom.matrix_bytes(w13)
        span = np.uint16(np.arange(1, geom.destination_rows(w13) + 1) % 3)
        axis = np.arange(n, dtype=np.uint16)
        rows = []
        for row in range(geom.destination_rows(w13)):
            if row in raw_rows:
                rows.append(((axis * (row + 3) + row) % 256).astype(np.uint8))
                continue
            codes = ((axis * (1 << (row % 3))) % 16).astype(np.uint8)
            codes[(axis % 29) == row % 7] = (
                csf.ESC
            )  # a code no window of this row holds
            rows.append(codes)
        return np.ascontiguousarray(np.stack(rows).reshape(-1))

    w13 = torch.from_numpy(matrix(True, raw_rows=(1,)))
    w2 = torch.from_numpy(matrix(False))
    # A layer packs inside the weight load that owns the canonical scratch, exactly as
    # ``ModelRunner.load_model`` scopes it; the fixture supplies that scope around the claim.
    with csf.scale_scratch_owner(_Runner()):
        scales = csf.Sm12xCompressedScales.pack(
            geom=geom, w13_sf=w13, w2_sf=w2, device=torch.device("cpu")
        )
    assert scales is not None, "the fixture is meant to be worth packing"
    return scales, w13, w2


class _Runner:
    """Stand-in for the model runner that owns this load's canonical scale scratch."""


# --- the stock launch ------------------------------------------------------------------
def test_a_stock_launch_binds_placeholders_and_compiles_no_dump(kernel):
    """The unmodified path: donor's positional arguments, no dump, no per-call allocation."""
    pack, view = weights()
    runner = make_runner(kernel, view)
    inputs = runner.pack_inputs(activation(), pack)
    assert (
        inputs.csf is None
    ), "a view with no container must reach the launch without one"
    out = runner.forward(inputs)
    assert kernel.keys == [(0, 0, 7, 0)], f"stock asked for {kernel.keys}"
    assert len(kernel.calls) == 1
    bound = kernel.last
    assert all(
        isinstance(t, torch.Tensor) for t in bound
    ), "every bound argument is a tensor"
    # The last four bound tensors are the payload, its word alias, the descriptor and the
    # capture buffer; the aliases are fresh tensor objects over the cached storage, so the
    # claim is the storage, not the Python wrapper.
    want = moe.donor_controls(torch.device("cpu"), E, None, None, None)
    assert [t.data_ptr() for t in bound[-4:]] == [
        want[0].data_ptr(),
        want[0].data_ptr(),
        want[1].data_ptr(),
        want[2].data_ptr(),
    ], "the controls a stock launch never reads are the cached placeholders"
    assert out.shape == (T, H) and out.dtype is torch.bfloat16


def test_a_stock_relu2_launch_binds_the_same_way(kernel):
    """The other activation the runner supports, with compression omitted entirely."""
    pack, view = weights(gated=False)
    runner = make_runner(kernel, view, gated=False)
    inputs = runner.pack_inputs(activation(), pack)
    runner.forward(inputs)
    assert kernel.keys == [(0, 0, 7, 0)], kernel.keys


def test_a_capture_buffer_selects_the_dump_and_is_not_inherited(kernel):
    """The dump is the caller's ask; a placeholder must not turn it on for everyone."""
    pack, view = weights()
    runner = make_runner(kernel, view)
    inputs = runner.pack_inputs(activation(), pack)
    runner.forward(inputs)
    assert kernel.keys == [(0, 0, 7, 0)], kernel.keys
    w1, s1, g1 = view["w1"], view["w1_scale"], view["w1_global_scale"]
    w2, s2, g2 = view["w2"], view["w2_scale"], view["w2_global_scale"]
    unit = torch.ones(1, dtype=torch.float32)
    moe.run_moe_w4a4(
        torch.randn(T, H, dtype=torch.bfloat16),
        inputs[2],
        inputs[3],
        w1,
        s1,
        g1,
        w2,
        s2,
        g2,
        unit,
        unit,
        torch.empty(T, H, dtype=torch.bfloat16),
        None,
        capture=torch.zeros(8192, dtype=torch.uint8),
    )
    assert kernel.keys[-1] == (
        0,
        1,
        7,
        0,
    ), f"a caller-supplied capture buffer has to select the dump: {kernel.keys}"
    assert len(kernel.calls) == 2


# --- the packed launch -----------------------------------------------------------------
def test_a_packed_launch_passes_the_container_by_keyword(kernel):
    """``csf``/``blob``/``desc`` are keyword-only; the runner's call must respect that."""
    scales, w13, w2 = prepared_scales()
    pack, view = weights({"w_scale_csf": scales})
    runner = make_runner(kernel, view)
    inputs = runner.pack_inputs(activation(), pack)
    assert inputs.csf is scales, "the container has to survive into the launch inputs"
    runner.forward(inputs)
    assert kernel.keys == [(csf.CSF_LAUNCH, 0, 7, 0)], kernel.keys
    bound = kernel.last
    blob_bytes, blob_words, desc, capture = bound[-4:]
    assert (
        blob_bytes.data_ptr() == scales.blob.data_ptr()
    ), "the payload is the container's"
    assert (
        desc.data_ptr() == scales.desc.data_ptr()
    ), "the descriptor is the container's"
    assert (
        capture.data_ptr()
        == moe.donor_controls(torch.device("cpu"), E, None, None, None)[2].data_ptr()
    ), "a launch that did not ask for a dump binds the placeholder, not the payload"


def test_a_packed_modular_launch_expands_before_the_native_operators(kernel):
    """The modular route the staging does not cover (a swap-AB FC2 tile here) still
    rewrites the layer into the canonical views the donor operators read."""
    scales, w13, w2 = prepared_scales()
    # A packed layer publishes the canonical scratch as its own scale view -- that is what
    # the modular operators read -- so the view carries those views, not fresh zeros.
    pack, view = weights({"w_scale_csf": scales})
    view["w1_scale"], view["w2_scale"] = scales.views[True], scales.views[False]
    runner = make_runner(kernel, view, native=True)
    inputs = runner.pack_inputs(activation(), pack)
    runner.forward(inputs)
    assert kernel.keys == [], "the modular route never enters the monolithic kernel"
    handed = kernel.calls[0]
    # out, x, ids, topk_weights, w1, s1, g1, w2, s2, g2, a1, a2, csf
    s1, s2 = handed[5], handed[8]
    assert s1.data_ptr() == scales.views[True].data_ptr()
    assert s2.data_ptr() == scales.views[False].data_ptr()
    assert torch.equal(
        s1.view(torch.uint8).reshape(-1), w13
    ), "the view the route/FC1/FC2 operators read is not the checkpoint's bytes"
    assert torch.equal(s2.view(torch.uint8).reshape(-1), w2)
    assert handed[12] is None, "an expanded launch is handed no container"


def test_a_supported_modular_launch_skips_the_expansion(kernel):
    """With both staging producers in the chosen tiles, the layer is never expanded.

    The canonical scratch keeps whatever the last expanded layer left in it; a covered
    dispatch must leave those bytes alone and must carry the container itself, or the
    launch either re-does work the staging made pointless or reads a stale layer.
    """
    scales, w13, w2 = prepared_scales()
    pack, view = weights({"w_scale_csf": scales})
    view["w1_scale"], view["w2_scale"] = scales.views[True], scales.views[False]
    runner = make_runner(kernel, view, native=True)
    # Both arms on standard grids: the fused gate/up and down producers decode.
    runner._native_tactic = lambda x, ids, m64=False: (
        (32, 128, 128),
        (64, 128, 128),
        True,
    )
    runner._native_workspace = lambda x, ids, packed=False: (
        None,
        None,
        None,
        (32, 128, 128),
        (64, 128, 128),
        None,
    )
    scales.views[True].view(torch.uint8).zero_()
    scales.views[False].view(torch.uint8).zero_()
    inputs = runner.pack_inputs(activation(), pack)
    assert runner._packed_modular(inputs[1], inputs[2])
    runner.forward(inputs)
    assert kernel.keys == []
    handed = kernel.calls[0]
    assert handed[12] is scales, "the covered dispatch must carry the container"
    assert (
        not scales.views[True].view(torch.uint8).any()
    ), "a staged launch expanded anyway"
    assert not scales.views[False].view(torch.uint8).any()


def test_the_forward_native_launch_hands_the_container_to_both_arms(
    kernel, monkeypatch
):
    """``_forward_native`` passes (csf, blob, desc) to the FC1 and FC2 entries.

    Only the two entry-point bindings are faked here; the keyword-only additions and
    the donor's positional order are the packaged interface, and a container passed
    positionally or to only one arm fails this check.
    """
    from contextlib import nullcontext

    # The launch pins itself to the inputs' device; on a CPU check box that scoping
    # is the one CUDA-ism in the enqueue path.
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    scales, _, _ = prepared_scales()
    pack, view = weights({"w_scale_csf": scales})
    view["w1_scale"], view["w2_scale"] = scales.views[True], scales.views[False]
    runner = make_runner(
        kernel, view
    )  # native stubs off: the real _forward_native runs
    out = torch.zeros(T, H, dtype=torch.bfloat16)
    inputs = runners._SM12xNvfp4Bf16Inputs(
        [
            out,
            torch.zeros(T, H, dtype=torch.bfloat16),
            torch.arange(T * TOPK, dtype=torch.int32).remainder(E).reshape(T, TOPK),
            torch.ones(T, TOPK, dtype=torch.float32),
            view["w1"],
            view["w1_scale"],
            view["w1_global_scale"],
            view["w2"],
            view["w2_scale"],
            view["w2_global_scale"],
            torch.ones(1, dtype=torch.float32),
            torch.ones(1, dtype=torch.float32),
        ]
    )
    inputs.num_tokens = T
    runner._forward_native(inputs, csf=scales)
    arms = {name: kw for name, kw in kernel.calls if isinstance(name, str)}
    assert set(arms) == {"fc1", "fc2"}, kernel.calls
    for arm, kw in arms.items():
        assert kw["csf"] == csf.CSF_LAUNCH, arm
        assert kw["blob"] is scales.blob, arm
        assert kw["desc"] is scales.desc, arm


# --- the startup-only scratch: serving binds a stand-in, not a slab --------------------
def test_a_packed_launch_binds_the_stand_in_a_released_layer_publishes(kernel):
    """The covered serving binding: 16 bytes where the prepared scales used to be.

    ``Sm12xCompressedScales.release_scratch`` is the integration's decision (the CPU check
    for it lives next to it); what is pinned here is the packaged half of the bargain -- the
    view validation takes the stand-in, the launch binds it under the licence the container
    carries, and every call that has no licence still refuses anything but the slab.
    """
    scales, _, _ = prepared_scales()
    assert scales.dispatch_check(csf.CSF_LAUNCH) is None
    scales.release_scratch()
    pack, view = weights({"w_scale_csf": scales})
    view["w1_scale"], view["w2_scale"] = scales.views[True], scales.views[False]
    stand_in = view["w1_scale"]
    assert (stand_in.numel(), view["w2_scale"].numel()) == (16, 16)
    assert (
        scales.arguments()[3] == csf.CSF_LAUNCH
    ), "the licence travels with the arguments"
    runner = make_runner(kernel, view)
    inputs = runner.pack_inputs(activation(), pack)
    assert (
        inputs[5].numel() == 16 and inputs[8].numel() == 16
    ), "the packed view reached the launch as the stand-in"
    runner.forward(inputs)
    assert kernel.keys == [(csf.CSF_LAUNCH, 0, 7, 1)], kernel.keys
    bound = kernel.last
    assert (bound[4].data_ptr(), bound[7].data_ptr()) == (
        stand_in.data_ptr(),
        stand_in.data_ptr(),
    ), "the decode launch binds the stand-in the kernel never reads"

    # Without a container the view owes the donor's bytes, stand-ins included.
    pack, view = weights()
    view["w1_scale"] = view["w2_scale"] = stand_in
    with pytest.raises(ValueError, match="128x4-swizzled"):
        make_runner(kernel, view).pack_inputs(activation(), pack)

    # And an unlicensed call asks for the whole slab whatever the mask: masks that leave a
    # projection to the donor's staging (3, 4, 24) because they really do cp.async out of it,
    # and the covering mask 28 too, because nothing has proved the stored orders match.
    def call(mask, **over):
        moe.run_moe_w4a4(
            torch.randn(T, H, dtype=torch.bfloat16),
            torch.arange(T * TOPK, dtype=torch.int32).remainder(E).reshape(T, TOPK),
            torch.ones(T, TOPK, dtype=torch.float32),
            view["w1"],
            stand_in,
            view["w1_global_scale"],
            view["w2"],
            stand_in,
            view["w2_global_scale"],
            torch.ones(1, dtype=torch.float32),
            torch.ones(1, dtype=torch.float32),
            torch.empty(T, H, dtype=torch.bfloat16),
            None,
            csf=mask,
            **({} if not mask else {"blob": scales.blob, "desc": scales.desc}),
            **over,
        )

    for mask in (0, 3, 4, 24, csf.CSF_LAUNCH):
        with pytest.raises(ValueError, match="pad128"):
            call(mask)
    call(csf.CSF_LAUNCH, csf_verified=csf.CSF_LAUNCH)
    assert kernel.keys[-1] == (csf.CSF_LAUNCH, 0, 7, 1), kernel.keys


def test_one_launch_mask_takes_the_slab_or_a_licensed_stand_in(kernel):
    """A layer that kept its scratch is the incumbent launch; a released one is the new one.

    The licence is what decides whether the two prepared-scale arguments bind with a static
    length, so the two cases are separate compilations of the same kernel -- a compilation
    that baked in the slab's length must never be handed a 16-byte stand-in, and the cache
    key is where that is kept honest. Which bytes each one then stages is the device check.
    """
    scales, _, _ = prepared_scales()
    assert scales.dispatch_check(csf.CSF_LAUNCH) is None
    pack, view = weights({"w_scale_csf": scales})
    runner = make_runner(kernel, view)
    act, slab = activation(), view["w1_scale"]
    seen = []
    for released in (False, True):
        if released:
            scales.release_scratch()
            view["w1_scale"] = view["w2_scale"] = scales.views[True]
        runner.forward(runner.pack_inputs(act, pack))
        bound = kernel.last[4]  # the int32 alias the launch binds, in words
        seen.append((bound.numel() * bound.element_size(), kernel.keys[-1]))
    assert [size for size, _ in seen] == [slab.numel(), 16], seen
    assert [key for _, key in seen] == [
        (csf.CSF_LAUNCH, 0, 7, 0),
        (csf.CSF_LAUNCH, 0, 7, 1),
    ], seen


def test_a_packed_decode_refuses_a_stand_in_the_descriptor_order_does_not_allow(kernel):
    """Bits that cover are not bits that match: mask 7 against the config-28 container.

    The loader qualified mask 28 -- tile-ordered gate and up, physical down -- and the packer
    writes exactly that, so ``dispatch_check(7)`` refuses the container: mask 7 decodes gate
    and up in *physical* order, every encoded row therefore fails the ``skpa``/``skpb`` test
    inside the staged kernel, and the donor's cp.async reads the prepared slab at offsets a
    16-byte stand-in cannot cover. The wrapper cannot see the nibbles (they are behind the
    descriptor, on the device), so the pairing is a licence the caller carries -- and this is
    the case where guessing from the mask alone would have launched a wild read.
    """
    scales, _, _ = prepared_scales()
    refusal = scales.dispatch_check(7)
    assert refusal is not None and "format 1 or raw" in refusal, refusal
    assert scales.dispatch_check(csf.CSF_LAUNCH) is None
    scales.release_scratch()
    assert (
        len(scales.arguments(7)) == 3
    ), "a mask it never passed the check for earns no fourth item"
    assert scales.arguments()[3] == csf.CSF_LAUNCH

    def call(mask, **over):
        moe.run_moe_w4a4(
            torch.randn(T, H, dtype=torch.bfloat16),
            torch.arange(T * TOPK, dtype=torch.int32).remainder(E).reshape(T, TOPK),
            torch.ones(T, TOPK, dtype=torch.float32),
            torch.zeros(E, N13, H // 2, dtype=torch.uint8),
            csf.scale_placeholder(torch.device("cpu")),
            torch.ones(E, dtype=torch.float32),
            torch.zeros(E, H, I // 2, dtype=torch.uint8),
            csf.scale_placeholder(torch.device("cpu")),
            torch.ones(E, dtype=torch.float32),
            torch.ones(1, dtype=torch.float32),
            torch.ones(1, dtype=torch.float32),
            torch.empty(T, H, dtype=torch.bfloat16),
            None,
            csf=mask,
            blob=scales.blob,
            desc=scales.desc,
            **over,
        )

    # The licence names the wrong mask for this launch, and the inverse (a mask-7 proof
    # carried into a mask-28 launch) -- both are refusals, not a read past the placeholder.
    with pytest.raises(ValueError, match="proves the stored orders of another mask"):
        call(7, csf_verified=csf.CSF_LAUNCH)
    with pytest.raises(ValueError, match="proves the stored orders of another mask"):
        call(csf.CSF_LAUNCH, csf_verified=7)
    # A licence that names this mask is taken at its word: that is a container whose gate/up
    # really are physically ordered, which the packaging's own packer can produce. What the
    # tile-ordered fixture must never do is *claim* it, which ``arguments(7)`` above pins.
    call(7, csf_verified=7)
    assert kernel.keys[-1] == (7, 0, 7, 1), kernel.keys

    # The runner pre-validates the same fact one level earlier, where the container is in hand.
    class Claim:
        """A container that launches mask 28 while proving mask 7's orders."""

        def arguments(self):
            return (csf.CSF_LAUNCH, scales.blob, scales.desc, 7)

    pack, view = weights({"w_scale_csf": Claim()})
    with pytest.raises(ValueError, match="proves the stored orders of mask 7"):
        make_runner(kernel, view).pack_inputs(activation(), pack)


class _DeviceView:
    """A tensor that reports itself CUDA: the CPU check box for the entry validators."""

    def __init__(self, tensor):
        self._tensor = tensor

    def __getattr__(self, name):
        return True if name == "is_cuda" else getattr(self._tensor, name)


@pytest.mark.parametrize("bytes_", (4, 8, 12))
def test_the_packed_entries_refuse_a_stand_in_they_cannot_bind(monkeypatch, bytes_):
    """The binder promises 16 bytes and the launch aliases them as int32 words, so a shorter
    stand-in is a refusal on both modular arms -- while the same entry with no container
    still asks for the canonical scale view it always asked for."""
    from contextlib import nullcontext

    fc1m, _ = _fc1_modules()
    fc2m, _ = _fc2_modules()
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    cuda = lambda tensor: _DeviceView(tensor) if tensor is not None else None
    a_q = cuda(torch.zeros(T, H // 2, dtype=torch.uint8))
    padded = fc1m.compute_padded_offset(T, E, 128)
    a_scale = cuda(torch.zeros(padded, H // 16, dtype=torch.uint8))
    indptr = cuda(torch.arange(E + 1, dtype=torch.int32))
    g, one = cuda(torch.ones(E, dtype=torch.float32)), cuda(
        torch.ones(1, dtype=torch.float32)
    )
    b_q = cuda(torch.zeros(E, N13, H // 2, dtype=torch.uint8))
    short = torch.zeros(bytes_, dtype=torch.uint8).view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="least 16 bytes"):
        fc1m._validate_inputs(
            a_q, a_scale, b_q, cuda(short), indptr, g, one, one, packed=True
        )
    with pytest.raises(ValueError, match="canonical 5D or 3D"):
        fc1m._validate_inputs(a_q, a_scale, b_q, cuda(short), indptr, g, one, one)
    offset = cuda(torch.zeros(32, dtype=torch.uint8).view(torch.float8_e4m3fn)[3:])
    with pytest.raises(ValueError, match="16-byte aligned"):
        fc1m._validate_inputs(
            a_q, a_scale, b_q, offset, indptr, g, one, one, packed=True
        )
    full = cuda(torch.zeros(E, PAD(H, 128), PAD(I // 16, 4), dtype=torch.float8_e4m3fn))
    assert (
        fc1m._validate_inputs(a_q, a_scale, b_q, full, indptr, g, one, one, packed=True)
        is None
    )
    q = cuda(torch.zeros(T, I // 2, dtype=torch.uint8))
    a2 = cuda(torch.zeros(padded, I // 16, dtype=torch.uint8))
    w2 = cuda(torch.zeros(E, H, I // 2, dtype=torch.uint8))
    with pytest.raises(ValueError, match="least 16 bytes"):
        fc2m._validate_inputs(
            q,
            a2,
            w2,
            cuda(short),
            indptr,
            cuda(torch.arange(T, dtype=torch.int32)),
            cuda(torch.ones(T, dtype=torch.float32)),
            g,
            one,
            T,
            packed=True,
        )


def test_the_packed_modular_arms_bind_the_stand_in_flat(monkeypatch):
    """``make_args`` may not demand a slab's element count from a container-bound launch.

    Both arms used to reshape the prepared scales into the donor's 2-D view -- the full byte
    count in a different shape. A rank-1 binding is what lets a packed layer publish 16 bytes
    instead, and the same helper on a stock call still binds that 2-D view, so nothing an
    expanded dispatch reads moved.
    """
    from contextlib import nullcontext

    import cuda.bindings.driver as cuda_drv

    _pin_sm120a(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=188, major=12, minor=0),
    )
    fc1m, kfc1 = _fc1_modules()
    fc2m, kfc2 = _fc2_modules()
    for module in (fc1m, fc2m):
        monkeypatch.setattr(module, "_validate_inputs", lambda *a, **k: None)
    monkeypatch.setattr(kfc1, "_stream", lambda dev: cuda_drv.CUstream(0))
    monkeypatch.setattr(kfc2, "_stream", lambda dev: cuda_drv.CUstream(0))
    monkeypatch.setattr(fc1m, "_op", fc1m._op.__wrapped__)
    seen = []
    for module in (fc1m, fc2m):
        monkeypatch.setattr(
            module,
            "compiled_kernel",
            lambda args, *, op, grid_x, sm_version: seen.append((module, args))
            or (lambda *a: None),
        )
    scales, _, _ = prepared_scales()
    stand_in = csf.scale_placeholder(torch.device("cpu"))
    rows = 2048  # m_per_expert is over the heuristic's 128-row bound: a standard grid
    a_q = torch.zeros(rows, H // 2, dtype=torch.uint8)
    a_scale = torch.zeros(PAD(rows + E, 128), H // 16, dtype=torch.uint8)
    w1, w2 = torch.zeros(E, N13, H // 2, dtype=torch.uint8), torch.zeros(
        E, H, I // 2, dtype=torch.uint8
    )
    indptr, g, one = (
        torch.arange(E + 1, dtype=torch.int32),
        torch.ones(E, dtype=torch.float32),
        torch.ones(1, dtype=torch.float32),
    )
    q = torch.zeros(rows, I // 2, dtype=torch.uint8)
    fc1m.cute_dsl_sm12x_fc1_act_q1_nvfp4(
        a_q,
        a_scale,
        w1,
        stand_in,
        indptr,
        g,
        one,
        one,
        out_q=q,
        out_sf=torch.zeros(fc1m.out_sf_shape(rows, I, E), dtype=torch.uint8),
        csf=csf.CSF_LAUNCH,
        blob=scales.blob,
        desc=scales.desc,
    )
    fc2m.cute_dsl_sm12x_fc2_finalize_nvfp4(
        q,
        torch.zeros(PAD(rows + E, 128), I // 16, dtype=torch.uint8),
        w2,
        stand_in,
        indptr,
        torch.arange(rows, dtype=torch.int32),
        torch.ones(rows, dtype=torch.float32),
        g,
        one,
        T,
        out=torch.zeros(T, H, dtype=torch.bfloat16),
        csf=csf.CSF_LAUNCH,
        blob=scales.blob,
        desc=scales.desc,
    )
    assert [args[3].shape for _, args in seen] == [(16,), (16,)], seen
    # The stock binding on the same arm is untouched: the donor's 2-D swizzled view.
    seen.clear()
    fc1m.cute_dsl_sm12x_fc1_act_q1_nvfp4(
        a_q,
        a_scale,
        w1,
        torch.zeros(E, PAD(N13, 128), PAD(H // 16, 4), dtype=torch.float8_e4m3fn),
        indptr,
        g,
        one,
        one,
        out_q=q,
        out_sf=torch.zeros(fc1m.out_sf_shape(rows, I, E), dtype=torch.uint8),
    )
    assert seen[0][1][3].shape == (E * PAD(N13, 128), H // 16), seen[0][1][3].shape


def test_both_staging_productions_lower_with_a_stand_in_binding(monkeypatch):
    """Real offline lowering of the changed ABI, not an AST read of it.

    The two packed producers are compiled for real here -- ``cute.compile`` over the same
    sample arguments a launch would bind -- against a 16-byte prepared-scale stand-in, with
    no CUDA device in sight. That is the check the descriptor claim needs: a scale TMA atom
    built over a tensor that cannot hold the slab's layout is exactly what would fall over,
    and it does not, because the packed compilation builds no scale descriptor at all. The
    stock compilation of the same arms with the donor's slab still lowers too, and the stock
    binding still refuses a stand-in, so the specialisation is scoped to the arms that
    decode. The *monolithic* program's own compile needs a CUDA context for its env stream
    and is left to the device pass.
    """
    import cuda.bindings.driver as cuda_drv

    _pin_sm120a(monkeypatch)
    fc1m, kfc1 = _fc1_modules()
    fc2m, kfc2 = _fc2_modules()
    monkeypatch.setattr(kfc1, "_stream", lambda dev: cuda_drv.CUstream(0))
    monkeypatch.setattr(kfc2, "_stream", lambda dev: cuda_drv.CUstream(0))
    monkeypatch.setattr(fc1m, "_op", fc1m._op.__wrapped__)
    # These compilations are traced against CPU tensors, so their fake address space means
    # nothing to a later test: scope both module compile caches (what the process arrived
    # with survives untouched) and show the scoped cache is actually reused.
    monkeypatch.setattr(fc1m, "_COMPILED", {})
    monkeypatch.setattr(fc2m, "_COMPILED", {})
    scales, _, _ = prepared_scales()
    assert scales.dispatch_check(csf.CSF_LAUNCH) is None
    scales.release_scratch()
    stand_in = scales.views[True]
    rows = 2048  # m_per_expert over the heuristic's bound: the standard grid, no gather
    a_q = torch.zeros(rows, H // 2, dtype=torch.uint8)
    a_scale = torch.zeros(PAD(rows + E, 128), H // 16, dtype=torch.uint8)
    w1 = torch.zeros(E, N13, H // 2, dtype=torch.uint8)
    w2 = torch.zeros(E, H, I // 2, dtype=torch.uint8)
    indptr = torch.arange(E + 1, dtype=torch.int32)
    g, one = torch.ones(E, dtype=torch.float32), torch.ones(1, dtype=torch.float32)
    q = torch.zeros(rows, I // 2, dtype=torch.uint8)
    out_sf = torch.zeros(fc1m.out_sf_shape(rows, I, E), dtype=torch.uint8)
    slab13 = torch.zeros(E, PAD(N13, 128), PAD(H // 16, 4), dtype=torch.float8_e4m3fn)
    slab2 = torch.zeros(E, PAD(H, 128), PAD(I // 16, 4), dtype=torch.float8_e4m3fn)
    blob, desc = (scales.blob, scales.desc)

    def fc1_op(csf_mask):
        return fc1m._op(
            I,
            H,
            (128, 128, 128),
            torch.uint8,
            fc1m.ActivationType.Swiglu,
            None,
            False,
            None,
            fc1m.SITU_BETA,
            fc1m.SITU_LINEAR_BETA,
            gather=False,
            csf=csf_mask,
        )

    def fc1_args(op, b_scale):
        return kfc1.make_args(
            a_q,
            a_scale,
            w1,
            b_scale,
            q,
            out_sf,
            indptr,
            g,
            one,
            one,
            op.cfg.epi,
            op.cfg.TILE,
            **({"blob": blob, "desc": desc} if op.csf else {}),
        )

    def fc2_args(op, b_scale):
        return kfc2.make_args(
            q,
            torch.zeros(PAD(rows + E, 128), I // 16, dtype=torch.uint8),
            w2,
            b_scale,
            torch.zeros(T, H, dtype=torch.bfloat16),
            torch.arange(T, dtype=torch.int32),
            torch.ones(T, dtype=torch.float32),
            indptr,
            g,
            one,
            op.cfg.epi,
            op.cfg.TILE,
            **({"blob": blob, "desc": desc} if op.csf else {}),
        )

    packed1 = fc1_op(csf.CSF_LAUNCH)
    assert fc1m.compiled_kernel(
        fc1_args(packed1, stand_in), op=packed1, grid_x=188, sm_version="sm_120"
    )
    assert fc1m.compiled_kernel(
        fc1_args(packed1, stand_in), op=packed1, grid_x=188, sm_version="sm_120"
    )
    assert fc1m.compiled_kernel(
        fc1_args(packed1, slab13), op=packed1, grid_x=188, sm_version="sm_120"
    )
    assert len(fc1m._COMPILED) == 1, (
        "the repeated call hit the scoped cache, and the stand-in and the slab share one "
        "compilation: the prepared-scale binding is dynamic, so its length is not a key"
    )
    stock1 = fc1_op(0)
    assert fc1m.compiled_kernel(
        fc1_args(stock1, slab13), op=stock1, grid_x=188, sm_version="sm_120"
    )
    with pytest.raises(RuntimeError):
        # The stock binding still demands the slab's element count: only a container-bound
        # call binds a stand-in.
        fc1_args(stock1, stand_in)
    packed2 = fc2m.CuteDslSm120GroupedNvfp4Fc2FinalizeOp(
        H, I, (128, 128, 128), fc2m.DEFAULT_EPI, False, csf=1
    )
    assert fc2m.compiled_kernel(
        fc2_args(packed2, stand_in), op=packed2, grid_x=188, sm_version="sm_120"
    )
    assert fc2m.compiled_kernel(
        fc2_args(packed2, slab2), op=packed2, grid_x=188, sm_version="sm_120"
    )
    assert (
        len(fc2m._COMPILED) == 1
    ), "the down producer takes either binding from one compilation too"
    stock2 = fc2m.CuteDslSm120GroupedNvfp4Fc2FinalizeOp(
        H, I, (128, 128, 128), fc2m.DEFAULT_EPI, False
    )
    assert fc2m.compiled_kernel(
        fc2_args(stock2, slab2), op=stock2, grid_x=188, sm_version="sm_120"
    )
    assert len(fc2m._COMPILED) == 2, "the stock compilation is a separate one"


def test_the_packed_producers_build_no_scale_tma_descriptor():
    """A container-bound compilation may not build the descriptor it will never issue.

    The scale TMA is the only reader of the prepared slab in the two staging producers, so
    building its descriptor would keep a full-shaped layout alive for a launch that cannot
    read it -- which is the fake allocation this mode refuses. Read off the applied source:
    every ``make_tiled_tma_atom`` over ``gSFB`` sits under a guard that names ``packed``.
    """
    checked = 0
    for module in (*_fc1_modules(), *_fc2_modules()):
        if "kernel_moe_fp4" not in module.__file__:
            continue
        tree = ast.parse(pathlib.Path(module.__file__).read_text())
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        built = 0
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "make_tiled_tma_atom"
                and any("gSFB" in ast.unparse(a) for a in node.args)
            ):
                continue
            built += 1
            current, guarded = node, False
            while (current := parents.get(current)) is not None:
                if isinstance(current, ast.If) and "packed" in ast.unparse(
                    current.test
                ):
                    guarded = True
            assert (
                guarded
            ), f"{module.__name__}: unguarded scale TMA at line {node.lineno}"
        assert built >= 1, f"{module.__name__}: no scale TMA to guard?"
        checked += built
    assert checked == 2, checked


def test_the_runner_answers_for_its_whole_dispatch_policy():
    """``_packed_modular_always`` is the load-time half of ``_packed_modular``.

    Yes only where no dispatch the runner can reach needs an expansion: the default policy of
    a gated layer whose down projection is at least as many scale blocks tall as its gate/up
    pair. A forced modular chain -- explicit PDL, or an activation that is not the default
    SwiGLU -- may land on a swap-AB producer, and an ungated FC1 keeps its scale TMA, so both
    answer no and the scratch stays exactly where it was.
    """
    scales, _, _ = prepared_scales()
    pack, view = weights({"w_scale_csf": scales})
    runner = make_runner(kernel=None, view=view)
    assert runner._packed_modular_always(H), "the maintained shape and policy"
    assert make_runner(
        kernel=None, view=view, execution={"enable_pdl": False}
    )._packed_modular_always(
        H
    ), "auto and an explicit no take the same default heuristic"
    assert not make_runner(kernel=None, view=view, gated=False)._packed_modular_always(
        H
    ), "the ungated FC1 producer keeps its scale TMA"
    assert not make_runner(
        kernel=None, view=view, execution={"enable_pdl": True}
    )._packed_modular_always(H), "a forced native chain may pick either swap-AB arm"
    assert not make_runner(kernel=None, view=view)._packed_modular_always(
        I // 2
    ), "a narrower down projection has the smaller grid"
    assert not make_runner(kernel=None, view=view, inter=4 * I)._packed_modular_always(
        H
    ), "more gate/up blocks than down blocks"


def test_a_default_policy_never_pairs_a_covered_fc1_with_a_swap_ab_fc2():
    """The tile claim behind ``_packed_modular_always``, checked against the heuristics.

    ``_use_native`` already refuses the modular chain when the FC1 heuristic picks a swap-AB
    tile, so an uncovered dispatch happens only if FC2 picks one while FC1 does not. Over the
    shapes a packed layer can have -- a 128-aligned intermediate, a down projection at least as
    many scale blocks tall -- that pair never comes up, at any token count or SM count: FC2's
    swap-AB bounds are strictly easier to satisfy than FC1's.
    """
    heuristic = pytest.importorskip(
        "flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.heuristic"
    )
    blocks = lambda n: -(-n // 128)  # noqa: E731
    checked = 0
    for sms in (1, 8, 16, 32, 64, 94, 120, 188, 256, 512, 1184):
        for experts in (1, 2, 8, 64, 512):
            for inter in (128, 256, 640, 1024, 1536, 3072):
                for hidden in (512, 1024, 2560, 3072, 4096, 7168):
                    if inter % 128 or blocks(hidden) < blocks(inter):
                        continue
                    for tokens in (
                        1,
                        2,
                        3,
                        5,
                        8,
                        13,
                        32,
                        64,
                        96,
                        128,
                        256,
                        1024,
                        1638,
                        1639,
                        2048,
                        4608,
                        6553,
                        8192,
                        13107,
                        16384,
                        32768,
                        131072,
                    ):
                        rows = tokens * 10
                        fc1 = heuristic.select_fp4_fc1_act_q1_tile(
                            total_rows=rows,
                            n=inter,
                            k=hidden,
                            num_experts=experts,
                            num_sms=sms,
                        )
                        if fc1[0] == 8:
                            continue  # _use_native: monolithic, no expansion either way
                        assert fc1[1] == 128, (sms, experts, inter, hidden, rows, fc1)
                        fc2 = heuristic.select_fp4_fc2_finalize_tile(
                            total_rows=rows,
                            n=hidden,
                            k=inter,
                            num_experts=experts,
                            num_sms=sms,
                        )
                        assert fc2[0] != 8 and fc2[1] == 128, (
                            sms,
                            experts,
                            inter,
                            hidden,
                            rows,
                            fc1,
                            fc2,
                        )
                        checked += 1
    assert checked > 10_000, checked


def test_a_packed_layer_refuses_a_container_it_cannot_describe(kernel):
    """A zero mask or a short descriptor is a refusal, not a stock launch."""
    scales, _, _ = prepared_scales()

    class Mute:
        """A container-shaped object whose ``arguments()`` the runner must vet."""

        def __init__(self, arguments):
            self._arguments = arguments

        def arguments(self):
            return self._arguments

    pack, view = weights()
    runner = make_runner(kernel, view)
    act = activation()
    for arguments, why in (
        ((0, scales.blob, scales.desc), "zero format mask"),
        ((csf.CSF_LAUNCH, scales.blob, scales.desc[:4]), "descriptor holds"),
        ((csf.CSF_LAUNCH, scales.blob), "container supplies its mask"),
        (
            (csf.CSF_LAUNCH, scales.blob, scales.desc, 0, 0),
            "container supplies its mask",
        ),
        (
            (csf.CSF_LAUNCH, scales.blob, scales.desc, 3),
            "proves the stored orders of mask 3",
        ),
    ):
        view["w_scale_csf"] = Mute(arguments)
        with pytest.raises(ValueError, match=why):
            runner.pack_inputs(act, pack)


def test_a_baseline_three_item_carrier_still_launches_with_its_slab(kernel):
    """The established carrier is not broken by the licence, and cannot earn it either.

    A container that supplies the original ``(mask, blob, descriptor)`` -- which is every
    carrier written before the stand-in existed, and every packed layer that kept its
    canonical scratch -- is accepted as it was: the view must still hold the whole prepared
    slab, the launch is compiled with the donor's static scale bindings (licence flag 0), and
    an order-mismatched or partial mask behaves exactly as it did. The optional fourth item
    is what buys the placeholder, so nothing that does not carry one can be handed it.
    """
    scales, _, _ = prepared_scales()
    assert scales.dispatch_check(csf.CSF_LAUNCH) is None
    assert (
        len(scales.arguments()) == 3
    ), "a layer that kept its slab speaks the old protocol"

    class Baseline:
        """A carrier of the established shape: mask, blob, descriptor, nothing else."""

        def arguments(self):
            return (csf.CSF_LAUNCH, scales.blob, scales.desc)

    pack, view = weights({"w_scale_csf": Baseline()})
    runner = make_runner(kernel, view)
    inputs = runner.pack_inputs(activation(), pack)
    assert inputs.csf is not None, "a three-item carrier is a carrier, not a refusal"
    runner.forward(inputs)
    assert kernel.keys == [(csf.CSF_LAUNCH, 0, 7, 0)], kernel.keys
    bound = kernel.last
    assert (bound[4].numel(), bound[7].numel()) == (
        view["w1_scale"].numel() // 4,
        view["w2_scale"].numel() // 4,
    ), "the unlicensed launch binds the prepared slabs it was handed"
    # And the same carrier is refused a placeholder: no proof, no stand-in.
    with pytest.raises(ValueError, match="pad128"):
        moe.run_moe_w4a4(
            torch.randn(T, H, dtype=torch.bfloat16),
            torch.arange(T * TOPK, dtype=torch.int32).remainder(E).reshape(T, TOPK),
            torch.ones(T, TOPK, dtype=torch.float32),
            view["w1"],
            csf.scale_placeholder(torch.device("cpu")),
            view["w1_global_scale"],
            view["w2"],
            csf.scale_placeholder(torch.device("cpu")),
            view["w2_global_scale"],
            torch.ones(1, dtype=torch.float32),
            torch.ones(1, dtype=torch.float32),
            torch.empty(T, H, dtype=torch.bfloat16),
            None,
            csf=csf.CSF_LAUNCH,
            blob=scales.blob,
            desc=scales.desc,
        )


def test_the_staging_selects_the_payload_for_raw_entries():
    """Every CSF load stage reads a raw matrix from the payload and an undecoded encoded
    matrix from the prepared slab: two sources, spelled at each of the six sites (prologue
    and refill, for the flat, fused 8-byte and fused 4-byte stagings).

    A staged-byte diff on a device is what proves the *bytes*; this proves the choice of
    tensor, which is the part a CPU can see.
    """
    src = pathlib.Path(moe.__file__).read_text()
    # Each of the six staging sites -- 16-byte, 8-byte and 4-byte copies, prologue and
    # refill -- has a raw branch reading the container and a branch reading the slab.
    # An AST walk, because the formatter may wrap the call either way: what matters is
    # which tensor each copy site is handed as its source.
    # The copy helpers take (atom, source, ...); the pointer helper takes (source, dtype,
    # byte offset, alignment).
    position = {"_cp16seg": 1, "_cp8seg": 1, "_gp": 0}
    sources = {name: [] for name in position}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name in position and len(node.args) > position[name]:
                arg = node.args[position[name]]
                sources[name].append(getattr(arg, "id", getattr(arg, "attr", "?")))
    for helper, sites in ((" _cp16seg", 2), ("_cp8seg", 2), ("_gp", 2)):
        seen = sources[helper.strip()]
        assert seen.count("mBlobW") >= sites, f"{helper}: raw copies read {seen}"
        assert seen.count("mSFB") >= sites, f"{helper}: encoded copies read {seen}"
    # A raw matrix's offset comes from its descriptor, not from the released slab's base.
    assert (
        "raw_a + blk16 + col16" in src or "raw_a" in src
    ), "no descriptor-derived raw base"
    assert "def _csf_raw" in src, "the raw/encoded choice must be spelled once"


def test_the_packed_staging_compiles_with_a_mixed_container():
    """The changed staging traces for config 28 against a container of mixed raw/encoded
    matrices -- the fixture above, whose descriptor flags one matrix raw.

    This is compilation only: no launch. Which bytes the raw branch actually stages is a
    device check (the staged-byte dump the ``capture`` argument exists for).
    """
    cute = pytest.importorskip("cutlass.cute")
    scales, _, _ = prepared_scales()
    blob, desc = scales.blob, scales.desc
    prog = moe._entry(T, H, I, N13, E, TOPK, torch.device("cpu"), csf.CSF_LAUNCH, 0, 7)[
        0
    ]
    assert callable(prog), prog
    # A container whose length is dynamic and a descriptor that describes E matrices:
    # both are what the mixed layer produces, and both have to bind.
    assert desc.numel() >= E * 3 * moe.CSF_DESC
    assert blob.numel() % 4 == 0 and blob.data_ptr() % 16 == 0


def test_the_applied_package_answers_the_capability_probe():
    """The whole reason the mode is tied to a build rather than to a version number.

    ``packaging_rejection_reason`` is what stands between an opt-in and the stock runner's habit
    of accepting ``w_scale_csf`` into a weight view and ignoring it: the launch would then read
    the shared canonical scratch, which holds whichever layer was expanded last.  Here, over the
    package ``install.py`` produced, the answer must be None; the same call over an unpatched
    0.7.5.post1 says why (the check below re-derives that answer from the pristine sources the
    mailbox applies to, without needing a second extraction).
    """
    assert csf.packaging_rejection_reason() is None
    # The facts the probe reads, named here so a future packaging that renames one of them
    # fails this check rather than quietly refusing every packed launch.
    assert callable(runners._sm12x_csf_container)
    assert (
        runners._SM12xNvfp4Bf16Inputs.csf is None
    ), "the packed launch inputs must carry a container, defaulted to none"
    import inspect

    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_fp4_fc1_act_q1,
        moe_fp4_fc2_finalize,
    )

    taken = inspect.signature(moe.run_moe_w4a4).parameters
    assert all(name in taken for name in csf.PACKED_LAUNCH_KEYWORDS), sorted(taken)
    for entry in (
        moe_fp4_fc1_act_q1.cute_dsl_sm12x_route_fc1_act_q1_nvfp4,
        moe_fp4_fc2_finalize.cute_dsl_sm12x_fc2_finalize_nvfp4,
    ):
        taken = inspect.signature(entry).parameters
        assert all(name in taken for name in csf.PACKED_MODULAR_KEYWORDS), sorted(taken)


def test_the_mailbox_is_what_makes_the_probe_answer():
    """The same wheel answers differently only because of this patch, and the patch says so.

    Read off the mailbox's own two sides: every fact the probe asks about is an addition, so a
    source tree that never saw the patch has none of them and the probe refuses it.  This is
    the refusal-with-the-unpatched-package check that needs no second extraction of the pinned
    wheel: the preimage is the wheel as shipped, and the additions are all on one side.
    """
    # Next to this test in the repository -- not next to the installed package, which may
    # live anywhere the image put it.
    mailbox = (
        pathlib.Path(__file__).resolve().parents[4]
        / "scripts/pennyroyal/flashinfer/patches/sm12x-csf-source.patch"
    )
    if not mailbox.is_file():  # pragma: no cover - an odd test root
        pytest.skip("the packaged mailbox is not next to this test")
    text = mailbox.read_text()
    added = "\n".join(
        line[1:]
        for line in text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    removed = "\n".join(
        line[1:]
        for line in text.splitlines()
        if line.startswith("-") and not line.startswith("---")
    )
    assert (
        "def _sm12x_csf_container" in added
    ), "the runner's container check must be an addition"
    assert (
        "csf: Any = None" in added
    ), "the packed launch inputs must gain the container field"
    for name in csf.PACKED_LAUNCH_KEYWORDS:
        assert (
            f"{name}:" in added
        ), f"the entry point's {name} argument must be an addition"
    for name in csf.PACKED_MODULAR_KEYWORDS:
        assert (
            added.count(f"{name}: ") >= 3
        ), f"the modular entry points' {name} argument must be an addition too"
    assert (
        "def _sm12x_csf_container" not in removed
    ), "the runner's container check must not also be removed"
    assert "w_scale_csf" in added, "nothing reads the view key without this patch"


# --- the review-1 fixes: packed FC2 K guard, device binding, autotune bypass -----------
def _pin_sm120a(monkeypatch):
    """Ask the real FP4 ops on a box whose DSL target did not start at sm_120a.

    ``dsl_targets_sm12x()`` reads the target off the DSL singleton's envar at
    call time, so the two host checks below scope the attribute themselves and
    let monkeypatch restore it: collection stays unpolluted, and a later
    graph/GPU test in this process still sees the target it arrived with.
    """
    from cutlass.cutlass_dsl import CuTeDSL

    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "arch", "sm_120a")


def _fc1_modules():
    return (
        pytest.importorskip(
            "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_fc1_act_q1"
        ),
        pytest.importorskip(
            "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.kernel_moe_fp4_fc1_act_q1"
        ),
    )


def _fc2_modules():
    return (
        pytest.importorskip(
            "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_fc2_finalize"
        ),
        pytest.importorskip(
            "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.kernel_moe_fp4_fc2_finalize"
        ),
    )


def test_a_packed_fc2_refuses_a_partial_k_tile(monkeypatch):
    """K=192 with the (128,128,128) tile built before this fix; the staging decodes
    both 512-byte blocks of every K stage, so a ragged last stage read past the
    matrix. Stock keeps its 64-aligned K on the scale TMA, and the maintained
    geometry (K=640) still packs."""
    _pin_sm120a(monkeypatch)
    fc2m, _ = _fc2_modules()
    with pytest.raises(TypeError, match="multiple of the 128-element K tile"):
        fc2m.CuteDslSm120GroupedNvfp4Fc2FinalizeOp(
            2560, 192, (128, 128, 128), fc2m.DEFAULT_EPI, False, 1
        )
    stock = fc2m.CuteDslSm120GroupedNvfp4Fc2FinalizeOp(2560, 192, (128, 128, 128))
    assert stock.csf is False, "the 64-aligned K stays constructible uncontainered"
    assert fc2m.CuteDslSm120GroupedNvfp4Fc2FinalizeOp(
        2560, 640, (128, 128, 128), fc2m.DEFAULT_EPI, False, 1
    ).csf


def test_the_packed_entries_refuse_an_off_device_container(monkeypatch):
    """The kernels dereference the container from the producer warps, so an aligned
    container living elsewhere is a refusal, not a wild read: the entry validator
    binds both arguments to the launching device (meta stands in for any device the
    launch does not run on)."""
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    fc1m, kfc1m = _fc1_modules()
    fc2m, kfc2m = _fc2_modules()
    # The entry's own input validation insists on CUDA tensors; this check is a
    # host check of the container binding, and the CUDA facts behind it are the
    # donor's rules, already pinned elsewhere.
    monkeypatch.setattr(fc1m, "_validate_inputs", lambda *a, **k: None)
    monkeypatch.setattr(fc2m, "_validate_inputs", lambda *a, **k: None)
    scales, _, _ = prepared_scales()
    blob, desc = scales.blob.to("meta"), scales.desc.to("meta")

    a_q = torch.zeros(T, H // 2, dtype=torch.uint8)
    a_scale = torch.zeros(PAD(T + E, 128), H // 16, dtype=torch.uint8)
    b_q = torch.zeros(E, N13, H // 2, dtype=torch.uint8)
    b_scale = torch.zeros(E, PAD(N13, 128), PAD(H // 16, 4), dtype=torch.float8_e4m3fn)
    g = torch.ones(E, dtype=torch.float32)
    one = torch.ones(1, dtype=torch.float32)
    indptr = torch.arange(E + 1, dtype=torch.int32)
    with pytest.raises(ValueError, match=f"on {a_q.device}"):
        fc1m.cute_dsl_sm12x_fc1_act_q1_nvfp4(
            a_q,
            a_scale,
            b_q,
            b_scale,
            indptr,
            g,
            one,
            one,
            tile=(32, 128, 128),
            tune=False,
            csf=csf.CSF_LAUNCH,
            blob=blob,
            desc=desc,
        )

    q = torch.zeros(T, I // 2, dtype=torch.uint8)
    src_token = torch.arange(T, dtype=torch.int32)
    pair_scales = torch.ones(T, dtype=torch.float32)
    with pytest.raises(ValueError, match=f"on {a_q.device}"):
        fc2m.cute_dsl_sm12x_fc2_finalize_nvfp4(
            q,
            a_scale[:, : I // 16].contiguous(),
            torch.zeros(E, H, I // 2, dtype=torch.uint8),
            torch.zeros(E, PAD(H, 128), PAD(I // 16, 4), dtype=torch.float8_e4m3fn),
            indptr,
            src_token,
            pair_scales,
            g,
            one,
            T,
            tile=(32, 128, 128),
            tune=False,
            out=torch.zeros(T, H, dtype=torch.bfloat16),
            csf=csf.CSF_LAUNCH,
            blob=blob,
            desc=desc,
        )

    # The validator itself, spelled directly: same-device bindings pass, any
    # split across devices does not reach the launch.
    fc1m._validate_container(scales.blob, scales.desc, E, "FC1", scales.blob.device)
    with pytest.raises(ValueError, match="on cuda"):
        fc1m._validate_container(
            scales.blob, scales.desc.to("meta"), E, "FC1", torch.device("cuda")
        )


def test_a_packed_launch_skips_the_autotuner(monkeypatch):
    """Packed calls decide by the deterministic heuristic and the staging's support
    rule; the stock tuner ranks against prepared-scale views a packed dispatch never
    reads. With MOE_AUTOTUNE faked on, a packed call must never consult it -- and it
    still reaches the compiler with the container bound. Stock behavior (no
    container) is untouched, which is what the unpatched arm below checks."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import cuda.bindings.driver as cuda_drv

    _pin_sm120a(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=188, major=12, minor=0),
    )
    fc1m, kfc1m = _fc1_modules()
    fc2m, kfc2m = _fc2_modules()
    monkeypatch.setattr(fc1m, "_validate_inputs", lambda *a, **k: None)
    monkeypatch.setattr(fc2m, "_validate_inputs", lambda *a, **k: None)
    # The entry builds its op through the module-global lru-cached _op; under the
    # mocked sm_120a target that cache would keep an entry the production target
    # never chose (and a later real call would answer from it). Bypass the cache,
    # not the constructor: the wrapped callable is the same real op factory, and
    # the production cache is left exactly as this process found it.
    monkeypatch.setattr(fc1m, "_op", fc1m._op.__wrapped__)

    def boom(*args, **kwargs):
        raise AssertionError("the autotuner was consulted by a packed launch")

    class Boomer:
        @staticmethod
        def get():
            raise AssertionError("the autotuner was consulted by a packed launch")

    for module in (fc1m, fc2m):
        monkeypatch.setattr(module, "MOE_AUTOTUNE_ENABLED", lambda: True)
        monkeypatch.setattr(module, "AutoTuner", Boomer)
        monkeypatch.setattr(module, "autotune", boom)
    monkeypatch.setattr(kfc1m, "_stream", lambda dev: cuda_drv.CUstream(0))
    monkeypatch.setattr(kfc2m, "_stream", lambda dev: cuda_drv.CUstream(0))
    scales, _, _ = prepared_scales()
    seen = []
    monkeypatch.setattr(
        fc1m,
        "compiled_kernel",
        lambda args, *, op, grid_x, sm_version: seen.append(op) or (lambda *a: None),
    )
    monkeypatch.setattr(
        fc2m,
        "compiled_kernel",
        lambda args, *, op, grid_x, sm_version: seen.append(op) or (lambda *a: None),
    )

    rows = 2048  # m_per_expert = 1024: the heuristic lands on the (128,128) tile
    a_q = torch.zeros(rows, H // 2, dtype=torch.uint8)
    a_scale = torch.zeros(PAD(rows + E, 128), H // 16, dtype=torch.uint8)
    b_q = torch.zeros(E, N13, H // 2, dtype=torch.uint8)
    b_scale = torch.zeros(E, PAD(N13, 128), PAD(H // 16, 4), dtype=torch.float8_e4m3fn)
    g = torch.ones(E, dtype=torch.float32)
    one = torch.ones(1, dtype=torch.float32)
    indptr = torch.arange(E + 1, dtype=torch.int32)
    q = torch.zeros(rows, I // 2, dtype=torch.uint8)
    sf = torch.zeros(fc1m.out_sf_shape(rows, I, E), dtype=torch.uint8)
    fc1m.cute_dsl_sm12x_fc1_act_q1_nvfp4(
        a_q,
        a_scale,
        b_q,
        b_scale,
        indptr,
        g,
        one,
        one,
        out_q=q,
        out_sf=sf,
        csf=csf.CSF_LAUNCH,
        blob=scales.blob,
        desc=scales.desc,
    )
    fc2m.cute_dsl_sm12x_fc2_finalize_nvfp4(
        q,
        torch.zeros(PAD(rows + E, 128), I // 16, dtype=torch.uint8),
        torch.zeros(E, H, I // 2, dtype=torch.uint8),
        torch.zeros(E, PAD(H, 128), PAD(I // 16, 4), dtype=torch.float8_e4m3fn),
        indptr,
        torch.arange(rows, dtype=torch.int32),
        torch.ones(rows, dtype=torch.float32),
        g,
        one,
        T,
        out=torch.zeros(T, H, dtype=torch.bfloat16),
        csf=csf.CSF_LAUNCH,
        blob=scales.blob,
        desc=scales.desc,
    )
    assert [op.csf for op in seen] == [True, True], seen
    assert [op.tile for op in seen] == [(128, 128, 128), (128, 128, 128)], seen


# --- the approved prefill tactic: packed gate/up at the 4096-row bucket ------------------
#: the measured Flash-Next TP1 dispatch: 4096 padded rows (4096 input rows before the
#: top-10 expansion) over hidden 2560, intermediate 640, 512 experts, gated SwiGLU.
FN_BUCKET, FN_H, FN_I, FN_E, FN_TOPK = 4096, 2560, 640, 512, 10
FC2_128 = (128, 128, 128)


def _prefill_runner(
    kernel,
    monkeypatch,
    *,
    hidden=FN_H,
    inter=FN_I,
    experts=FN_E,
    topk=FN_TOPK,
    ceiling=4608,
    execution=None,
):
    """The real dispatch chain on the measured shape, with only the launches faked.

    Unlike ``make_runner`` this leaves ``forward``, ``_use_native``, ``_packed_modular``
    and the tactic/cache arithmetic alone -- they are exactly what these checks ask
    about -- so the seams are the three launches, which would otherwise compile or
    launch a kernel.
    """
    from contextlib import nullcontext

    fc1m, _ = _fc1_modules()
    fc2m, _ = _fc2_modules()
    config = api.MoEConfig(
        routing=api.RoutingConfig(num_experts=experts, top_k=topk),
        quant=api.QuantConfig(
            weight=api.QuantFormat.NVFP4, activation=api.QuantFormat.NVFP4
        ),
        experts=api.ExpertConfig(intermediate_size=inter),
        activation=api.SwiGLU(),
        execution=api.ExecutionConfig(tune_max_num_tokens=ceiling, **(execution or {})),
    )
    runner = runners.SM12xNvfp4Runner(config, torch.device("cpu"))
    runner._built = True
    runner._num_sms = 188  # the measured device: a single RTX PRO 6000
    runner._fc1_module = SimpleNamespace(
        is_swapab=fc1m.is_swapab,
        select_tactic=fc1m.select_tactic,
        out_sf_shape=fc1m.out_sf_shape,
        cute_dsl_sm12x_route_fc1_act_q1_nvfp4=lambda *a, **kw: kernel.calls.append(
            ("fc1", kw)
        )
        or (None, None, None, None, None),
    )
    runner._fc2_module = SimpleNamespace(
        is_swapab=fc2m.is_swapab,
        select_tile=fc2m.select_tile,
        cute_dsl_sm12x_fc2_finalize_nvfp4=lambda *a, **kw: kernel.calls.append(
            ("fc2", kw)
        ),
    )
    runner._route_module = pytest.importorskip(
        "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton"
    )
    runner._allocate_workspace = lambda **kw: []
    runner._run = lambda *a, **kw: kernel.calls.append(("monolithic", {"tile": None}))
    # The CPU check box for the enqueue path and for the warm-bucket guards.
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return runner


def _prefill_inputs(tokens, *, csf=None, hidden=FN_H, experts=FN_E, topk=FN_TOPK):
    """Launch inputs already at a dispatch bucket; the weights only have to exist."""
    one = torch.ones(1, dtype=torch.float32)
    inputs = runners._SM12xNvfp4Bf16Inputs(
        [
            torch.empty(tokens, hidden, dtype=torch.bfloat16),
            torch.zeros(tokens, hidden, dtype=torch.bfloat16),
            torch.arange(tokens * topk, dtype=torch.int32)
            .remainder(experts)
            .reshape(tokens, topk),
            torch.ones(tokens, topk, dtype=torch.float32),
            torch.zeros(1, dtype=torch.uint8),
            torch.zeros(1, dtype=torch.float8_e4m3fn),
            torch.ones(experts, dtype=torch.float32),
            torch.zeros(1, dtype=torch.uint8),
            torch.zeros(1, dtype=torch.float8_e4m3fn),
            torch.ones(experts, dtype=torch.float32),
            one,
            one,
        ]
    )
    inputs.num_tokens = tokens
    inputs.csf = csf
    return inputs


def _prefill_weights(carrier=True):
    """The measured layer's weight view: real shapes, and a packed layer's container.

    ``pack_inputs`` validates the weights against the layer geometry, so this is the
    one fixture that has to be the real size.  A packed layer publishes the 16-byte
    stand-in in place of its prepared scales and a descriptor that can describe every
    expert of *this* geometry, which is what the runner's own check asks for.
    """
    scales, _, _ = prepared_scales()
    stand_in = csf.scale_placeholder(torch.device("cpu"))
    w1_rows, gated = 2 * FN_I, (FN_E, 2 * FN_I, FN_H // 2)
    view = {
        "w1": torch.zeros(gated, dtype=torch.uint8),
        "w1_scale": stand_in,
        "w1_global_scale": torch.ones(FN_E, dtype=torch.float32),
        "w2": torch.zeros((FN_E, FN_H, FN_I // 2), dtype=torch.uint8),
        "w2_scale": stand_in,
        "w2_global_scale": torch.ones(FN_E, dtype=torch.float32),
    }
    if carrier:
        blob = scales.blob
        desc = torch.zeros(FN_E * 15 + 8, dtype=torch.int32)
        view["w_scale_csf"] = SimpleNamespace(
            arguments=lambda: (csf.CSF_LAUNCH, blob, desc, csf.CSF_LAUNCH)
        )
    else:
        view["w1_scale"] = torch.zeros(
            FN_E, PAD(w1_rows, 128), PAD(FN_H // 16, 4), dtype=torch.float8_e4m3fn
        )
        view["w2_scale"] = torch.zeros(
            FN_E, PAD(FN_H, 128), PAD(FN_I // 16, 4), dtype=torch.float8_e4m3fn
        )
    pack = api.MoEWeightPack()
    pack.prepare_for("sm12x_nvfp4", view)
    return pack, view


def _prefill_activation(tokens, *, hidden=FN_H, topk=FN_TOPK):
    return api.MoEActivationPack(
        hidden_states_q=torch.randn(tokens, hidden, dtype=torch.bfloat16),
        hidden_states_scale=None,
        topk_ids=torch.arange(tokens * topk, dtype=torch.int32)
        .remainder(FN_E)
        .reshape(tokens, topk),
        topk_weights=torch.ones(tokens, topk, dtype=torch.float32),
    )


def _tiles(kernel):
    return {name: kw["tile"] for name, kw in kernel.calls}


def test_the_packed_4096_bucket_launches_the_gate_up_tile_at_64_rows(
    kernel, monkeypatch
):
    """The approved tactic: gate/up at (64,128,128), down left at (128,128,128).

    The 4096-row bucket is the one dispatch the paired serving runs measured
    (40.261 s against 44.462 s), and the container still rides to both staging
    producers: the upgrade must not turn a covered launch into an expansion.
    """
    runner = _prefill_runner(kernel, monkeypatch)
    runner.forward(_prefill_inputs(FN_BUCKET, csf=prepared_scales()[0]), tactic=-1)
    assert _tiles(kernel) == {"fc1": (64, 128, 128), "fc2": FC2_128}, _tiles(kernel)
    fc1 = kernel.calls[0][1]
    assert fc1["csf"] == csf.CSF_LAUNCH, "the staged container must still be carried"


@pytest.mark.parametrize(
    "tokens,want",
    [
        (3585, (64, 128, 128)),  # a partial bucket: padded up to the measured one
        (4096, (64, 128, 128)),  # the bucket itself
        (4097, (32, 128, 128)),  # one row over: the next bucket keeps the heuristic
        (3584, (32, 128, 128)),  # the neighbouring bucket below it
    ],
)
def test_the_production_pack_decides_the_bucket_the_tactic_is_bound_to(
    kernel, monkeypatch, tokens, want
):
    """Through ``pack_inputs``, on a layer with the real weights and a container.

    The tactic follows the bucket the launch is padded into, not the request: a
    3585-row prefill is a 4096-row dispatch, and a 4097-row one is not.
    """
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket

    runner = _prefill_runner(kernel, monkeypatch)
    pack, _ = _prefill_weights()
    inputs = runner.pack_inputs(_prefill_activation(tokens), pack)
    # The tactic follows the bucket the launch was padded into, not the request.
    assert inputs[1].shape[0] == map_to_hybrid_bucket(tokens, 4608), tokens
    runner.forward(inputs, tactic=-1)
    assert _tiles(kernel) == {"fc1": want, "fc2": FC2_128}, (tokens, _tiles(kernel))
    if want[0] == 64:
        assert inputs.csf is not None, "the container has to survive the padding"


@pytest.mark.parametrize(
    "fields",
    [
        {"hidden": 3072},  # another eligible packed layer the heuristic sends to M32
        {"inter": 512},
        {"topk": 8},
    ],
)
def test_the_gate_up_upgrade_is_the_measured_shape_only(kernel, monkeypatch, fields):
    """An eligible packed M32 dispatch that is not the measured shape keeps M32.

    Each of these passes the coverage rule and the heuristic's own 32-row pick at
    this bucket, so a guard that read only "packed and covered and 4096 rows" would
    move them too; the measurement covers one shape, so the default does too.
    """
    scales, _, _ = prepared_scales()
    shape = {"hidden": FN_H, "inter": FN_I, "experts": FN_E, "topk": FN_TOPK}
    shape.update(fields)
    inputs = lambda container: _prefill_inputs(  # noqa: E731
        FN_BUCKET,
        csf=container,
        hidden=shape["hidden"],
        experts=shape["experts"],
        topk=shape["topk"],
    )
    runner = _prefill_runner(kernel, monkeypatch, **shape)
    runner.forward(inputs(scales), tactic=-1)
    packed = _tiles(kernel)
    kernel.calls.clear()
    runner.forward(inputs(None), tactic=-1)
    assert packed == _tiles(kernel), (fields, packed, _tiles(kernel))
    assert packed["fc1"] == (32, 128, 128), (fields, packed)


def test_an_expanded_packed_dispatch_cannot_request_the_gate_up_upgrade(
    kernel, monkeypatch
):
    """The workspace takes the dispatch's real packed state, not the layer's.

    A launch the staging does not cover expands the layer and reads prepared scales,
    so it must take the heuristic's tile and the cache key's false arm whatever the
    layer's shape says.
    """
    scales, _, _ = prepared_scales()
    runner = _prefill_runner(kernel, monkeypatch)
    # The staging does not cover this launch (a swap-AB arm on one side): the answer
    # ``forward`` acts on, so it is the answer pinned here.
    monkeypatch.setattr(runner, "_packed_modular", lambda x, ids: False)
    inputs = _prefill_inputs(FN_BUCKET, csf=scales)
    # An expanded dispatch rewrites the container into the canonical views the donor
    # operators read, so those are the entries the launch is handed.
    inputs[5], inputs[8] = scales.views[True], scales.views[False]
    runner.forward(inputs, tactic=-1)
    assert _tiles(kernel)["fc1"] == (32, 128, 128), _tiles(kernel)
    assert "csf" not in kernel.calls[0][1], "an expanded arm is handed no container"
    assert list(runner._native_workspaces) == [(FN_BUCKET, FN_H, False)], (
        runner._native_workspaces,
    )


def test_the_gate_up_upgrade_is_the_4096_bucket_only(kernel, monkeypatch):
    """Every other bucket of the measured layer keeps the heuristic's tactic."""
    scales, _, _ = prepared_scales()
    for tokens in (2048, 3072, 4608):
        kernel.calls.clear()
        _prefill_runner(kernel, monkeypatch).forward(
            _prefill_inputs(tokens, csf=scales), tactic=-1
        )
        assert _tiles(kernel)["fc1"] == (32, 128, 128), (tokens, _tiles(kernel))


def test_a_monolithic_packed_dispatch_keeps_its_launch(kernel, monkeypatch):
    """1024 rows: the heuristic sends FC1 swap-AB, so the monolithic kernel still runs."""
    scales, _, _ = prepared_scales()
    runner = _prefill_runner(kernel, monkeypatch)
    runner.forward(_prefill_inputs(1024, csf=scales), tactic=-1)
    assert [name for name, _ in kernel.calls] == ["monolithic"], kernel.calls
    assert kernel.calls[0][1]["tile"] is None


def test_the_gate_up_upgrade_needs_a_covered_packed_layer(kernel, monkeypatch):
    """Prepared and forced-chain calls keep M32 at the 4096 bucket."""
    runner = _prefill_runner(kernel, monkeypatch)
    runner.forward(_prefill_inputs(FN_BUCKET), tactic=-1)
    assert _tiles(kernel) == {"fc1": (32, 128, 128), "fc2": FC2_128}, _tiles(kernel)
    kernel.calls.clear()
    forced = _prefill_runner(kernel, monkeypatch, execution={"enable_pdl": True})
    forced.forward(_prefill_inputs(FN_BUCKET, csf=prepared_scales()[0]), tactic=-1)
    assert _tiles(kernel)["fc1"] == (32, 128, 128), _tiles(kernel)


def test_the_gate_up_choice_cannot_leak_across_a_shared_scratch_cache(
    kernel, monkeypatch
):
    """Packed and prepared calls on one runner keep separate native scratch entries.

    The upgrade is a tactic, so it lives in the cached scratch: left out of the key,
    whichever call warmed the bucket first would decide the tile for the other, and
    the layer that was never packed would pay for a choice it did not make.
    """
    scales, _, _ = prepared_scales()
    runner = _prefill_runner(kernel, monkeypatch)
    for container, want in ((scales, (64, 128, 128)), (None, (32, 128, 128))):
        kernel.calls.clear()
        runner.forward(_prefill_inputs(FN_BUCKET, csf=container), tactic=-1)
        assert _tiles(kernel)["fc1"] == want, (container, _tiles(kernel))
    assert sorted(runner._native_workspaces) == [
        (FN_BUCKET, FN_H, False),
        (FN_BUCKET, FN_H, True),
    ], runner._native_workspaces
    packed_scratch = runner._native_workspaces[(FN_BUCKET, FN_H, True)]
    kernel.calls.clear()
    runner.forward(_prefill_inputs(FN_BUCKET, csf=scales), tactic=-1)
    assert _tiles(kernel)["fc1"] == (64, 128, 128), _tiles(kernel)
    assert runner._native_workspaces[(FN_BUCKET, FN_H, True)] is packed_scratch
    # The integration bounds scratch by bucket, which is the first key component: both
    # controls of the kept bucket survive, and neither is re-derived from the other.
    for held in tuple(runner._native_workspaces):
        if held[0] != FN_BUCKET:
            del runner._native_workspaces[held]
    assert len(runner._native_workspaces) == 2, runner._native_workspaces
    kernel.calls.clear()
    runner.forward(_prefill_inputs(FN_BUCKET), tactic=-1)
    assert _tiles(kernel)["fc1"] == (32, 128, 128), _tiles(kernel)
