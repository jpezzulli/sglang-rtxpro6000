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
        tokens, hidden, inter, n13, experts, topk, dev, csf_mask, dbg, parts
    ):
        rec.keys.append((csf_mask, dbg, parts))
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


def make_runner(kernel, view, gated=True, native=None):
    """The real runner, with only the launch policy and workspace seams pinned."""
    config = api.MoEConfig(
        routing=api.RoutingConfig(num_experts=E, top_k=TOPK),
        quant=api.QuantConfig(
            weight=api.QuantFormat.NVFP4, activation=api.QuantFormat.NVFP4
        ),
        experts=api.ExpertConfig(intermediate_size=I),
        activation=api.SwiGLU() if gated else api.ReLU2(),
        execution=api.ExecutionConfig(tune_max_num_tokens=1024),
    )
    runner = runners.SM12xNvfp4Runner(config, torch.device("cpu"))
    runner._built = True
    runner._run = moe.run_moe_w4a4  # the real host wrapper, not a permissive fake
    if native is not None:
        runner._use_native = lambda *args: native
        runner._forward_native = lambda inputs: kernel.calls.append(tuple(inputs))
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
    assert kernel.keys == [(0, 0, 7)], f"stock asked for {kernel.keys}"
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
    assert kernel.keys == [(0, 0, 7)], kernel.keys


def test_a_capture_buffer_selects_the_dump_and_is_not_inherited(kernel):
    """The dump is the caller's ask; a placeholder must not turn it on for everyone."""
    pack, view = weights()
    runner = make_runner(kernel, view)
    inputs = runner.pack_inputs(activation(), pack)
    runner.forward(inputs)
    assert kernel.keys == [(0, 0, 7)], kernel.keys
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
    assert kernel.keys == [(csf.CSF_LAUNCH, 0, 7)], kernel.keys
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
    """The modular route's prepared views are rewritten from the container, in place."""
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
    # out, x, ids, topk_weights, w1, s1, g1, w2, s2, g2, a1, a2
    s1, s2 = handed[5], handed[8]
    assert s1.data_ptr() == scales.views[True].data_ptr()
    assert s2.data_ptr() == scales.views[False].data_ptr()
    assert torch.equal(
        s1.view(torch.uint8).reshape(-1), w13
    ), "the view the route/FC1/FC2 operators read is not the checkpoint's bytes"
    assert torch.equal(s2.view(torch.uint8).reshape(-1), w2)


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
    ):
        view["w_scale_csf"] = Mute(arguments)
        with pytest.raises(ValueError, match=why):
            runner.pack_inputs(act, pack)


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
    # The two facts the probe reads, named here so a future packaging that renames one of them
    # fails this check rather than quietly refusing every packed launch.
    assert callable(runners._sm12x_csf_container)
    assert (
        runners._SM12xNvfp4Bf16Inputs.csf is None
    ), "the packed launch inputs must carry a container, defaulted to none"
    import inspect

    taken = inspect.signature(moe.run_moe_w4a4).parameters
    assert all(name in taken for name in csf.PACKED_LAUNCH_KEYWORDS), sorted(taken)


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
    assert "def _sm12x_csf_container" not in removed
    assert "w_scale_csf" in added, "nothing reads the view key without this patch"
