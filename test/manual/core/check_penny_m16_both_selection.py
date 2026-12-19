"""CPU-only checks for the private M8/M16 routed-expert selection.

The trial (``SGLANG_PENNY_M16_BOTH``) lets one Flash-Next packed-NVFP4 TP1 layer run
its eight fixed-W4 target verifications -- C1 through C8 (4, 8, 12, 16, 20, 24, 28,
32 logical rows), each launched at the bucket the pinned FlashInfer rounds it up to
(4, 8, 16, 16, 32, 32, 32, 32) -- on a tested build of the same kernel whose
projections run narrower than the pinned one's 32-row tiles, at whichever tiles that
module itself picks. What is held here is the selection and the routing, nothing
else:

* which dispatch of a qualified layer reaches the tested kernel and which reaches the
  pinned one: all eight eligible (logical, launch) pairs, including the ones that
  share a physical launch bucket (12/16 at 16, 20/24/28/32 at 32), an eligible
  logical count that arrived at some other launch shape (row/bucket mismatch), a
  wrong logical count (C7 or C8 mis-padded, or a wider verify past 32 rows), a
  prefill or draft step and an idle DP rank's fabricated verify (no forward flag), a
  partially packed launch (``csf=24``), a container that carries no verified mask and
  a compile trace;
* that the branch hands the donor's positional order and packed-scale keywords over
  unchanged, since the runner's own binding, proof and workspace lifetime are reused;
* that only the qualified layer gets a branch at all, that the trial module is
  resolved only once a layer qualifies and only on the switch-on path, and that a
  qualified layer missing it says so;
* that the selector module reaches both kernel copies as packaged siblings, so on a
  clean checkout with nothing on ``PYTHONPATH`` and no overlay it resolves through
  the package and picks the M8 FC1 copy only at the four qualified launch buckets
  under the verified fully-packed mask 28, and the M16 base at every other shape or
  mask;
* that the selection is reported once per logical shape and launch kind from host
  state only, in wording that names no tile (the tested module reports its own) and
  never after a launch that raised, and that the forward-scoped flag restores on the
  exception path so no mode state leaks after the forward.

``build()`` needs a real FlashInfer and the model file needs the whole runtime, so
those two are checked at the source: the guarded install in ``build``, no module-level
import of the trial module, and the scope around the model's call to
``super().forward``, including the request count the logical count must match. Kernel
numerics, CUDA-graph capture and replay and throughput are qualified on the device and
are not claimed by this file.

Standalone, not pytest -- the environment is faked (``torch`` and ``sglang`` among
them), so the stubs are built only when this file is run::

    python3 test/manual/core/check_penny_m16_both_selection.py
"""

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
SRT = REPO / "python" / "sglang" / "srt"
RUNNER_SOURCE = SRT / "layers/moe/moe_runner/flashinfer_sm12x_nvfp4.py"
SELECTOR_SOURCE = SRT / "layers/moe/moe_runner/pennyroyal_m16_both.py"
MODEL_SOURCE = SRT / "models/qwen4_exp.py"
TRIAL_MODULE = "sglang.srt.layers.moe.moe_runner.pennyroyal_m16_both"
PACKAGE = "sglang.srt.layers.moe.moe_runner"
KERNEL_SIBLINGS = ("penny_m16_base", "penny_m8_fc1")

#: Kept in step with ``sm12x_csf``, which is stubbed below: 4 down | 8 gate | 16 up.
CSF_PACKED = {"csf": 28, "csf_verified": 28}

GEOMETRY = {
    "num_local_experts": 512,
    "top_k": 10,
    "hidden_size": 2560,
    "intermediate_size": 640,
}
CONFIG = {
    "is_gated": True,
    "activation": "silu",
    "gemm1_clamp_limit": None,
    "swiglu_limit": None,
    "intermediate_size_per_partition": 640,
}


class _Rows:
    """Stand-in for a launch tensor: a row count and nothing else."""

    def __init__(self, rows):
        self.shape = (rows, 2560)

    def __getitem__(self, _index):
        raise AssertionError("the selection read a tensor value, not its shape")


class _Logger:
    def __init__(self):
        self.lines = []

    def info(self, message, *args):
        self.lines.append(message % args)


#: The donor's positional order after ``hidden_states``.
TAIL = tuple(
    [_Rows(4), _Rows(4)]
    + ["w1", "s1", "g1", "w2", "s2", "g2", "a1", "a2", "out", "workspace"]
)


#: What the outer line may not claim: the tile widths are the tested module's own
#: report, and the switch name before the colon is not one of them.
TACTIC_WORDS = ("M8", "M16", "M32", "gate", "down", "four-byte")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


class _Trial:
    """The runner module loaded against stubs, plus the launch it can be given.

    The real ``sglang.srt`` imports pull in most of the runtime (orjson, pybase64,
    triton, ...) for what these checks need. The two Penny modules that carry no
    import-time dependency -- the switch declaration and the forward flags -- are
    loaded by path so they are the real thing; the rest are named slots. ``torch`` is
    a stand-in, so the capture and compile flags are variables and no kernel runs.
    """

    def __init__(self):
        import dataclasses

        for package in ("sglang", "sglang.srt"):
            _stub(package)
        _load("sglang.srt.environ", SRT / "environ.py")
        runtime = _load("sglang.srt.runtime_context", SRT / "runtime_context.py")
        _stub("sglang.srt.distributed", get_tp_group=lambda: None)
        _stub("sglang.srt.distributed.device_communicators")
        _stub(
            "sglang.srt.distributed.device_communicators.pynccl_allocator",
            use_symmetric_memory=lambda *a, **k: None,
        )
        _stub("sglang.srt.layers")
        _stub("sglang.srt.layers.dp_attention", is_allocation_symmetric=lambda: False)
        _stub("sglang.srt.layers.moe")
        _stub("sglang.srt.layers.moe.moe_runner")
        _stub(
            "sglang.srt.layers.moe.moe_runner.base",
            MoeQuantInfo=type("MoeQuantInfo", (), {}),
            MoeRunnerConfig=dataclasses.make_dataclass("MoeRunnerConfig", CONFIG),
            register_fused_func=lambda *a, **k: (lambda fn: fn),
        )
        _stub(
            "sglang.srt.layers.moe.moe_runner.sm12x_csf",
            CSF_LAUNCH=28,
            ScaleGeometry=type("ScaleGeometry", (), {}),
            Sm12xCompressedScales=type("Sm12xCompressedScales", (), {}),
        )
        self.capturing, self.compiling = [False], [False]
        _stub("sglang.srt.utils", is_flashinfer_available=lambda: False)
        _stub(
            "torch",
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: self.capturing[0]),
            compiler=SimpleNamespace(is_compiling=lambda: self.compiling[0]),
        )
        self.sm12x = _load(
            "sglang.srt.layers.moe.moe_runner.flashinfer_sm12x_nvfp4", RUNNER_SOURCE
        )
        self.flags = runtime.get_forward()

    def layer(self, kernel_present=True, **trial):
        """Install the branch on one layer's runner; return it and what it recorded.

        ``trial`` overrides the qualified geometry or the runner config, so a check
        names the one thing about its layer that is not the qualified one.
        """
        sys.modules.pop(TRIAL_MODULE, None)
        self.sm12x._M16_BOTH_KERNEL = None
        self.sm12x._M16_BOTH_REPORTED.clear()
        records = []
        if kernel_present:

            def run_moe_w4a4(*args, **kwargs):
                records.append((args, kwargs))
                return "kernel"

            sys.modules[TRIAL_MODULE] = SimpleNamespace(run_moe_w4a4=run_moe_w4a4)
        geometry = {**GEOMETRY, **{k: v for k, v in trial.items() if k in GEOMETRY}}
        config = {**CONFIG, **{k: v for k, v in trial.items() if k in CONFIG}}

        def incumbent(*args, **kwargs):
            records.append(("incumbent", args, kwargs))
            return "incumbent"

        runner = SimpleNamespace(incumbent=incumbent)
        runner._run = incumbent
        self.sm12x._install_m16_both(runner, SimpleNamespace(**config), **geometry)
        return runner, records

    def launch(self, runner, rows=4, flag=4, csf=CSF_PACKED, traced=False):
        """One MoE forward of ``rows`` launch rows, in or out of the trial scope.

        ``flag`` is what the model carries: a logical verify row count, or False for
        every forward the trial was not qualified for.
        """
        self.compiling[0] = traced
        try:
            with self.flags.scoped(penny_m16_both=flag):
                return runner._run(_Rows(rows), *TAIL, **csf)
        finally:
            self.compiling[0] = False

    def verify(self, runner, logical, **csf):
        """One forward of the pair ``logical`` was qualified for, at its bucket."""
        return self.launch(
            runner,
            rows=self.sm12x.M16_BOTH_LAUNCH_BY_LOGICAL[logical],
            flag=logical,
            csf=dict(CSF_PACKED, **csf),
        )


def check_both_eligible_pairs_take_the_tested_kernel_once_and_unchanged(trial):
    for logical, launch_rows in {
        4: 4,
        8: 8,
        12: 16,
        16: 16,
        20: 32,
        24: 32,
        28: 32,
        32: 32,
    }.items():
        runner, records = trial.layer()
        assert trial.verify(runner, logical) == "kernel", logical
        assert len(records) == 1
        args, kwargs = records[0]
        # The donor's padded launch shape, the same positional order, the same
        # packed-scale keywords: no extra copies or swaps, and nothing per replay.
        assert args[0].shape == (launch_rows, 2560), logical
        assert args[1:] == TAIL and kwargs == CSF_PACKED, logical


def check_other_dispatches_keep_the_pinned_kernel(trial):
    for label, case in {
        # The launch landed on a qualified bucket but the forward was not one of the
        # eight verifications: a 3- or 22-row verify the donor padded to 4 or 32, a
        # prefill (including one whose tail hits 4, 16 or 32), a draft step, or an
        # idle DP rank's fabricated verify. The flag is what the model sets for a
        # real verification of the qualified width, so these reach the incumbent.
        "padded-or-unflagged": {"rows": 4, "flag": False},
        "padded-22-to-32": {"rows": 32, "flag": False},
        # Row/bucket mismatch: the logical count qualified but the launch arrived at
        # some other shape, so this is not the pair the kernel was tested at -- and
        # the pairs sharing a bucket (12/16 at 16, 20/24/28/32 at 32) hold each
        # other's shape out too.
        "logical-24-at-bucket-24": {"rows": 24, "flag": 24},
        "logical-24-at-bucket-4": {"rows": 4, "flag": 24},
        "logical-4-at-bucket-32": {"rows": 32, "flag": 4},
        "logical-12-at-bucket-12": {"rows": 12, "flag": 12},
        "logical-16-at-bucket-8": {"rows": 8, "flag": 16},
        "logical-20-at-bucket-16": {"rows": 16, "flag": 20},
        "logical-28-at-bucket-28": {"rows": 28, "flag": 28},
        "logical-32-at-bucket-16": {"rows": 16, "flag": 32},
        # A width no qualified pair names, even at a launch shape one of them uses:
        # the 29-row verify padded up to C8's bucket, or a verify wider than the
        # fixed W4 target's 32 rows.
        "logical-29-at-bucket-32": {"rows": 32, "flag": 29},
        "logical-36-at-bucket-32": {"rows": 32, "flag": 36},
        "logical-22-at-bucket-32": {"rows": 32, "flag": 22},
        "logical-True": {"rows": 4, "flag": True},
        # Only the fully packed, verified container is the qualified launch: 24 stages
        # the tile-ordered gate/up halves alone, and a mask with no proof behind it
        # may still be reading the prepared slab this launch does not hold.
        "partial-container": {"csf": {"csf": 24, "csf_verified": 24}},
        "unverified-container": {"csf": {"csf": 28, "csf_verified": 0}},
        "uncompressed-container": {"csf": {}},
        # Under a compile trace the flag is not read at all, so the traced region
        # holds the pinned kernel and never reaches for per-forward state.
        "compiled-segment": {"traced": True},
    }.items():
        runner, records = trial.layer()
        case = {"rows": 4, "flag": 4, "csf": CSF_PACKED, "traced": False, **case}
        assert trial.launch(runner, **case) == "incumbent", label
        assert not [r for r in records if r[0] != "incumbent"], label


def check_only_the_qualified_layer_gets_a_branch(trial):
    for label, overrides in {
        "hidden-size": {"hidden_size": 5120},
        # A MoE-TP shard splits the gate/up rows, so a partition narrower than the
        # layer's own intermediate size is not the unsharded TP1 layer.
        "moe-tp-shard": {"intermediate_size_per_partition": 320},
        "ungated": {"is_gated": False, "activation": "relu2"},
        "clamped-swiglu": {"swiglu_limit": 7.0},
        "expert-count": {"num_local_experts": 256},
    }.items():
        # No trial module anywhere in this launch: an ineligible layer is untouched
        # by the switch all the same, and only the qualified one asks for the module.
        runner, records = trial.layer(kernel_present=False, **overrides)
        assert runner._run is runner.incumbent, label
        assert trial.verify(runner, 4) == "incumbent", label
        assert [r[0] for r in records] == ["incumbent"], label
    trial.layer(
        kernel_present=False, intermediate_size=320, intermediate_size_per_partition=320
    )


def check_qualified_layer_without_the_module_fails_clearly(trial):
    try:
        trial.layer(kernel_present=False)
    except RuntimeError as error:
        message = str(error)
    else:
        raise AssertionError("a missing trial module was not refused")
    assert "SGLANG_PENNY_M16_BOTH" in message and "not importable" in message
    assert "PYTHONPATH" not in message, "the failure tells you to fix up a search path"
    source = RUNNER_SOURCE.read_text()
    tree = ast.parse(source)
    imported = {
        (alias.name if isinstance(node, ast.Import) else node.module)
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert TRIAL_MODULE not in imported, "the trial module is imported at module level"
    # The eight qualified pairs, and nothing else: C1 and C2 one-to-one, C3 and C4
    # at 16, C5 through C8 only at 32.
    assert trial.sm12x.M16_BOTH_LAUNCH_BY_LOGICAL == {
        4: 4,
        8: 8,
        12: 16,
        16: 16,
        20: 32,
        24: 32,
        28: 32,
        32: 32,
    }
    # The only reader of the switch is the guarded install in build(), and it is
    # declared off: an unset launch never imports the module or changes the kernel.
    assert (
        "if envs.SGLANG_PENNY_M16_BOTH.get():\n            _install_m16_both(" in source
    )
    assert "SGLANG_PENNY_M16_BOTH = EnvBool(False)" in (SRT / "environ.py").read_text()


def check_selector_resolves_its_kernels_as_packaged_siblings(trial):
    """The selector reaches both kernels through the package, with no overlay.

    The two kernel stubs are bound only under their packaged dotted names -- no
    ``sys.path`` entry, no bare top-level modules -- so a PYTHONPATH-style
    ``import penny_m8_fc1`` would raise here while a package-relative sibling
    import resolves. The stubs stand in for the kernel files (which import CUDA
    libraries at module level); what is under test is the selector's own import
    and its M8/M16 dispatch table.
    """
    imports = [
        node
        for node in ast.parse(SELECTOR_SOURCE.read_text()).body
        if isinstance(node, ast.ImportFrom)
        and {alias.name for alias in node.names} & set(KERNEL_SIBLINGS)
    ]
    assert (
        len(imports) == 1 and imports[0].level == 1
    ), "the selector does not import its kernels as packaged siblings"
    pkg = sys.modules[PACKAGE]
    dotted = tuple(f"{PACKAGE}.{leaf}" for leaf in KERNEL_SIBLINGS)
    originals = {name: sys.modules.get(name) for name in (TRIAL_MODULE, *dotted)}
    for name, leaf in zip(dotted, KERNEL_SIBLINGS):
        sys.modules[name] = SimpleNamespace(
            __name__=name, run_moe_w4a4=lambda *_a, _n=leaf, **_k: _n
        )
    sys.modules.pop(TRIAL_MODULE, None)
    try:
        selector = _load(TRIAL_MODULE, SELECTOR_SOURCE)
        for rows, csf, picked in (
            (4, CSF_PACKED, "penny_m8_fc1"),
            (8, CSF_PACKED, "penny_m8_fc1"),
            (16, CSF_PACKED, "penny_m8_fc1"),
            (32, CSF_PACKED, "penny_m8_fc1"),
            (4, {}, "penny_m16_base"),
            (16, {"csf": 24, "csf_verified": 24}, "penny_m16_base"),
            (12, CSF_PACKED, "penny_m16_base"),
            (60, CSF_PACKED, "penny_m16_base"),
        ):
            assert selector.run_moe_w4a4(_Rows(rows), **csf) == picked, (rows, csf)
        for leaf in KERNEL_SIBLINGS:
            assert leaf not in sys.modules, f"{leaf} resolved as a top-level module"
    finally:
        for name in dotted:
            if hasattr(pkg, name.rpartition(".")[2]):
                delattr(pkg, name.rpartition(".")[2])
            if originals[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = originals[name]
        if originals[TRIAL_MODULE] is None:
            sys.modules.pop(TRIAL_MODULE, None)
        else:
            sys.modules[TRIAL_MODULE] = originals[TRIAL_MODULE]


def check_selection_is_reported_once_per_logical_shape_and_launch_kind(trial):
    logger = _Logger()
    original, trial.sm12x.logger = trial.sm12x.logger, logger
    expected = {4: 4, 8: 8, 12: 16, 16: 16, 20: 32, 24: 32, 28: 32, 32: 32}
    try:
        runner, records = trial.layer()
        for capture in (False, True, False):
            trial.capturing[0] = capture
            for logical in expected:
                assert trial.verify(runner, logical) == "kernel"
            # Each logical count of the same kinds is its own evidence, the pairs
            # sharing a launch bucket included: one line per logical shape per
            # kind, not one line per pair per shape.
        assert len(records) == 24
        assert len(logger.lines) == 16, logger.lines
        assert sum("eager" in line for line in logger.lines) == 8
        assert sum("graph-captured" in line for line in logger.lines) == 8
        for logical, launch_rows in expected.items():
            lines = [line for line in logger.lines if f"layer's {logical}-row" in line]
            assert len(lines) == 2, (logical, logger.lines)
            assert all(
                f"launch shape {launch_rows}" in line
                and "mask 28" in line
                and not any(word in line.partition(": ")[2] for word in TACTIC_WORDS)
                for line in lines
            ), logical
    finally:
        trial.capturing[0] = False
        trial.sm12x.logger = original


def check_a_failed_launch_is_not_reported_as_ran(trial):
    """Nothing was tested, so nothing is claimed, and the pair stays unreported."""

    def tested(*args, **kwargs):
        raise RuntimeError("the tested kernel died mid-launch")

    logger = _Logger()
    original, trial.sm12x.logger = trial.sm12x.logger, logger
    resolver, trial.sm12x._m16_both_kernel = (
        trial.sm12x._m16_both_kernel,
        lambda: tested,
    )
    try:
        runner, records = trial.layer()
        try:
            trial.verify(runner, 28)
        except RuntimeError:
            pass
        else:
            raise AssertionError("the branch swallowed the tested kernel's failure")
        assert records == [] and logger.lines == [], (records, logger.lines)
        # The failed launch claimed no success and marked nothing reported: the next
        # one of that pair is still the first line said about it.
        trial.sm12x._m16_both_kernel = resolver
        runner, records = trial.layer()
        assert trial.verify(runner, 28) == "kernel"
        assert len(logger.lines) == 1, logger.lines
    finally:
        trial.sm12x._m16_both_kernel = resolver
        trial.sm12x.logger = original


def check_forward_scope_restores_on_the_exception_path(trial):
    flags = trial.flags
    assert flags.penny_m16_both is False
    try:
        with flags.scoped(penny_m16_both=24):
            assert flags.penny_m16_both == 24
            raise ValueError("a layer raised mid-forward")
    except ValueError:
        pass
    assert flags.penny_m16_both is False
    with flags.scoped(penny_m16_both=24):
        with flags.scoped(penny_m16_both=False):
            assert flags.penny_m16_both is False
        assert flags.penny_m16_both == 24
    assert flags.penny_m16_both is False
    # And a launch leaves it alone: the selection reads the scope, it does not write.
    runner, _ = trial.layer()
    with flags.scoped(penny_m16_both=4):
        assert trial.verify(runner, 4) == "kernel"
        assert flags.penny_m16_both == 4
    assert flags.penny_m16_both is False


def check_model_scopes_the_flag_around_the_decoder_forward(trial):
    source = MODEL_SOURCE.read_text()
    tree = ast.parse(source)
    model = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Qwen4ExpVLModel"
    )
    forward = next(
        node
        for node in model.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    scoped = [
        node
        for node in ast.walk(forward)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and item.context_expr.func.attr == "scoped"
            and any(k.arg == "penny_m16_both" for k in item.context_expr.keywords)
            for item in node.items
        )
    ]
    assert len(scoped) == 1, "the trial flag is not scoped exactly once"
    decoder_call = [
        node
        for node in ast.walk(scoped[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "forward"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "super"
    ]
    assert len(decoder_call) == 1, "the scope does not wrap the call to super().forward"
    body = ast.get_source_segment(source, forward)
    assert "SGLANG_PENNY_M16_BOTH" in body and "is_target_verify" in body
    # The logical count is read here, before the donor pads the batch, and only with
    # the request count it came from (C1 one request, C8 eight, four draft rows each),
    # so a padded or wider verify never sets the flag and is never a qualified launch.
    assert "input_ids.shape[0] in M16_BOTH_LAUNCH_BY_LOGICAL" in body
    assert "forward_batch.batch_size == input_ids.shape[0] // 4" in body
    # The pair table is the runner's own, reached only from the switch-on branch, and
    # the model never pulls the MoE runner in at module level.
    assert "from sglang.srt.layers.moe.moe_runner.flashinfer_sm12x_nvfp4 import" in body

    def module_names(node):
        if isinstance(node, ast.ImportFrom):
            return [node.module or ""]
        return [alias.name for alias in node.names]

    assert not any(
        name.startswith("sglang.srt.layers.moe.moe_runner")
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for name in module_names(node)
    ), "the model imports the MoE runner at module level"


def main():
    trial = _Trial()
    checks = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("check_") and callable(value)
    ]
    for check in checks:
        check(trial)
        print(f"ok  {check.__name__}")
    print(f"{len(checks)} checks passed")


if __name__ == "__main__":
    main()
