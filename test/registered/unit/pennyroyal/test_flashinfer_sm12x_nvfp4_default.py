"""CPU-only checks for the SM120 NVFP4 MoE backend integration.

Penny Royal 3.2 is Flash-Next only and the private QFN recipe selects this backend
by name, so there is no automatic-selection matrix to test. What is held here, and
nowhere else in the suite:

* the *launch*: the recipe names the SM12x kernel, an explicit
  ``--moe-runner-backend flashinfer_cutlass`` still reaches the patched CUTLASS
  control on the same version, the generic ``auto`` resolution is byte-for-byte the
  behaviour the base had, and the NEXTN draft stays on the incumbent kernel;
* the *kernel contract*: the dtype, topology and alignment rules the backend
  publishes, which are what an unsupported combination fails on;
* the *weight contract*: that the [Up, Gate] -> [Gate, Up] swap and the swizzled
  scale layout are what the pinned FlashInfer helper actually does, that publishing
  keeps the resident parameter as the only copy of the experts, and that raw expert
  writes are refused before they mutate that storage;
* the *scratch lifetime*: the two donor workspace caches, the bucket ceiling and the
  capture-pinned entries;
* the *dependency and source carry*: one FlashInfer identity across pin, baseline
  and mailboxes, with the mailboxes patching exactly the files claimed.

Nothing here runs a kernel, captures a CUDA graph or builds a wheel: the geometry
gate is host arithmetic against the donor's published rules, and the view contract
is checked by calling the donor's CPU-safe preparation helper. GPU numerics, graph
replay and throughput are qualified on the target device and are not claimed by this
file.
"""

import importlib
import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
MANIFEST = REPO / "scripts" / "pennyroyal" / "flashinfer" / "accepted-sources.json"
BASELINE = REPO / "docker" / "pennyroyal" / "native-baseline.json"
PYPROJECT = REPO / "python" / "pyproject.toml"

RUNTIME_IMPORT_ERROR = None
try:
    from sglang.srt.arg_groups import overrides
    from sglang.srt.layers.moe.moe_runner import flashinfer_sm12x_nvfp4 as sm12x
    from sglang.srt.layers.moe.moe_runner import sm12x_csf as csf
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )
except Exception as error:  # pragma: no cover - an incomplete dev environment
    overrides = sm12x = csf = MoeRunnerBackend = None
    ModelOptNvFp4FusedMoEMethod = None
    RUNTIME_IMPORT_ERROR = error

needs_runtime = pytest.mark.skipif(
    overrides is None, reason=f"sglang.srt is not importable: {RUNTIME_IMPORT_ERROR}"
)

#: Short name for the packed selector below, so a check reads as one question: does the
#: Penny name behave like the kernel it is, and differ only in the scale format.
csf_id = "flashinfer_sm12x_nvfp4_penny"
prepared_id = "flashinfer_sm12x_nvfp4"


def view(**fields):
    """The mid-resolution arguments the MoE backend chain reads."""
    base = {
        "quantization": "modelopt_fp4",
        "moe_runner_backend": "auto",
        "tp_size": 1,
        "ep_size": 1,
        "moe_a2a_backend": "none",
        "dtype": "auto",
        "enable_pdmux": False,
        "cpu_offload_gb": 0,
        "offload_group_size": -1,
    }
    base.update(fields)
    return SimpleNamespace(**base)


def resolved(monkeypatch, sm120, **fields):
    """What the generic auto chain resolves to, with the platform forced."""
    monkeypatch.setattr(overrides, "is_sm120_supported", lambda: sm120)
    result = overrides._moe_runner_backend_quant_constraints(view(**fields))
    return result.get("moe_runner_backend", fields.get("moe_runner_backend", "auto"))


def geometry(**fields):
    """A predicate call: the plain one- or two-rank launch, EP1, standard dispatch.

    ``tp_size`` travels with ``moe_tp_size`` because the latter is derived from full
    TP divided by EP and MoE-DP: the two-rank shard is only what it sounds like on
    the plain two-GPU tensor-parallel launch, with attention DP and CP out.
    """
    base = dict(
        compute_dtype="auto",
        concurrent_streams=False,
        generic_module_offload=False,
        tp_size=1,
        attention_data_parallel=False,
        context_parallel=False,
        pipeline_parallel=False,
        moe_tp_size=1,
        moe_ep_size=1,
        a2a_backend="none",
        is_gated=True,
        activation="silu",
        hidden_size=2560,
        intermediate_size=640,
        gemm1_alpha=None,
    )
    base.update(fields)
    return base


def test_the_runtime_modules_are_importable():
    """A selection test that skipped is a broken build, not a pass."""
    assert overrides is not None, RUNTIME_IMPORT_ERROR
    assert sm12x is not None and MoeRunnerBackend is not None
    assert sm12x.BACKEND_KEY == "sm12x_nvfp4"


def test_the_qfn_recipe_selects_the_backend_without_widening_the_interface():
    """3.2 is Flash-Next only, so the recipe names the kernel and stays closed.

    Static by design: the launch line is the mechanism, and the recipe must not
    grow an argument interface of its own.  Extra invocation arguments would be
    applied after this script had already derived its NIXL FILE namespace, chunk
    size and device list from the original values, so the same-version CUTLASS
    control selects the runner through PENNY_MOE_RUNNER_BACKEND, which the shared
    helper honors over any topology default.  (The recipe hands that line to its
    launcher in place of an external SGLang wrapper: one interpreter counts the
    GPUs, derives the namespace and serves.)
    """
    recipes = REPO / "configs" / "pennyroyal"
    qfn = (recipes / "serve-flash-next-frspec.sh").read_text()
    # Both recipe variants use the shared FR-Spec topology policy. The policy
    # defaults the packed scales on TP1 and keeps the operator's explicit name.
    assert '--moe-runner-backend "$PENNY_MOE_RUNNER_BACKEND"' in qfn, qfn
    assert (
        'pennyroyal_frspec_moe_runner "$TP_SIZE" frspec' in qfn
    ), "the recipe must select the runner through the shared helper"
    selector = (recipes / "qfn-execution.sh").read_text()
    assert "${requested:-flashinfer_sm12x_nvfp4_penny}" in selector
    assert "flashinfer_sm12x_nvfp4" in selector and "flashinfer_cutlass" in selector
    assert 'launch_args+=("$@")' not in qfn, "$@ was added to the launcher interface"
    assert (
        'exec "$PYTHON" "$FRSPEC_LAUNCHER" "${LAUNCHER_ARGS[@]}" -- "${launch_args[@]}"'
        in qfn
    ), "the launch line must still reach the server through one interpreter"
    assert (
        "--moe-runner-backend" not in (recipes / "serve-flash-next.sh").read_text()
    ), "the accepted Fast Startup launcher is untouched by this change"


@needs_runtime
def test_generic_auto_resolution_is_left_alone(monkeypatch):
    """Where auto still resolves on SM120 is the base's answer, not this patch's."""
    assert resolved(monkeypatch, True) == "flashinfer_cutlass"
    assert resolved(monkeypatch, False) == "auto"
    assert (
        resolved(monkeypatch, True, quantization="mxfp4") == "auto"
    ), "the rule is keyed to the ModelOpt NVFP4 representation"
    for named in ("flashinfer_sm12x_nvfp4", "flashinfer_sm12x_nvfp4_penny"):
        assert (
            resolved(monkeypatch, True, moe_runner_backend=named) == named
        ), "an explicit selector survives resolution untouched"


@needs_runtime
def test_the_two_selector_ids_mean_one_representation_each():
    """Parsed and effective IDs, and the one site the family splits on.

    ``flashinfer_sm12x_nvfp4`` is the prepared scale format and
    ``flashinfer_sm12x_nvfp4_penny`` is the packed one: both parse, both are
    admitted by ``--moe-runner-backend``, both report the SM12x kernel family, and
    only the second reports the Penny selector.  The packing gate is the whole
    difference, so a call site that asked the family predicate before would not
    have to change, and one that asks the Penny predicate cannot pack a prepared
    launch by accident.
    """
    from sglang.srt.server_args import MOE_RUNNER_BACKEND_CHOICES

    assert MoeRunnerBackend.FLASHINFER_SM12X_NVFP4.value == "flashinfer_sm12x_nvfp4"
    assert MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY.value == (
        "flashinfer_sm12x_nvfp4_penny"
    )
    for name in (MoeRunnerBackend.FLASHINFER_SM12X_NVFP4.value, csf_id):
        assert name in MOE_RUNNER_BACKEND_CHOICES, name
        backend = MoeRunnerBackend(name)
        assert backend.is_flashinfer_sm12x_nvfp4(), name
        assert backend.is_flashinfer_sm12x_nvfp4_penny() == (name == csf_id), name
        # The gate ModelOpt asks, on the id the launch carries, and the strings the
        # startup refusals and the launcher's migration message name.
        assert backend.is_flashinfer_sm12x_nvfp4_penny() == (name == csf_id), name
        assert csf.PACKED_SCALE_SELECTOR == csf_id
        assert csf.PREPARED_SCALE_SELECTOR == prepared_id
    for name in ("flashinfer_cutlass", "flashinfer_trtllm", "triton"):
        assert not MoeRunnerBackend(name).is_flashinfer_sm12x_nvfp4()
        assert not MoeRunnerBackend(name).is_flashinfer_sm12x_nvfp4_penny()


@needs_runtime
def test_the_penny_selector_dispatches_the_one_fused_implementation():
    """One runner, one fused func, registered under both names.

    The pool is keyed on the selector string, so a second registration of the same
    function is what "shares the existing runner and kernel implementation" means
    here: the two MoeRunner objects must reach the identical callable, and neither
    may need a runner core (the kernel quantizes and finalizes by itself).
    """
    from sglang.srt.layers.moe.moe_runner.base import FusedOpPool, MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner

    prepared = MoeRunner(
        MoeRunnerBackend.FLASHINFER_SM12X_NVFP4,
        MoeRunnerConfig(activation="silu", is_gated=True),
    )
    penny = MoeRunner(
        MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY,
        MoeRunnerConfig(activation="silu", is_gated=True),
    )
    assert prepared.runner_core is None and penny.runner_core is None
    assert prepared.fused_func is not None
    assert (
        penny.fused_func
        is prepared.fused_func
        is (sm12x.fused_experts_none_to_flashinfer_sm12x_nvfp4)
    )
    assert FusedOpPool.get_fused_func("none", csf_id) is prepared.fused_func
    # The compiled format keeps the donor's own key, distinct from the public
    # selector: the CuTe cache identity and the weight-view key do not fork just
    # because an operator asked for the packed representation.
    assert sm12x.BACKEND_KEY == "sm12x_nvfp4"


@needs_runtime
def test_the_mxfp8_rule_overrides_the_family_as_it_always_did(monkeypatch):
    """The rename added no quantization matrix, so an unservable name keeps its warning.

    This pass has always resolved a backend it cannot serve into its own default behind a
    warning, and both names of ours are treated like every other name in that rule. The
    packed selector's requirements -- a ModelOpt NVFP4 checkpoint, one device, a scratch no
    second holder is waiting for -- are refused by the launcher and by the loader preflight,
    which are the places that know the topology and have the checkpoint in hand, and a
    target that reached those with an unservable quantization is refused there by name.
    """
    for name in (
        csf.PACKED_SCALE_SELECTOR,
        csf.PREPARED_SCALE_SELECTOR,
        "flashinfer_mxfp4",
        "triton",
    ):
        assert (
            resolved(
                monkeypatch,
                sm120=False,
                quantization="mxfp8",
                moe_runner_backend=name,
            )
            == "flashinfer_trtllm"
        ), name
    assert (
        resolved(monkeypatch, sm120=False, quantization="mxfp8") == "flashinfer_trtllm"
    )


@needs_runtime
@pytest.mark.parametrize(
    "arguments, refusal",
    [
        pytest.param(["--moe-runner-backend", csf_id], None, id="packed, TP1"),
        pytest.param(
            ["--speculative-moe-runner-backend", "cutlass"], None, id="draft, cutlass"
        ),
        pytest.param(
            ["--speculative-moe-runner-backend", prepared_id],
            None,
            id="draft, the family's other name",
        ),
        pytest.param([], None, id="nothing named"),
        pytest.param(
            ["--moe-runner-backend", prepared_id, "--tp-size", "2"],
            None,
            id="prepared above one device stays the route it was",
        ),
        # A packed target above one device survives argument resolution -- the topology
        # answer is the launcher's, and the loader preflight's with the device count in
        # hand -- and keeps its name into both, rather than being rewritten here.
        pytest.param(
            ["--moe-runner-backend", csf_id, "--tp-size", "2"],
            None,
            id="packed above one device is refused by the loader, not by argparse",
        ),
        pytest.param(
            ["--speculative-moe-runner-backend", csf_id],
            "draft",
            id="a draft asked to pack",
        ),
    ],
)
def test_the_launch_refuses_a_scale_selection_it_cannot_carries(arguments, refusal):
    """The normal entry path takes the names and refuses the one request made of it.

    argparse and ``ServerArgs`` are the same choice list, so a launch typed at a shell and a
    launch assembled in Python reach the runner with the same string. What resolution itself
    refuses is a draft asked to pack: packing is the target model's selection, and a draft
    with that name would find no packed weights and fall through to another runner without
    ever being asked. The rest of the request's rules belong to the launcher (topology,
    before a server exists) and to the loader preflight (the checkpoint and the topology this
    model has), which is where the prepared name keeps the topologies it has and auto is
    still resolved by the platform rules exactly as they were.
    """
    from sglang.srt.server_args import (
        MOE_RUNNER_BACKEND_CHOICES,
        ServerArgs,
        prepare_server_args,
    )

    assert (
        csf_id in MOE_RUNNER_BACKEND_CHOICES
    ), "a first-class backend, not a hidden one"
    parser = __import__("argparse").ArgumentParser()
    ServerArgs.add_cli_args(parser)
    # The CLI accepts the name for both arguments: the refusal is the one resolution guard,
    # so a launch assembled from kwargs and one typed at a shell are answered together.
    parser.parse_args(["--model-path", "m", "--speculative-moe-runner-backend", csf_id])

    def resolve():
        args = prepare_server_args(["--model-path", "dummy", *arguments])
        args.resolve_once()
        return args

    if refusal is None:
        args = resolve()
        # Each argument keeps the name it was given, and the two are separate selections:
        # a runner named for the draft says nothing about the target's. A launch that named
        # neither is left to the platform rules exactly as they were -- the draft's own
        # default is resolved where the draft is built, not here.
        for flag, resolved_value, unset in (
            ("--moe-runner-backend", args.moe_runner_backend, "auto"),
            (
                "--speculative-moe-runner-backend",
                args.speculative_moe_runner_backend,
                None,
            ),
        ):
            expected = (
                arguments[arguments.index(flag) + 1] if flag in arguments else unset
            )
            assert resolved_value == expected, flag
    else:
        with pytest.raises(ValueError, match=re.escape(refusal)):
            resolve()


@needs_runtime
def test_the_penny_target_keeps_the_unquantized_draft_on_cutlass():
    """The maintained target/draft split is the family's, not one selector's."""

    def default(target, spec=None):
        return overrides._speculative_moe_runner_default(
            SimpleNamespace(
                moe_runner_backend=target, speculative_moe_runner_backend=spec
            )
        )

    assert default(csf.PACKED_SCALE_SELECTOR) == {
        "speculative_moe_runner_backend": "flashinfer_cutlass"
    }
    assert default(csf.PACKED_SCALE_SELECTOR, "triton") == {}
    assert default(csf.PREPARED_SCALE_SELECTOR) == {
        "speculative_moe_runner_backend": "flashinfer_cutlass"
    }
    assert default("flashinfer_trtllm") == {
        "speculative_moe_runner_backend": "flashinfer_trtllm"
    }


@needs_runtime
def test_the_new_backend_is_a_first_choice_selection_by_name():
    assert MoeRunnerBackend.FLASHINFER_SM12X_NVFP4.value == "flashinfer_sm12x_nvfp4"
    assert MoeRunnerBackend("flashinfer_sm12x_nvfp4").is_flashinfer_sm12x_nvfp4()
    for name in ("flashinfer_cutlass", "flashinfer_trtllm", "triton"):
        assert not MoeRunnerBackend(name).is_flashinfer_sm12x_nvfp4()


@needs_runtime
@pytest.mark.parametrize(
    "fields, needle",
    [
        ({"compute_dtype": "float16"}, "BF16"),
        ({"compute_dtype": "float32"}, "BF16"),
        ({"concurrent_streams": True}, "pdmux"),
        ({"generic_module_offload": True}, "--cpu-offload-gb"),
        ({"moe_tp_size": 3}, "moe_tp_size"),
        ({"moe_tp_size": 4}, "moe_tp_size"),
        ({"moe_ep_size": 4}, "moe_ep_size"),
        ({"a2a_backend": "deepep"}, "moe_a2a_backend"),
        ({"activation": "gelu"}, "activation"),
        ({"is_gated": False}, "activation"),
        (
            {"is_gated": False, "activation": "relu2", "intermediate_size": 224},
            "multiple of 64",
        ),
        (
            {"is_gated": False, "activation": "relu2", "intermediate_size": 64},
            "at least 128",
        ),
        ({"gemm1_alpha": 1.702}, "gemm1_alpha"),
        ({"hidden_size": 2500}, "multiple of 128"),
        ({"intermediate_size": 672}, "multiple of 64"),
        # A two-rank MoE shard that is not the plain TP2 pair: full TP4 with
        # MoE-DP2 derives the same moe_tp_size, and attention DP/CP move the rows.
        ({"moe_tp_size": 2, "tp_size": 4}, "moe_tp_size=2 from tp_size=4"),
        ({"moe_tp_size": 2, "tp_size": 8}, "moe_tp_size=2 from tp_size=8"),
        ({"moe_tp_size": 2, "attention_data_parallel": True}, "data parallelism on"),
        ({"moe_tp_size": 2, "context_parallel": True}, "context parallelism on"),
        ({"moe_tp_size": 2, "pipeline_parallel": True}, "pipeline parallelism on"),
        # Expert parallelism and any non-standard dispatch stay refused at TP2 too.
        (
            {"moe_tp_size": 2, "tp_size": 2, "moe_ep_size": 2},
            "moe_ep_size",
        ),
        (
            {"moe_tp_size": 2, "tp_size": 2, "a2a_backend": "deepep"},
            "moe_a2a_backend",
        ),
        (
            {"moe_tp_size": 2, "tp_size": 2, "concurrent_streams": True},
            "pdmux",
        ),
        (
            {"moe_tp_size": 2, "tp_size": 2, "generic_module_offload": True},
            "--cpu-offload-gb",
        ),
    ],
)
def test_the_kernel_contract_refuses_what_it_cannot_run(fields, needle):
    reason = sm12x.sm12x_nvfp4_rejection_reason(**geometry(**fields))
    assert reason is not None and needle in reason, (fields, reason)


@needs_runtime
@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, id="maintained-geometry"),
        pytest.param({"hidden_size": 3072, "intermediate_size": 896}, id="wider"),
        pytest.param({"hidden_size": 2048, "intermediate_size": 1536}, id="deeper"),
        pytest.param(
            {"is_gated": False, "activation": "relu2", "intermediate_size": 256},
            id="relu2",
        ),
        pytest.param({"compute_dtype": "bfloat16"}, id="explicit-bf16"),
        pytest.param({"gemm1_alpha": None, "compute_dtype": None}, id="unset-dtype"),
        # The experimental 3.2.0-tp2-test route: the ordinary two-way MoE TP shard
        # of the maintained geometry, 320 gated rows per rank, default SwiGLU.
        pytest.param(
            {"moe_tp_size": 2, "tp_size": 2, "intermediate_size": 320},
            id="moe-tp2-default-swiglu",
        ),
        pytest.param(
            {
                "moe_tp_size": 2,
                "tp_size": 2,
                "intermediate_size": 320,
                "compute_dtype": "bfloat16",
            },
            id="moe-tp2-explicit-bf16",
        ),
        pytest.param(
            {"moe_tp_size": 1, "intermediate_size": 640}, id="moe-tp1-regression"
        ),
        # A 64-aligned gated width is admitted at any rank count: the monolithic
        # kernel takes it, and only the modular chain refuses it -- which is the
        # pinned kernel's own call, over the activation it is handed.
        pytest.param({"intermediate_size": 704}, id="gated-64-aligned-width"),
        # A one-rank MoE shard inside a wider launch is what the kernel always ran.
        pytest.param(
            {"moe_tp_size": 1, "tp_size": 4, "intermediate_size": 640},
            id="moe-tp1-inside-tp4",
        ),
    ],
)
def test_the_contract_admits_the_qfn_geometry_and_its_variants(fields):
    """No benchmark geometry is baked in: the gate is the published rules."""
    assert sm12x.sm12x_nvfp4_rejection_reason(**geometry(**fields)) is None


@needs_runtime
def test_the_gate_leaves_the_modular_algebra_to_the_pinned_kernel():
    """Our predicate states no modular-activation rule of its own.

    ``SM12xNvfp4Runner._requires_native`` decides the modular chain from an explicit
    PDL and from ``activation != SwiGLU()``, a dataclass equality that folds the
    float32-max clamp into the default -- a rule an integer predicate here cannot
    restate without drifting. The kernel applies it in ``_check_support``, which
    ``build()`` calls before ``prepare()`` writes a single packed byte, so a
    64-aligned gated width with a genuinely non-default activation still fails
    loudly and still leaves the loaded parameters alone.
    """
    gate = inspect.getsource(sm12x.sm12x_nvfp4_rejection_reason)
    assert gate.count("% 128") == 1, "only the hidden-size rule is ours"
    assert "_check_support" in gate, "the delegation is named at the refusal omitted"
    publish = inspect.getsource(
        ModelOptNvFp4FusedMoEMethod._prepare_sm12x_nvfp4_experts
    )
    assert publish.index("Sm12xNvfp4Experts.build(") < publish.index(
        "quant_info.experts.prepare("
    ), "the kernel's refusal has to precede the in-place write"
    call = inspect.getsource(ModelOptNvFp4FusedMoEMethod.create_moe_runner)
    assert "get_parallel()" in call and "parallel.attn_dp_size" in call, (
        "the topology is read from the live parallel context, so a two-rank shard "
        "derived inside a wider or data-parallel launch cannot look like TP2"
    )
    assert "parallel.dcp_enabled" in call and "parallel.pp_size" in call, (
        "decode context parallelism and a pipeline stage are the same kind of extra "
        "rank as prefill CP, so the guard has to see them too"
    )


@needs_runtime
def test_the_pinned_activation_equality_is_what_decides_the_modular_route():
    """The activation this layer hands the donor, against the pinned default.

    Needs the pinned FlashInfer: it is the donor's ``SwiGLU`` equality, not this
    file's, that says which clamp limits mean "default SwiGLU" (and which do not).
    """
    import torch

    api = pytest.importorskip(
        "flashinfer.fused_moe.api",
        reason="the SwiGLU equality that decides this is the donor's, not this file's",
    )
    runners = pytest.importorskip("flashinfer.fused_moe.runners")

    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    def handed(**fields):
        # The two names _activation_config actually reaches for, so the assertion is
        # about the activation this layer would hand the donor, not about a device.
        return sm12x._activation_config(
            {"SwiGLU": api.SwiGLU, "ReLU2": api.ReLU2},
            MoeRunnerConfig(activation="silu", is_gated=True, **fields),
        )

    assert handed() == api.SwiGLU()
    # Existing precedence: a zero --gemm1-clamp-limit with no swiglu_limit resolves
    # to unspecified, so this layer is the default activation.
    assert handed(gemm1_clamp_limit=0) == api.SwiGLU()
    # The donor folds its own "no limit" sentinel into the default: the positive
    # float32 maximum is the identity, not a modular request.
    assert handed(swiglu_limit=torch.finfo(torch.float32).max) == api.SwiGLU()
    assert handed(gemm1_clamp_limit=7.0) != api.SwiGLU()
    # A zero swiglu limit is not a default-equal value either: the pinned
    # constructor refuses it outright, so this layer never reaches the modular
    # decision carrying one, and no predicate here gets to guess about it.
    with pytest.raises(ValueError, match="limit must be positive"):
        handed(swiglu_limit=0)
    source = inspect.getsource(runners.SM12xNvfp4Runner)
    flat = " ".join(source.split())
    assert "inter % 128 and self._requires_native()" in flat, (
        "the modular width rule this predicate declines to duplicate; if the donor "
        "moves it, this test and the docstring both have to move"
    )
    assert "self.config.execution.enable_pdl is True" in flat
    assert "activation != SwiGLU()" in flat


@needs_runtime
def test_the_pinned_kernel_admits_the_shard_and_refuses_the_clamp(monkeypatch):
    """The donor's own check_support, on CPU, with only the device getters mocked.

    What the launch-time gate's delegation buys, shown by the kernel that would run
    it: the plain 320-wide shard with the default activation is admitted, the same
    width with a finite clamp or an explicit PDL is refused, and the aligned 640 the
    qualified TP1 launch uses is admitted either way. Nothing launches and no device
    is needed: ``_check_support`` asks three getters, and the CuTe compile step is
    the only thing replaced.
    """
    import dataclasses

    import torch

    _flashinfer()
    importlib.import_module("flashinfer.fused_moe.api")
    runners = importlib.import_module("flashinfer.fused_moe.runners")
    monkeypatch.setattr(
        importlib.import_module("flashinfer.jit.cpp_ext"),
        "get_cuda_version",
        lambda: SimpleNamespace(major=13),
    )
    monkeypatch.setattr(
        importlib.import_module("flashinfer.cute_dsl"),
        "is_cute_dsl_available",
        lambda: True,
    )
    monkeypatch.setattr(
        importlib.import_module("flashinfer.utils"),
        "get_compute_capability",
        lambda device: (12, 0),
    )

    captured: dict = {}

    class CpuProbe(runners.SM12xNvfp4Runner):
        """Support check real; compiling the CuTe kernels needs the device."""

        def __init__(self, config, device):
            captured["config"] = config
            super().__init__(config, device)

        def build(self) -> None:
            return None

    # is_flashinfer_available also wants a CUDA device, which is right at runtime
    # and irrelevant to a support check on a CPU box.
    monkeypatch.setattr(sm12x, "is_flashinfer_available", lambda: True)
    donor = sm12x._flashinfer_moe()
    donor["SM12xNvfp4Runner"] = CpuProbe
    monkeypatch.setattr(sm12x, "_flashinfer_moe", lambda: donor)
    monkeypatch.setattr(sm12x, "cutedsl_moe_max_num_tokens", lambda: 4096)
    monkeypatch.setattr(
        sm12x,
        "get_server_args",
        lambda: SimpleNamespace(max_prefill_buffer_tokens=lambda: 4096),
    )
    monkeypatch.setattr(
        sm12x,
        "get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None)
                )
            )
        ),
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    def build(intermediate_size, **runner_fields):
        sm12x.Sm12xNvfp4Experts.build(
            num_local_experts=512,
            top_k=10,
            hidden_size=2560,
            intermediate_size=intermediate_size,
            runner_config=MoeRunnerConfig(
                activation="silu", is_gated=True, **runner_fields
            ),
            device=torch.device("cpu"),
        )

    # The TP2 shard and the qualified TP1 width, with and without a clamp that
    # forces the modular operators onto an aligned or a 64-aligned gated width.
    build(320)
    build(640)
    build(640, swiglu_limit=7.0)
    with pytest.raises(NotImplementedError, match="modular gated"):
        build(320, swiglu_limit=7.0)

    # The same rule's other trigger, on the configuration this integration really
    # builds: it passes the stock ExecutionConfig, so PDL is unset and cannot force
    # the modular chain -- while an explicit enable_pdl would, on this shard.
    build(320)
    config = captured["config"]
    assert CpuProbe(config, torch.device("cpu"))._requires_native() is False
    with_pdl = dataclasses.replace(
        config, execution=dataclasses.replace(config.execution, enable_pdl=True)
    )
    with pytest.raises(NotImplementedError, match="modular gated"):
        CpuProbe(with_pdl, torch.device("cpu")).check_support()


@needs_runtime
def test_both_tp2_rank_slices_repack_their_scales_in_place():
    """The 320-wide shard needs no padding, on either rank, in both scale tensors.

    The publish path refuses to leave a second copy of the experts beside the
    loaded parameters, so it requires the donor's swizzled scale grid to have the
    element count the registered parameter already holds. At TP2 those parameters
    are 640x160 (320 gate plus 320 up rows, one E4M3 scale per 16 hidden columns)
    and 2560x20 (one per 16 of the 320 sharded columns): both are whole 128x4
    tiles, exactly as the TP1 1280x160 / 2560x40 pair already was.
    """
    hidden, shard = 2560, 320
    packed_w2_columns, block_scale_columns = shard // 2, shard // 16
    assert (packed_w2_columns, block_scale_columns) == (160, 20)
    for rows, columns in ((2 * shard, hidden), (hidden, shard)):
        loaded = rows * (columns // 16)
        swizzled = sm12x._pad(rows, 128) * sm12x._pad(columns // 16, 4)
        assert loaded == swizzled, (rows, columns, loaded, swizzled)
    # And the same arithmetic on the TP1 layer the kernel already runs.
    for rows, columns in ((2 * 640, hidden), (hidden, 640)):
        assert rows * (columns // 16) == sm12x._pad(rows, 128) * sm12x._pad(
            columns // 16, 4
        )


@needs_runtime
def test_draft_worker_backend_stays_on_the_kernel_it_uses_today():
    """An NVFP4-only target default must not drag a BF16 draft with it."""

    def default(target, spec=None):
        return overrides._speculative_moe_runner_default(
            SimpleNamespace(
                moe_runner_backend=target, speculative_moe_runner_backend=spec
            )
        )

    assert default("flashinfer_sm12x_nvfp4") == {
        "speculative_moe_runner_backend": "flashinfer_cutlass"
    }
    assert default("flashinfer_sm12x_nvfp4", "triton") == {}
    assert default("flashinfer_trtllm") == {
        "speculative_moe_runner_backend": "flashinfer_trtllm"
    }
    assert default("triton") == {"speculative_moe_runner_backend": "triton"}


@needs_runtime
def test_modelopt_apply_follows_the_layer_not_the_ambient_backend():
    """Adaptive NEXTN captures target graphs under the draft MoE context.

    The crossing is the real one: eagle_worker_v2 builds each adaptive width's
    *target* graph runner inside ``speculative_moe_backend_context()``, so the
    ambient backend there is the draft's while the weights, scales and runner on
    the layer belong to the target.
    """
    from sglang.srt.layers.moe import utils as moe_utils

    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    method._moe_runner_backend = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4
    # Ambient = the draft's CUTLASS selection, as during init_states: the layer
    # still reports its own resolved backend, so apply() cannot fall into the
    # CUTLASS branch with target weights in SM12x layout.
    ambient = moe_utils.MoeRunnerBackend.FLASHINFER_CUTLASS
    method._moe_runner_backend = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4
    assert method.enable_flashinfer_sm12x_nvfp4_moe is True
    method._moe_runner_backend = ambient
    assert method.enable_flashinfer_sm12x_nvfp4_moe is False


@needs_runtime
def test_a_filtered_disk_update_is_refused_before_anything_moves(monkeypatch):
    """The packed layout has no raw copy to re-derive a filtered update from.

    ``update_weights_from_disk`` filters the iterator and then postprocesses
    every layer, so the hook would re-swap bytes that were already swapped, or
    write raw coordinates for the experts the filter kept into packed storage for
    the ones it did not. The guard answers before a write or a ``model_path``
    mutation, and only for a layer actually built on this backend.
    """
    import torch

    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        WeightUpdater,
    )

    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    packed_layer = torch.nn.Module()
    packed_layer.quant_method = method
    packed_layer._sm12x_nvfp4_quant_info = object()
    raw_layer = torch.nn.Module()
    raw_layer.quant_method = method
    model = torch.nn.Module()
    model.add_module("packed", packed_layer)
    model.add_module("raw", raw_layer)
    updater = SimpleNamespace(get_model=lambda: model)
    reject = WeightUpdater._filtered_update_rejection

    reason = reject(updater, lambda name: "lm_head" in name, "update_weights_from_disk")
    assert reason and "weight_name_filter" in reason, reason
    assert "flashinfer_sm12x_nvfp4" in reason
    # The incumbent path is named as the incumbent, not credited with per-half
    # gate/up scales, which its own call site does not pass.
    assert "incumbent" not in reason and "re-derives" in reason

    # Without a filter, every expert parameter is rewritten raw and the same
    # pointers are reused: that transition is provably complete.
    assert reject(updater, None, "update_weights_from_disk") is None
    # A layer that was never prepared on this backend (for instance one that
    # stayed on CUTLASS) keeps the update path it has always had.
    del packed_layer._sm12x_nvfp4_quant_info
    assert reject(updater, lambda name: True, "update_weights_from_disk") is None
    assert method.rejects_filtered_weight_update(raw_layer, "op") is None


@needs_runtime
def test_raw_expert_writes_are_refused_before_the_first_writer(monkeypatch):
    """The tensor and distributed update paths write checkpoint-shaped values.

    They call ``model.load_weights`` with the names the caller supplied and never
    postprocess, and ``FusedMoE._load_w13`` honours ``load_up_proj_weight_first``:
    the gate half goes to the *second* half of ``w13_weight``, which is the
    incumbent [Up, Gate] convention. This layer's resident bytes are already
    [Gate, Up] and swizzled, so those writes land a mixed layout on the storage the
    graphs point at, and the derived global and inverse activation scales go stale
    with nothing to re-derive them from. The names below are the ones the installed
    Flash-Next checkpoint index actually carries, in both the shipped and the
    normalized spelling, because the model resolves the decoder alias itself inside
    ``load_weights`` -- a guard that only understood parameter names would accept
    exactly the write it exists to refuse.
    """
    import types

    import torch

    from sglang.srt.model_executor.model_runner_components import weight_updater as wu

    monkeypatch.setattr(wu, "_unsupported_derived_weight_cache_error", lambda: None)

    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    # model.layers.{0,1}.mlp.experts, the shape the real tree registers the FusedMoE
    # at once the decoder alias is resolved.
    model = torch.nn.Module()
    top = torch.nn.Module()
    layers = torch.nn.ModuleList()
    for index in (0, 1):
        mlp = torch.nn.Module()
        experts = torch.nn.Module()
        experts.quant_method = method
        mlp.add_module("experts", experts)
        layer = torch.nn.Module()
        layer.add_module("mlp", mlp)
        layers.append(layer)
    top.add_module("layers", layers)
    model.add_module("model", top)
    packed = model.model.layers[0].mlp.experts
    packed._sm12x_nvfp4_quant_info = object()

    writes = []
    model.load_weights = lambda weights: writes.append(list(weights))

    updater = SimpleNamespace(
        get_model=lambda: model,
        get_model_runner=lambda: None,
        device="cpu",
        tp_rank=0,
        custom_weight_loaders={},
        _model_update_group={},
        _assert_weight_cache_inactive=lambda op: None,
    )
    updater._expert_mutation_rejection = types.MethodType(
        wu.WeightUpdater._expert_mutation_rejection, updater
    )
    update_from_tensor = types.MethodType(
        wu.WeightUpdater.update_weights_from_tensor, updater
    )
    update_from_distributed = types.MethodType(
        wu.WeightUpdater.update_weights_from_distributed, updater
    )
    monkeypatch.setattr(
        torch.distributed,
        "broadcast",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("collective before refusal")
        ),
    )

    layer_0 = "model.language_model.layers.0.mlp.experts"
    per_expert = (
        f"{layer_0}.0.gate_proj.weight",
        f"{layer_0}.0.up_proj.weight",
        f"{layer_0}.0.down_proj.weight",
        f"{layer_0}.0.gate_proj.weight_scale",
        f"{layer_0}.0.gate_proj.weight_scale_2",
        f"{layer_0}.0.down_proj.input_scale",
        # the same writes in the spelling load_weights normalizes them to
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.11.up_proj.weight_scale",
        # the fused experts layout the loader also supports
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj.weight",
        # the parameter names themselves, which the disk path also writes
        "model.layers.0.mlp.experts.w13_weight",
        "model.layers.0.mlp.experts.w2_weight_scale_2",
    )
    for name in per_expert:
        ok, message = update_from_tensor([(name, torch.zeros(2))])
        assert not ok, (name, message)
        assert "flashinfer_sm12x_nvfp4" in message, name
    assert writes == [], "a writer ran before the refusal"

    # Same answer through the distributed forms, which must not reach a collective,
    # and through the flattened-bucket form, whose names ride in the metadata.
    ok, message = update_from_distributed(
        [per_expert[0]], [torch.uint8], [(2, 2)], "group"
    )
    assert not ok and "update_weights_from_distributed" in message, message
    ok, message = update_from_tensor(
        {
            "flattened_tensor": None,
            "metadata": [SimpleNamespace(name=name) for name in per_expert[:2]],
        },
        load_format="flattened_bucket",
    )
    assert not ok and "flattened bucket" in message, message

    # Unrelated writes keep working: the router of the prepared layer, an expert
    # tensor of a layer that never got this backend, and anything outside it.
    assert update_from_tensor([("model.layers.0.mlp.gate.weight", torch.zeros(2))])[0]
    assert update_from_tensor(
        [
            (
                "model.language_model.layers.0.mlp.experts.gate.e_score_correction_bias",
                torch.zeros(2),
            )
        ]
    )[0]
    assert update_from_tensor(
        [
            (
                "model.language_model.layers.1.mlp.experts.0.gate_proj.weight",
                torch.zeros(2),
            )
        ]
    )[0]
    assert update_from_tensor([("lm_head.weight", torch.zeros(2))])[0]
    assert len(writes) == 4, writes
    writes.clear()

    # A complete raw reload through the disk path stays the supported route.
    assert (
        wu.WeightUpdater._filtered_update_rejection(
            updater, None, "update_weights_from_disk"
        )
        is None
    )
    reason = updater._expert_mutation_rejection([per_expert[0]], "some_op")
    assert reason is not None and reason.startswith("some_op cannot write")


@needs_runtime
def test_an_admitted_prefill_capture_size_is_inside_the_ceiling(monkeypatch):
    """A breakable prefill bucket may be wider than the chunked-prefill bound.

    ``cutedsl_moe_max_num_tokens`` folds the prefill capture size only for the
    tensor-compact piecewise backend, and the scheduler is free to admit e.g. a
    4608-token breakable bucket on a 4096-token chunk. Capture cannot allocate, so
    if the ceiling were 4096 the warm forward would arrive as a 4096 slice plus a
    512 slice, the second slice's bound would evict the first slice's bucket, and
    the capture of that same 4608-row shape would then find its workspace missing.
    The ceiling therefore covers the resolved capture list as well, which makes the
    captured shape one forward and one warm bucket.
    """
    import torch

    from sglang.srt.model_executor.cuda_graph_config import Backend

    def bag(prefill_backend, prefill_bs, prefill_max_bs=None):
        return SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(
                        backend=prefill_backend, bs=prefill_bs, max_bs=prefill_max_bs
                    ),
                    decode=SimpleNamespace(max_bs=48),
                )
            )
        )

    monkeypatch.setattr(
        sm12x,
        "get_server_args",
        lambda: SimpleNamespace(max_prefill_buffer_tokens=lambda: 4096),
    )
    monkeypatch.setattr(sm12x, "cutedsl_moe_max_num_tokens", lambda: 4096)

    monkeypatch.setattr(
        sm12x, "get_exec", lambda: bag(Backend.BREAKABLE, [1024, 2048, 4096, 4608])
    )
    assert sm12x.prefill_capture_max_num_tokens() == 4608

    def ceiling_of_build() -> int:
        captured = {}

        class Recorder:
            def __init__(self, config, device):
                captured["config"] = config

            def check_support(self):
                raise RuntimeError("SM12x NVFP4 requires SM120 or SM121.")

        monkeypatch.setattr(sm12x, "is_flashinfer_available", lambda: True)
        api = sm12x._flashinfer_moe()
        api["SM12xNvfp4Runner"] = Recorder
        monkeypatch.setattr(sm12x, "_flashinfer_moe", lambda: api)
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

        with pytest.raises(RuntimeError, match="SM120 or SM121"):
            sm12x.Sm12xNvfp4Experts.build(
                num_local_experts=512,
                top_k=10,
                hidden_size=2560,
                intermediate_size=640,
                runner_config=MoeRunnerConfig(activation="silu", is_gated=True),
                device=torch.device("cpu"),
            )
        return captured["config"].execution.tune_max_num_tokens

    assert ceiling_of_build() == 4608, "the admitted bucket must fit in one forward"
    assert sm12x.token_slices(4608, 4608) == [(0, 4608)]

    # No prefill capture, or a disabled one, adds nothing to the ceiling.
    monkeypatch.setattr(sm12x, "get_exec", lambda: bag(Backend.DISABLED, [4608]))
    assert sm12x.prefill_capture_max_num_tokens() == 0
    monkeypatch.setattr(sm12x, "get_exec", lambda: bag(Backend.FULL, None, 4608))
    assert sm12x.prefill_capture_max_num_tokens() == 4608
    monkeypatch.setattr(
        sm12x,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=None)),
    )
    assert sm12x.prefill_capture_max_num_tokens() == 0

    # And the failure the widening prevents, shown against the too-narrow ceiling:
    # the 512-row tail slice evicts the 4096-row bucket the 4608-row capture needs.
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: False, raising=False
    )
    narrow = sm12x.Sm12xNvfp4Experts(
        runner=SimpleNamespace(_workspaces={4096: [object()]}, _native_workspaces={}),
        max_num_tokens=4096,
    )
    narrow._bound_scratch(512)
    assert 4096 not in narrow.runner._workspaces


@needs_runtime
def test_the_scratch_bound_uses_the_donors_real_keys_in_both_caches(monkeypatch):
    """The runner caches scratch twice, and the bound has to cover both.

    ``_workspaces`` serves the monolithic kernel and is keyed by token bucket;
    ``_native_workspaces`` serves the modular route/FC1/FC2 chain and is keyed by
    ``(token bucket, hidden_size, gate-up tactic)``, whose first component is still
    the bucket. On 188 SMs the donor's own heuristic sends the
    mid and large prefill buckets down the modular path, whose scratch carries the
    intermediate NVFP4 activations and their block scales, so bounding only the
    monolithic dict leaves the real long-context cost growing per layer.
    """
    import torch
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket

    class FakeRunner:
        """Only the two donor caches and their key contract."""

        def __init__(self):
            self._workspaces: dict = {}
            self._native_workspaces: dict = {}

    hidden = 2560
    runner = FakeRunner()
    experts = sm12x.Sm12xNvfp4Experts(runner=runner, max_num_tokens=4096)
    capturing = {"on": False}
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: capturing["on"],
        raising=False,
    )

    def run(rows: int, native: bool, allocate: bool = True) -> None:
        """One forward: the bound, then the donor allocating its branch's key.

        The native key carries the packed gate/up tactic as its third component, so
        the fake allocates one of each control at a time; the bound is by bucket,
        which is what both controls of a kept bucket survive.
        """
        capturing_state = capturing["on"]
        experts._bound_scratch(rows)
        if capturing_state:
            experts._captured_buckets.add(map_to_hybrid_bucket(rows, 4096))
        capacity = map_to_hybrid_bucket(rows, 4096)
        if allocate:
            if native:
                for m64 in (False, True):
                    runner._native_workspaces[(capacity, hidden, m64)] = [object()]
            else:
                runner._workspaces[capacity] = [object()]

    # A captured decode width pins its bucket; the branch it took does not matter.
    capturing["on"] = True
    run(32, native=False, allocate=True)
    capturing["on"] = False
    assert set(runner._workspaces) == {32} and runner._native_workspaces == {}

    # Ordinary adaptive verify widths (a few rows per request) reuse the pinned
    # small bucket and allocate nothing else.
    for rows in (4, 8, 12, 16, 20, 24, 32):
        run(rows, native=False, allocate=(map_to_hybrid_bucket(rows, 4096) == 32))
    assert set(runner._workspaces) == {32}, runner._workspaces

    # The modular chain on a long prefill, then a mixed sweep across the buckets
    # the donor sends modular: exactly one eager native entry survives at a time.
    for rows in (1792, 2048, 2560, 3072, 3584, 4096):
        run(rows, native=True)
        assert set(runner._native_workspaces) == {
            (rows, hidden, m) for m in (False, True)
        }, (
            rows,
            runner._native_workspaces,
        )
    assert set(runner._workspaces) == {
        32
    }, "the pinned monolithic bucket must not be evicted by native traffic"

    # Monolithic fallback (the donor picks it for small rows, or off the modular
    # alignment): eager monolithic transitions likewise keep one entry, and the
    # captured one.
    for rows in (64, 128, 256):
        run(rows, native=False)
        assert set(runner._workspaces) == {32, map_to_hybrid_bucket(rows, 4096)}
    assert not runner._native_workspaces, (
        "the last eager native bucket is scratch too: once the layer runs "
        "monolithically at another bucket it is no longer referenced by anything"
    )

    # A native bucket a capture recorded is never dropped, even while the
    # monolithic chain is the one running.
    capturing["on"] = True
    run(2048, native=True)
    capturing["on"] = False
    for rows in (64, 4096):
        run(rows, native=False)
    assert (2048, hidden, False) in runner._native_workspaces, runner._native_workspaces
    assert set(runner._workspaces) == {32, 4096}, runner._workspaces

    source = inspect.getsource(
        importlib.import_module("flashinfer.fused_moe.runners").SM12xNvfp4Runner
    )
    assert "_native_workspaces[key]" in source and "key = tuple(x.shape)" in source, (
        "the bound keys the donor's own native cache by (bucket, hidden); if that "
        "changes shape, this test and _bound_scratch both have to move"
    )


@needs_runtime
def test_forward_slices_to_the_ceiling():
    assert sm12x.token_slices(1, 4096) == [(0, 1)]
    assert sm12x.token_slices(4096, 4096) == [(0, 4096)]
    assert sm12x.token_slices(0, 4096) == [(0, 0)]
    assert sm12x.token_slices(10_000, 4096) == [(0, 4096), (4096, 8192), (8192, 10_000)]
    for rows in (1, 4096, 4097, 65536):
        pieces = sm12x.token_slices(rows, 4096)
        assert sum(b - a for a, b in pieces) == rows, pieces
        assert all(0 < b - a <= 4096 for a, b in pieces), pieces


def _flashinfer():
    fused_moe = pytest.importorskip("flashinfer.fused_moe")
    if not hasattr(fused_moe, "SM12xNvfp4Config"):
        pytest.skip("the installed FlashInfer predates the SM12x NVFP4 backend")
    return fused_moe


def _cpu_experts(hidden_size, intermediate_size, experts, top_k):
    """A real Sm12xNvfp4Experts publish path on a CPU-only box.

    ``is_flashinfer_available`` also demands a CUDA device, which is right at
    runtime and irrelevant to what these assertions cover, so it is switched on
    for the duration of the publish.
    """
    import torch  # noqa: F401  (kept for the caller's tensors)

    sm12x.is_flashinfer_available = lambda: True  # noqa: SLF001 (CPU-only box)
    """A real Sm12xNvfp4Experts with the runner step stubbed out.

    ``SM12xNvfp4Runner`` refuses a non-SM120 device at check_support, which is
    correct and not what these assertions are about: the publish path below uses
    only the donor's preparation helper and torch.
    """
    runner_config = SimpleNamespace(
        is_gated=True,
        activation="silu",
        swiglu_limit=None,
        gemm1_clamp_limit=None,
        gemm1_alpha=None,
        top_k=top_k,
    )
    experts = sm12x.Sm12xNvfp4Experts(runner=object(), max_num_tokens=4096)
    return experts, runner_config


def _checkpoint_layer(experts, hidden_size, intermediate_size):
    """The parameters the loader produces, in checkpoint order (up half first)."""
    import torch

    rows = 2 * intermediate_size
    w13 = (
        torch.arange(experts * rows * (hidden_size // 2), dtype=torch.int64).reshape(
            experts, rows, hidden_size // 2
        )
        % 251
    )
    return SimpleNamespace(
        w13_weight=w13.to(torch.uint8).clone(),
        w13_weight_scale=torch.ones(
            experts, rows, hidden_size // 16, dtype=torch.float32
        ).to(torch.float8_e4m3fn),
        w2_weight=torch.full(
            (experts, hidden_size, intermediate_size // 2), 0x33, dtype=torch.uint8
        ),
        w2_weight_scale=torch.ones(
            experts, hidden_size, intermediate_size // 16, dtype=torch.float32
        ).to(torch.float8_e4m3fn),
        w13_weight_scale_2=torch.full((experts, 2), 2.0, dtype=torch.float32),
        w2_weight_scale_2=torch.full((experts,), 3.0, dtype=torch.float32),
        w13_input_scale_quant=torch.tensor(0.5, dtype=torch.float32),
        w2_input_scale_quant=torch.tensor(0.25, dtype=torch.float32),
    )


@needs_runtime
def test_prepublish_keeps_one_resident_copy_of_the_experts(monkeypatch):
    """The published view must alias the layer's own parameter storage.

    ``prepare_weights`` returns fresh contiguous tensors, so binding those (or
    copying them into a same-shaped parameter while the view still holds the
    donor allocation) doubles every layer's experts: hundreds of MiB per layer,
    tens of GiB per target. Asserting ``data_ptr`` equality at the real prep/bind
    boundary is the only check that catches that, since shape and layout alone
    stay correct either way.
    """
    import torch

    _flashinfer()
    hidden, intermediate, n_experts, top_k = 256, 128, 2, 6
    experts, runner_config = _cpu_experts(hidden, intermediate, n_experts, top_k)
    monkeypatch.setattr(
        sm12x.Sm12xNvfp4Experts, "build", classmethod(lambda cls, **kw: experts)
    )
    layer = _checkpoint_layer(n_experts, hidden, intermediate)
    layer.moe_runner_config = runner_config
    layer.num_local_experts = n_experts
    layer.top_k = top_k
    names = (
        "w13_weight",
        "w13_weight_scale",
        "w2_weight",
        "w2_weight_scale",
    )
    before = {name: getattr(layer, name).data_ptr() for name in names}
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)

    method._prepare_sm12x_nvfp4_experts(layer)
    quant_info = layer._sm12x_nvfp4_quant_info
    view = quant_info.experts.view
    for key, name in (
        ("w1", "w13_weight"),
        ("w2", "w2_weight"),
        ("w1_scale", "w13_weight_scale"),
        ("w2_scale", "w2_weight_scale"),
    ):
        param = getattr(layer, name)
        assert view[key].data_ptr() == before[name] == param.data_ptr(), key
        assert torch.equal(
            view[key].view(torch.uint8).reshape(-1),
            param.view(torch.uint8).reshape(-1),
        ), key
    # The registered tensors keep the shape and rank the loader addressed them by
    # (rank-3 linear scales); only the view is reinterpreted, and the halves come
    # out in the order the kernel reads them.
    assert layer.w13_weight_scale.dim() == 3, "the loader must still see rank-3 scales"
    assert view["w1_scale"].numel() == layer.w13_weight_scale.numel()
    assert view["w1_input_global_scale"].item() == 0.5
    assert view["w2_input_global_scale"].item() == 0.25
    assert view["w1_global_scale"].shape == (n_experts,)

    # A reload rewrites in place: one pack, one view dict, one runner, one set of
    # addresses, so a captured graph and a hot reload keep pointing at the same
    # bytes instead of repointing at a fresh allocation.
    pack, view_id = quant_info.experts.pack, id(view)
    layer.w13_weight.fill_(0x55)
    method._prepare_sm12x_nvfp4_experts(layer)
    again = layer._sm12x_nvfp4_quant_info
    assert again is quant_info
    assert again.experts.pack is pack and id(again.experts.view) == view_id
    for key, name in (
        ("w1", "w13_weight"),
        ("w2", "w2_weight"),
        ("w1_scale", "w13_weight_scale"),
        ("w2_scale", "w2_weight_scale"),
    ):
        assert again.experts.view[key].data_ptr() == before[name], key


@needs_runtime
def test_a_split_gate_and_up_weight_scale_is_refused_not_approximated(monkeypatch):
    """One GEMM1 global scale cannot carry two different ones."""
    import torch

    _flashinfer()
    hidden, intermediate, n_experts, top_k = 256, 128, 2, 6
    experts, runner_config = _cpu_experts(hidden, intermediate, n_experts, top_k)
    monkeypatch.setattr(
        sm12x.Sm12xNvfp4Experts,
        "build",
        classmethod(lambda cls, **kwargs: experts),
    )
    layer = _checkpoint_layer(n_experts, hidden, intermediate)
    layer.moe_runner_config = runner_config
    layer.num_local_experts = n_experts
    layer.top_k = top_k
    layer.w13_weight_scale_2 = torch.stack(
        (layer.w13_weight_scale_2[:, 0], layer.w13_weight_scale_2[:, 0] + 0.5), dim=1
    )
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    with pytest.raises(ValueError, match="w1_weight_scale_2 and w3_weight_scale_2"):
        method._prepare_sm12x_nvfp4_experts(layer)


@needs_runtime
def test_the_fp4_allgather_route_is_decided_by_the_layer_not_the_ambient():
    """Dispatch and combine must agree, on the backend this layer was built on.

    The FP4 all-gather feeds the CUTLASS kernel's pre-quantized dispatch; under
    adaptive NEXTN a target forward can run with the draft's backend ambient, and
    the two halves of one route must not disagree about the wire format.
    """
    source = (
        REPO / "python/sglang/srt/layers/moe/token_dispatcher/standard.py"
    ).read_text()
    flat = " ".join(source.split())
    guard = (
        "self.enable_flashinfer_cutlass_moe and "
        "should_use_flashinfer_cutlass_moe_fp4_allgather()"
    )
    assert flat.count(guard) == 2, "dispatch and combine must share one condition"


@needs_runtime
def test_the_config_handed_to_the_donor_is_the_real_api(monkeypatch):
    """Every keyword this integration passes exists on the pinned donor.

    The kernel cannot run on a CPU box, so ``check_support`` is made to refuse
    for the reason it gives on any non-SM12x device: getting that far means the
    config, sub-configs and constructor arguments were all accepted, and the
    assertions then read back the contract the layer depends on.
    """
    import torch
    from flashinfer.fused_moe import QuantFormat, SM12xNvfp4Config

    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    captured = {}

    class Recorder:
        def __init__(self, config, device):
            captured["config"] = config
            captured["device"] = device

        def check_support(self):
            raise RuntimeError("SM12x NVFP4 requires SM120 or SM121.")

        def build(self):  # pragma: no cover - refused before this
            raise AssertionError("build must follow check_support")

    api = sm12x._flashinfer_moe()
    api["SM12xNvfp4Runner"] = Recorder
    monkeypatch.setattr(sm12x, "_flashinfer_moe", lambda: api)
    monkeypatch.setattr(sm12x, "is_flashinfer_available", lambda: True)
    monkeypatch.setattr(sm12x, "cutedsl_moe_max_num_tokens", lambda: 2048)
    monkeypatch.setattr(
        sm12x,
        "get_server_args",
        lambda: SimpleNamespace(max_prefill_buffer_tokens=lambda: 16384),
    )
    # No prefill capture in this probe: the ceiling then comes from the launch's
    # own prefill bound alone (see the capture test for the wider case).
    monkeypatch.setattr(
        sm12x,
        "get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None)
                )
            )
        ),
    )

    with pytest.raises(RuntimeError, match="SM120 or SM121"):
        sm12x.Sm12xNvfp4Experts.build(
            num_local_experts=512,
            top_k=10,
            hidden_size=2560,
            intermediate_size=640,
            runner_config=MoeRunnerConfig(activation="silu", is_gated=True),
            device=torch.device("cuda"),
        )

    config = captured["config"]
    assert config.routing.num_experts == 512 and config.routing.top_k == 10
    assert config.experts.intermediate_size == 640
    assert config.experts.local_num_experts == 512
    assert config.experts.local_expert_offset == 0
    assert config.experts.num_fused_shared_experts == 0
    assert config.quant.pair == (QuantFormat.NVFP4, QuantFormat.NVFP4)
    assert config.quant.output is QuantFormat.BF16
    assert [type(c) for c in config.backend.candidates] == [SM12xNvfp4Config]
    assert config.finalize.do_finalize is True
    # The workspace ladder is bounded by the launch's own prefill bound, not by
    # the context length: an unchunked first prefill is sliced to this instead of
    # making the layer hold a workspace per power of two.
    assert config.execution.tune_max_num_tokens == 16384


@needs_runtime
def test_no_forward_under_the_ceiling_reaches_an_untouched_bucket():
    """Workspace lifetime, on the terms the donor actually offers.

    The runner owns one workspace per token bucket, allocates it lazily and
    refuses to do so inside CUDA graph capture, so what has to hold is that every
    bucket a sliced forward can map to sits at or under the ceiling, and that the
    capture-time forwards (decode widths and prefill buckets, all sized by the
    same ``max_prefill_buffer_tokens`` bound that became the ceiling) are exactly
    the ones the pre-capture forwards already warmed.
    """
    import flashinfer.fused_moe.runners as fi_runners
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket

    for ceiling in (2048, 4096, 16384):
        for rows in (1, 3, 17, 200, 1000, 4000, ceiling, ceiling + 1):
            for a, b in sm12x.token_slices(rows, ceiling):
                assert 0 < b - a <= ceiling, (rows, ceiling, a, b)
                assert map_to_hybrid_bucket(b - a, ceiling) <= ceiling
    guard = inspect.getsource(fi_runners.SM12xNvfp4Bf16Runner._workspace)
    assert "is_current_stream_capturing" in guard, (
        "the capture guard is why the ceiling is the launch's prefill bound and "
        "not the context length"
    )


def test_activation_scales_are_the_inverse_the_runner_documents():
    """The view carries ``1 / input_scale``, so the CUTLASS alphas must not."""
    import flashinfer.fused_moe.runners as runners

    source = inspect.getsource(runners.SM12xNvfp4Runner)
    for key in ("w1_input_global_scale", "w2_input_global_scale"):
        assert key in source, key
    documented = _flashinfer().SM12xNvfp4Config.__doc__ + source
    assert (
        "1 / input_scale" in documented
    ), "the runner takes the quantization multiplier, not the dequant scale"


def test_pinned_dependency_and_source_carry_stay_one_identity():
    manifest = json.loads(MANIFEST.read_text())
    baseline = json.loads(BASELINE.read_text())["packages"]
    version = manifest["flashinfer_python"]
    pyproject = PYPROJECT.read_text()

    assert version == "0.7.5.post1", "the SM12x NVFP4 runner is not in the 0.7.0 family"
    assert re.fullmatch(r"\A[0-9a-f]{64}\Z", manifest["flashinfer_wheel_sha256"])
    assert re.fullmatch(r"\A[0-9a-f]{40}\Z", manifest["flashinfer_base_commit"])
    assert (
        manifest["flashinfer_wheel"] == f"flashinfer_python-{version}-py3-none-any.whl"
    )
    assert manifest["flashinfer_jit_cache"] == f"{version}+cu130"
    assert f"flashinfer_python[cu13]=={version}" in pyproject
    assert baseline["flashinfer-python"]["version"] == version
    for name in ("flashinfer-jit-cache", "flashinfer-jit-cache-sm120f"):
        assert baseline[name]["version"] == f"{version}+cu130", name
    # The optional cubin wheel is no longer a qualified-native distribution: the
    # SM12x target runs CuTe kernels and the draft uses the SM120f provider and the
    # package-local AOT, so nothing here loads the wheel's trtllm-gen payload. When
    # an environment does install it, the pruner still pins it to this family.
    if "flashinfer-cubin" in baseline:
        assert baseline["flashinfer-cubin"]["version"] == version
        assert (
            Path(baseline["flashinfer-cubin"]["origin"]).name
            == f"flashinfer_cubin-{version}-py3-none-any.whl"
        )
    # The runner needs the CuTe DSL family the wheel itself asks for, and the
    # quack pin it shares the environment with still admits it.
    dsl = baseline["nvidia-cutlass-dsl"]["version"]
    assert tuple(int(p) for p in dsl.split("+")[0].split(".")) >= (4, 8, 0), dsl
    assert f"nvidia-cutlass-dsl[cu13]=={dsl}" in pyproject
    assert "quack" not in baseline or tuple(
        int(p) for p in baseline["quack-kernels"]["version"].split(".")
    ) >= (0, 6, 5), "quack's CuTe DSL floor must admit the pin"
    # The AOT module the packaging step builds is still the CUTLASS control.
    assert manifest["aot_module"] == "fused_moe_120"
    assert manifest["cuda_arch_list"] == "12.0f"


def test_mailboxes_patch_exactly_the_files_the_manifest_pins():
    manifest = json.loads(MANIFEST.read_text())
    for entry in manifest["patches"]:
        mailbox = (MANIFEST.parent / entry["patch"]).read_text()
        named = set(re.findall(r"(?m)^diff --git a/(\S+) b/\S+$", mailbox))
        pinned = {spec["path"] for spec in entry["files"]}
        assert named == pinned, (entry["patch"], named ^ pinned)
        for spec in entry["files"]:
            for digest in ("stock_sha256", "accepted_sha256"):
                assert re.fullmatch(r"[0-9a-f]{64}", spec[digest]), (
                    spec["path"],
                    digest,
                )
            assert spec["stock_sha256"] != spec["accepted_sha256"], spec["path"]
        assert entry["author"] and entry["attribution"], entry["patch"]
        assert entry.get("rebase"), f"{entry['patch']} does not say what moved"
    authors = {e["author"] for e in manifest["patches"]}
    assert authors == {
        "Penny <Pennyroyal@agentmail.to>",
        "aa24aa <2496788660@qq.com>",
    }, "carried source must keep its donor attribution"


def test_token_bucket_ceiling_covers_the_captured_decode_widths():
    """CUDA-graph capture needs every bucket warmed; the ceiling is one number."""
    pytest.importorskip("flashinfer.fused_moe")
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket

    ceiling = 8192
    seen = set()
    for tokens in (1, 2, 4, 8, 12, 16, 20, 24, 32, 64, 256, 2048, 4096, 8192):
        bucket = map_to_hybrid_bucket(tokens, ceiling)
        assert tokens <= bucket <= ceiling, (tokens, bucket)
        assert map_to_hybrid_bucket(bucket, ceiling) == bucket, "bucket must be stable"
        seen.add(bucket)
    assert len(seen) < 40, len(seen)
