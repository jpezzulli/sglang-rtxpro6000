"""CPU-only dispatch check for the fused attention combine -> MLP mix boundary.

Step 1a of the private TP1 fixed-W4 HC trial. The fused pair itself needs SM120,
so what is checked here is only the decision in front of it: the dispatch of the
one method that owns the boundary, ``_prepare_qwen4_exp_mlp``, compiled out of the
model source and driven with tiny fakes. No torch, no Triton, no CUDA, no stub
package tree -- just the method's own globals. Kernel numerics (gate bit-exactness,
BF16 rounding, PDL, the applied row) belong to ``test/registered/`` and to the
standalone boundary diagnostic.

    python3 test/manual/core/check_penny_hc_inside.py
"""

from __future__ import annotations

import ast
import os
import types
from typing import Optional

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../python"))
_MODEL = os.path.join(_PY, "sglang/srt/models/qwen4_exp.py")
_COMBINE_PY = os.path.join(_PY, "sglang/kernels/ops/elementwise/hc_combine.py")
_COMBINE_CUH = os.path.join(_PY, "sglang/kernels/jit/csrc/elementwise/hc_combine.cuh")
_MIX2 = os.path.join(_PY, "sglang/srt/layers/hc_mix2_triton.py")
_HYP = os.path.join(_PY, "sglang/srt/layers/hyperconnection.py")

NARROW = (4, 8, 12, 16)  # C1..C4, the resident MIX2 launch
WIDE = (20, 24, 28)  # C5..C7, lever E' rows


def _source(path):
    with open(path) as handle:
        return handle.read()


def _boundary_callable():
    """`_HC_APPLY_FUSED_ROWS` and `_prepare_qwen4_exp_mlp`, from the model file.

    Both are lifted verbatim -- the qualified row set and the method that reads
    the forward flag -- so this exercises the shipped dispatch, not a copy.
    """
    tree = ast.parse(_source(_MODEL), _MODEL)
    rows = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "_HC_APPLY_FUSED_ROWS"
    )
    method = next(
        child
        for cls in (node for node in tree.body if isinstance(node, ast.ClassDef))
        for child in cls.body
        if isinstance(child, ast.FunctionDef)
        and child.name == "_prepare_qwen4_exp_mlp"
    )
    return compile(ast.Module([rows, method], type_ignores=[]), _MODEL, "exec")


_BOUNDARY = _boundary_callable()


def _dispatch(flag_rows, launch_rows, tp_size, compiling, decline=False, idle=False):
    """Run the real method over fakes; return the calls it made, in order."""
    calls = []
    hidden = types.SimpleNamespace(shape=(launch_rows, 2560))

    def record(name, result):
        calls.append(name)
        return result

    def get_forward():
        calls.append("get_forward")
        return types.SimpleNamespace(penny_m16_both=flag_rows)

    def get_parallel():
        calls.append("get_parallel")
        return types.SimpleNamespace(tp_size=tp_size)

    namespace = {
        # The method's own globals. Its annotations are evaluated at def time,
        # so `torch` has to carry a Tensor and a compiler probe, nothing more.
        "torch": types.SimpleNamespace(
            Tensor=object,
            compiler=types.SimpleNamespace(is_compiling=lambda: compiling),
        ),
        "Optional": Optional,
        "ForwardBatch": object,
        "attn_tp_all_reduce": lambda x: record("all_reduce", x),
        "get_forward": get_forward,
        "get_parallel": get_parallel,
    }
    exec(_BOUNDARY, namespace)

    def combine_then_mix(block_output, residuals, next_hc):
        calls.append("combine_then_mix")
        assert block_output is hidden
        assert next_hc is mlp
        assert residuals == ("residual", "normed")
        return None if decline else ("fused", ("applied", "normed"))

    def combine(block_output, residuals):
        calls.append("combine")
        return "combined"

    def mix(hyper_input):
        calls.append("mix")
        assert hyper_input == "combined"
        return ("mixed", ("residual", "normed"))

    attn = types.SimpleNamespace(combine=combine, combine_then_mix=combine_then_mix)
    mlp = types.SimpleNamespace(mix=mix)
    layer = types.SimpleNamespace(attn_hyper_connection=attn, mlp_hyper_connection=mlp)
    batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(is_idle=lambda: idle)
    )
    out = namespace["_prepare_qwen4_exp_mlp"](
        layer, hidden, ("residual", "normed"), batch
    )
    return calls, out


def check_narrow_and_wide():
    """C1..C7 on one rank, at the rows the flag names, take the fused pair."""
    fused = [
        "all_reduce",
        "get_forward",
        "get_parallel",
        "combine_then_mix",
    ]
    for rows in NARROW + WIDE:
        calls, out = _dispatch(rows, rows, tp_size=1, compiling=False)
        assert calls == fused, rows
        assert out == ("fused", ("applied", "normed")), rows
    assert set(NARROW + WIDE) == ast.literal_eval(
        next(
            node.value
            for node in ast.parse(_source(_MODEL), _MODEL).body
            if isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "_HC_APPLY_FUSED_ROWS"
        ).args[0]
    ), "the qualified set is exactly C1..C7"
    print(f"narrow {NARROW} + wide {WIDE}: fused, one launch pair gone")


def check_out_of_scope():
    """Everything else keeps the two adjacent calls, in their old order."""
    not_fused = ["all_reduce", "get_forward", "combine", "mix"]
    tp_checked = ["all_reduce", "get_forward", "get_parallel", "combine", "mix"]
    tracing = ["all_reduce", "combine", "mix"]
    for flag, shape, tp, compiling, expected, why in (
        (False, 16, 1, False, not_fused, "no qualified target: draft, prefill, idle"),
        (6, 6, 1, False, not_fused, "a row count nobody qualified"),
        (32, 32, 1, False, not_fused, "32 rows is not this trial"),
        (
            16,
            32,
            1,
            False,
            not_fused,
            "the launch shape is not the logical count the flag named",
        ),
        (16, 16, 2, False, tp_checked, "TP2 is MIX2-wide qualified, not this target"),
        (28, 28, 2, False, tp_checked, "same at a wide count"),
        (16, 16, 1, True, tracing, "tracing reads no context at all"),
    ):
        calls, out = _dispatch(flag, shape, tp, compiling)
        assert calls == expected, (why, calls)
        if compiling:
            assert not [c for c in calls if c.startswith("get_")], calls
        assert out == ("mixed", ("residual", "normed")), (why, out)
    # A boundary that declines after the model's own gate -- unsupported layout,
    # `SGLANG_HC_COMBINE_SPLIT=0`, a deterministic run -- falls through to the
    # same two calls, in order.
    calls, out = _dispatch(16, 16, 1, False, decline=True)
    assert calls == [*tp_checked[:3], "combine_then_mix", "combine", "mix"], calls
    assert out == ("mixed", ("residual", "normed")), out
    # Idle rows skip the all-reduce exactly as they did, fused or not.
    assert _dispatch(16, 16, 1, False, idle=True)[0] == tp_checked[1:3] + [
        "combine_then_mix"
    ], "idle skips the all-reduce, exactly as before"
    assert _dispatch(False, 16, 1, False, idle=True)[0] == not_fused[1:]
    print("out of scope: flag off, wrong rows, TP2, compiling, decline -> ordinary")


def check_fused_prologue_source():
    """What the fused branch is made of, read off the sources.

    Numerics can only be settled on the GPU, but the claims the review needs to
    check are structural, and cheap to pin here.
    """
    gate = next(
        node
        for node in ast.parse(_source(_COMBINE_PY), _COMBINE_PY).body
        if isinstance(node, ast.FunctionDef) and node.name == "hc_combine_gate"
    )
    assert [a.arg for a in gate.args.args] == [
        "normed_residual",
        "inject_weight",
        "hc_count",
        "hidden_size",
    ], "the gate interface is four args, no donor options"
    assert gate.args.defaults == [], "and no caller-supplied partials"
    body = "".join(_source(_COMBINE_PY).splitlines(True)[gate.lineno - 1 :])
    assert "(n.shape[0], _SPLIT, hc_count), dtype=torch.float32" in body, (
        "one fresh exact [rows, 8, hc] fp32 buffer, owned by the caller"
    )
    cuh = _source(_COMBINE_CUH)
    start = cuh.index("run_gate(")
    run_gate = cuh[start : cuh.index("  static void\n  run(", start)]
    assert "TensorMatcher({M, kSplit, kHcCount})" in run_gate, (
        "the partials buffer is verified to the same row count as the activations"
    )
    assert "part_rows" not in run_gate, "not a looser symbolic row count"

    hyp = _source(_HYP)
    fold = hyp[hyp.index("def combine_then_mix") :]
    fold = fold[: fold.index("gate_partials = hc_combine_gate")]
    guard = fold.index("and not _effective_deterministic_inference()")
    # The fold asks the *resolved* determinism flag: TP1's MIX2 gate reads only
    # the raw switch, and server_args resolution can leave that False while the
    # run is deterministic (`--rl-on-policy-target fsdp`).
    assert guard > fold.index("self._split_combine_ok"), "asked, and only here"
    assert guard < fold.index("and hyper_input.is_cuda"), "before any launch"
    assert "def combine_then_mix" in fold and "hc_norm_mix2_supported" in fold

    mix2 = _source(_MIX2)
    prologue = mix2[mix2.index("if FUSE_APPLY:") : mix2.index("inv_rms = tl.rsqrt")]
    assert "for ps in tl.static_range(PREV_SPLITS)" in prologue, "eight adds, in order"
    assert "a = libdevice.div_rn(two_32," in prologue, (
        "the last quotient is CUDA's correctly-rounded divide, as the split apply"
        " kernel computes it under normal (non-fast) math"
    )
    assert "sigmoid_arg = libdevice.div_rn(-total, hc_32)" in prologue, (
        "explicit fp32 operands, and the exponent's argument is rounded too"
    )
    assert (
        "a = libdevice.div_rn(two_32, one_32 + libdevice.exp(sigmoid_arg))"
        in prologue
    ), "expf on float32, not Triton's exp2 approximation"
    assert "tl.exp(" not in prologue, "Triton's own exp is a different float"
    assert prologue.index("tl.store(x_ptr") < prologue.index("x = xb.to"), (
        "the applied row is stored once, out of place, and normalised from the"
        " same bf16-rounded registers that store wrote"
    )
    whole = mix2[mix2.index("if FUSE_APPLY:") : mix2.index("w = tl.load(norm_w_ptr")]
    assert "else:\n        x = tl.load(x_ptr + base + offs" in whole, (
        "the ordinary branch is the load it always was, and the reduction and the"
        " store of `normed` are shared by both"
    )
    print("prologue source: exact gate ops, resolved determinism, bf16 store first")


def main():
    check_narrow_and_wide()
    check_out_of_scope()
    check_fused_prologue_source()
    print("OK")


if __name__ == "__main__":
    main()