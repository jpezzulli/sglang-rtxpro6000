"""CPU-only checks for the private C1/C2 GDN B/A projection trial.

The trial (``SGLANG_PENNY_GDN_BA_C1`` / ``SGLANG_PENNY_GDN_BA_C2``, each off
unless set, riding on the ``SGLANG_PENNY_M16_BOTH=1`` the private launcher
already sets; the launcher enables both) replaces exactly one dispatch -- the
``in_proj_ba(hidden_states)`` the CUDA dual-stream capture branch of
``Qwen3_5GatedDeltaNet._forward_input_proj`` already runs on the alt stream --
with the existing skinny BF16 GEMV ``w8a16_gemv.bf16_gemv``, and only for a
qualified fixed-W4 target verification: the logical proof from ``qwen4_exp``
(``penny_m16_both`` exactly 4 with a real 4x2560 BF16 CUDA input under C1,
exactly 8 with 8x2560 under C2; proofs never mix and shape alone never
qualifies), a dense bias-free 96x2560 BF16 projection, and TP1. 12/16-row
proofs measured changed outputs and slower, so they stay ordinary; each switch
selects only its own size, so C1 alone remains testable. What is held here:

* an eligible C1 or C2 reaches the GEMV in place of ``in_proj_ba``, with the
  caller's hidden states and the layer's own weight (no copy, no scratch
  allocated here), and returns the tensor the GEMV returned;
* ordinary routing (return ``None``, no GEMV call) for: the switches off (the
  default), no forward proof, a switch off for its own proof (isolation),
  TP2, a compile trace (and there the mutable forward flag is not even read),
  crossed proof/physical-size pairs, an ordinary 8-row batch, 12/16-row
  proofs whatever the shape, wrong geometry (3 or 5 rows, wrong width, fp32
  input, fp32 or transposed weight, non-CUDA input), a bias, and a quantized
  method;
* the report markers: an eager warmup call of either size (the GEMV runs,
  ``model_capture_mode`` covers it too) neither logs nor consumes a marker;
  the first call under a real stream capture logs that size once,
  process-wide, wording checked for its own switch, the kernel, its 4x2560
  or 8x2560 shape, and for claiming no completion or replay, and a second
  capturing call of either size stays silent; the C1 wording is unchanged;
* the source shape: the one replaced site sits inside the existing alt-stream
  ``with`` between the two stream waits, every other ``in_proj_ba`` dispatch
  (CPU fusion, AMD fused-quant variant, ordinary path) is untouched, and the
  markers are host state only -- no device tensor read, no sync.

``bf16_gemv`` numerics and CUDA-graph capture are qualified on the device and
are not claimed by this file. Standalone, not pytest::

    python3 test/manual/core/check_penny_gdn_ba_c1.py
"""

import ast
import sys
import textwrap
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[3]
SRT = REPO / "python" / "sglang" / "srt"
MODEL_SOURCE = SRT / "models" / "qwen3_5.py"
GEMV_MODULE = "sglang.srt.layers.quantization.w8a16_gemv"


class UnquantizedLinearMethod:  # stand-in for the real marker class
    pass


STATE = {}
GEMV_CALLS = []
LOGS = []
FORWARD_READS = {"n": 0}
SENTINEL = object()


def load_dispatch():
    """Bind ``_gdn_ba_c1_project`` from the model source against fake context."""
    source = MODEL_SOURCE.read_text()
    tree = ast.parse(source)
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Qwen3_5GatedDeltaNet"
    )
    fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_gdn_ba_c1_project"
    )
    lines = ast.get_source_segment(source, fn).splitlines()
    lines[0] = "    " + lines[0]
    ns = {
        "torch": torch,
        "logger": SimpleNamespace(info=LOGS.append),
        "_gdn_ba_c1_logged": False,
        "_gdn_ba_c2_logged": False,
        "envs": SimpleNamespace(
            SGLANG_PENNY_GDN_BA_C1=SimpleNamespace(
                get=lambda: STATE.get("c1", False)
            ),
            SGLANG_PENNY_GDN_BA_C2=SimpleNamespace(
                get=lambda: STATE.get("c2", False)
            ),
        ),
        "get_forward": lambda: FORWARD_READS.__setitem__(
            "n", FORWARD_READS["n"] + 1
        )
        or SimpleNamespace(penny_m16_both=STATE.get("proof", False)),
        "get_parallel": lambda: SimpleNamespace(tp_size=STATE.get("tp", 1)),
        "UnquantizedLinearMethod": UnquantizedLinearMethod,
    }
    exec(compile(textwrap.dedent("\n".join(lines)), str(MODEL_SOURCE), "exec"), ns)
    return ns["_gdn_ba_c1_project"], ns


def install_stubs():
    mod = sys.modules.setdefault(GEMV_MODULE, types.ModuleType(GEMV_MODULE))

    def bf16_gemv(x, w, *a, **k):
        GEMV_CALLS.append((x, w))
        return SENTINEL

    mod.bf16_gemv = bf16_gemv  # type: ignore[attr-defined]
    torch.compiler.is_compiling = lambda: bool(STATE.get("compiling"))
    torch.cuda.is_current_stream_capturing = lambda: bool(STATE.get("capturing"))


def t(shape, dtype=torch.bfloat16, cuda=True):
    return SimpleNamespace(shape=torch.Size(shape), dtype=dtype, is_cuda=cuda)


def layer(weight_shape=(96, 2560), bias=None, method=None):
    return SimpleNamespace(
        in_proj_ba=SimpleNamespace(
            weight=t(weight_shape),
            bias=bias,
            quant_method=method if method is not None else UnquantizedLinearMethod(),
        )
    )


def run(dispatch, hs=None, ba=None, **state):
    GEMV_CALLS.clear()
    LOGS.clear()
    STATE.clear()
    STATE.update(c1=True, proof=4, tp=1)
    STATE.update(state)
    return dispatch(ba if ba is not None else layer(),
                    hs if hs is not None else t((4, 2560)))


def check_eligible(dispatch):
    ba = layer()
    hs4 = t((4, 2560))
    assert run(dispatch, hs4, ba) is SENTINEL, "eligible C1 did not return the GEMV tensor"
    assert GEMV_CALLS == [(hs4, ba.in_proj_ba.weight)], "GEMV did not get the live input/weight"
    assert run(dispatch, hs4, ba) is SENTINEL
    hs8 = t((8, 2560))
    assert run(dispatch, hs8, ba, proof=8, c1=False, c2=True) is SENTINEL, (
        "eligible C2 did not return the GEMV tensor"
    )
    assert GEMV_CALLS == [(hs8, ba.in_proj_ba.weight)], "GEMV did not get the live input/weight"
    assert run(dispatch, hs8, ba, proof=8, c2=True) is SENTINEL, (
        "C2 with C1 also on did not reach the GEMV"
    )
    print("  eligible C1 and C2: GEMV in place of in_proj_ba, own weight, tensor returned")


def check_marker(dispatch, ns):
    ba = layer()
    hs4, hs8 = t((4, 2560)), t((8, 2560))
    run(dispatch, hs8, ba, proof=8, c2=True)  # eager warmups: GEMVs run, capture flag off
    run(dispatch, hs4, ba)
    assert GEMV_CALLS and not LOGS, "a warmup logged a marker"
    assert ns["_gdn_ba_c1_logged"] is False, "warmup consumed the C1 marker"
    assert ns["_gdn_ba_c2_logged"] is False, "warmup consumed the C2 marker"

    def wording(msg, switch, shape):
        for need in (switch, "bf16_gemv", shape, "during graph capture"):
            assert need in msg, f"marker wording lacks {need!r}: {msg}"
        for claim in ("replay", "complete", "captured"):
            assert claim not in msg, f"marker claims {claim!r}: {msg}"

    run(dispatch, hs8, ba, proof=8, c2=True, capturing=True)  # 8 captures before 4
    assert len(LOGS) == 1, "first captured C2 call did not log its marker"
    c2_log = LOGS[0]
    wording(c2_log, "SGLANG_PENNY_GDN_BA_C2", "8x2560")
    assert ns["_gdn_ba_c2_logged"] is True and ns["_gdn_ba_c1_logged"] is False, (
        "C2 capture spent the wrong marker"
    )
    run(dispatch, hs4, ba, capturing=True)
    assert len(LOGS) == 1, "first captured C1 call did not log its marker"
    wording(LOGS[0], "SGLANG_PENNY_GDN_BA_C1", "4x2560")
    assert LOGS[0] == (
        "SGLANG_PENNY_GDN_BA_C1: in_proj_ba bf16_gemv (4x2560) issued "
        "during graph capture"
    ), "the C1 marker wording changed"
    assert ns["_gdn_ba_c1_logged"] is True, "C1 capture did not spend its marker"
    run(dispatch, hs8, ba, proof=8, c2=True, capturing=True)
    assert not LOGS, "the C2 marker logged twice"
    run(dispatch, hs4, ba, capturing=True)
    assert not LOGS, "the C1 marker logged twice"
    assert ns["_gdn_ba_c2_logged"] is True, "the C1 capture spent the wrong C2 marker"
    print("  markers: warmups silent and unspent, capture logs 8 then 4 once each")


def check_rejections(dispatch):
    ba_f32w = layer()
    ba_f32w.in_proj_ba.weight = t((96, 2560), torch.float32)
    rejections = {
        "switches off (default)": dict(
            ba=layer(), hs=t((4, 2560)), c1=False
        ),
        "no forward proof (ordinary routing, incl. plain 4- and 8-row batches)": dict(
            ba=layer(), hs=t((4, 2560)), proof=False, c2=True
        ),
        "ordinary 8-row input": dict(
            ba=layer(), hs=t((8, 2560)), proof=False, c2=True
        ),
        "C2 proof with C2 switch off": dict(
            ba=layer(), hs=t((8, 2560)), proof=8
        ),
        "C1 proof with only C2 on (isolation)": dict(
            ba=layer(), hs=t((4, 2560)), c1=False, c2=True
        ),
        "crossed: C1 proof, 8 physical rows": dict(
            ba=layer(), hs=t((8, 2560)), c2=True
        ),
        "crossed: C2 proof, 4 physical rows": dict(
            ba=layer(), hs=t((4, 2560)), proof=8, c2=True
        ),
        "12-row proof with 12 physical rows": dict(
            ba=layer(), hs=t((12, 2560)), proof=12, c2=True
        ),
        "16-row proof with 16 physical rows": dict(
            ba=layer(), hs=t((16, 2560)), proof=16, c2=True
        ),
        "TP2": dict(ba=layer(), hs=t((4, 2560)), tp=2),
        "compile trace": dict(ba=layer(), hs=t((4, 2560)), compiling=True),
        "3 input rows": dict(ba=layer(), hs=t((3, 2560))),
        "5 input rows": dict(ba=layer(), hs=t((5, 2560))),
        "wrong input width": dict(ba=layer(), hs=t((4, 2561))),
        "fp32 input": dict(ba=layer(), hs=t((4, 2560), torch.float32)),
        "CPU input": dict(ba=layer(), hs=t((4, 2560), cuda=False)),
        "weight 96x2561": dict(ba=layer((96, 2561)), hs=t((4, 2560))),
        "weight 97x2560": dict(ba=layer((97, 2560)), hs=t((4, 2560))),
        "fp32 weight": dict(ba=ba_f32w, hs=t((4, 2560))),
        "has bias": dict(ba=layer(bias=t((96,))), hs=t((4, 2560))),
        "quantized method": dict(ba=layer(method=object()), hs=t((4, 2560))),
    }
    for name, kw in rejections.items():
        assert run(dispatch, **kw) is None, f"{name} reached the GEMV"
        assert not GEMV_CALLS, f"{name} launched the GEMV"
    assert not LOGS, f"{name} logged the marker"
    # under a compile trace the mutable forward flag is never read
    FORWARD_READS["n"] = 0
    run(dispatch, ba=layer(), hs=t((4, 2560)), compiling=True, c2=True)
    assert FORWARD_READS["n"] == 0, "forward flag read under torch.compile"
    print(f"  {len(rejections)} rejections: ordinary routing, GEMV never launched")


def check_source_shape():
    text = MODEL_SOURCE.read_text()
    # The whole alt-stream block, exactly once: same waits, same ordering, same
    # split, the fallback is the untouched ordinary dispatch.
    block = (
        "            with torch.cuda.stream(self.alt_stream):\n"
        "                projected_states_ba = self._gdn_ba_c1_project(hidden_states)\n"
        "                if projected_states_ba is None:\n"
        "                    projected_states_ba, _ = self.in_proj_ba(hidden_states)\n"
        "            current_stream.wait_stream(self.alt_stream)\n"
    )
    assert text.count(block) == 1, "the trial is not hooked into the alt-stream block once"
    assert text.count("self._gdn_ba_c1_project(hidden_states)") == 1
    assert text.count("projected_states_ba, _ = self.in_proj_ba(hidden_states)") == 2
    assert text.count("projected_states_ba, _ = self.in_proj_ba(hs_bf16)") == 2
    # The two ``hidden_states`` dispatches left: the guarded fallback in the
    # alt-stream block and the ordinary else-branch; the AMD variant's two
    # ``hs_bf16`` sites never see the trial.
    assert "torch.cuda.is_current_stream_capturing()" in text
    fn_src = ast.get_source_segment(
        text,
        next(
            n
            for cls in ast.parse(text).body
            if isinstance(cls, ast.ClassDef) and cls.name == "Qwen3_5GatedDeltaNet"
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_gdn_ba_c1_project"
        ),
    )
    assert not any(s in fn_src for s in (".item()", "synchronize(", ".cpu()")), (
        "the trial reads or syncs the device"
    )
    # Both switches are private, declared off, and note their M16 dependency.
    env_src = (SRT / "environ.py").read_text()
    assert "SGLANG_PENNY_GDN_BA_C1 = EnvBool(False)" in env_src
    assert "SGLANG_PENNY_GDN_BA_C2 = EnvBool(False)" in env_src
    c1_block = env_src[env_src.index("Private dev trial: during the Flash-Next"):]
    assert "SGLANG_PENNY_M16_BOTH=1" in c1_block[:800], "M16 dependency not noted"
    c2_at = env_src.index("SGLANG_PENNY_GDN_BA_C2 = EnvBool(False)")
    c2_block = env_src[env_src.rindex("Private dev trial", 0, c2_at):c2_at]
    assert "SGLANG_PENNY_M16_BOTH=1" in c2_block, "C2 M16 dependency not noted"
    assert "launcher" in c2_block, "C2 launcher dependency not noted"
    print("  source: GEMV call sits in the alt-stream block, waits and splits untouched")


def main():
    install_stubs()
    dispatch, ns = load_dispatch()
    check_eligible(dispatch)
    check_marker(dispatch, ns)
    check_rejections(dispatch)
    check_source_shape()
    print("OK: penny GDN B/A C1 dispatch checks passed")


if __name__ == "__main__":
    main()