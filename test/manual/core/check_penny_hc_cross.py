"""CPU-only dispatch check for the deferred MoE combine -> NEXT layer's mix fold.

Step 2 of the private TP1 fixed-W4 HC trial: the 46 direct MoE -> next-attention
boundaries. Like ``check_penny_hc_inside.py`` (step 1, the in-layer boundary) the
fused launch itself needs SM120, so what is checked here is only the decision in
front of it and the hand-off it produces, lifted out of the model source and
driven over a real 48-layer layout with tiny fakes. No torch, no Triton, no CUDA,
no stub package tree. Numerics (gate bit-exactness, the applied row, PDL) belong
to the registered tests step 1 already relies on -- this is the same
``GatedResidual.combine_then_mix`` call, issued from a different site.

    python3 test/manual/core/check_penny_hc_cross.py
"""

from __future__ import annotations

import ast
import os
import types
from typing import Optional

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../python"))
_MODEL = os.path.join(_PY, "sglang/srt/models/qwen4_exp.py")

HC, HS = 4, 2560  # the trial's layout: block width 2560, packed width 10240
PACKED = HC * HS
ROWS = 16  # C4, a qualified target-verify row count
N_LAYERS = 48
PLE_ONE_BASED = (2,)  # config.ple_layer_ids is one-based ...
PLE_LAYER = PLE_ONE_BASED[0] - 1  # ... so physical layer 1 carries the PLE
BATCH = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: False))
# The boundaries a 48-layer forward may defer: every consecutive pair except the
# one that runs into the PLE layer and the last layer's packed HC return.
ELIGIBLE = [i for i in range(N_LAYERS - 1) if i != PLE_LAYER - 1]
LIFTS = (
    "_PendingHCCombine",
    "_HC_APPLY_FUSED_ROWS",
    "_prepare_qwen4_exp_attn",
    "_postprocess_qwen4_exp_layer",
    "_hc_defer_to_next_layer",
)


def _source(path):
    with open(path) as handle:
        return handle.read()


def _lifted():
    """The shipped hand-off, its producer and its decision, as plain functions.

    Lifted verbatim out of the model file (a class body's methods become functions
    taking ``self`` first), so this drives the dispatch that ships, not a copy.
    """
    tree = ast.parse(_source(_MODEL), _MODEL)
    nodes = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if getattr(node.targets[0], "id", "") == "_HC_APPLY_FUSED_ROWS":
                nodes[node.targets[0].id] = node
        elif isinstance(node, ast.ClassDef) and node.name == "_PendingHCCombine":
            nodes[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name in LIFTS:
                    nodes.setdefault(child.name, child)
    missing = [name for name in LIFTS if name not in nodes]
    assert not missing, f"the model source no longer carries {missing}"
    return compile(ast.Module(list(nodes.values()), type_ignores=[]), _MODEL, "exec")


_LIFT = _lifted()


class _T:
    """A tensor stand-in: the dispatch reads ``shape`` and identity, nothing else."""

    def __init__(self, width, tag):
        self.shape = (ROWS, width)
        self.width = width
        self.tag = tag

    def __add__(self, other):
        return _T(self.width, f"{getattr(other, 'tag', '?')}+{self.tag}")

    def __repr__(self):
        return f"<{self.tag}:{self.width}>"


class _Calls:
    """Ordered record of what the lifted boundary launched, with its operands."""

    def __init__(self):
        self.entries = []
        self.compiling = False
        self.torch = types.SimpleNamespace(
            Tensor=object,
            cat=self._cat,
            compiler=types.SimpleNamespace(is_compiling=lambda: self.compiling),
        )

    def _cat(self, pieces, dim):
        self.add("cat")
        return _T(PACKED, "repeat")

    def add(self, name, *operands):
        self.entries.append((name,) + operands)
        return self.entries[-1]

    def clear(self):
        self.entries.clear()

    def names(self):
        return [entry[0] for entry in self.entries]


class _HC:
    """A ``GatedResidual``, reduced to the boundary methods and its split switch."""

    def __init__(self, calls, name, fused=True, split_ok=True):
        self.calls = calls
        self.name = name
        self.fused = fused
        self._split_combine_ok = split_ok

    def mix(self, hyper_input):
        self.calls.add(f"{self.name}.mix", hyper_input)
        return _T(HS, "mixed"), (hyper_input, "normed")

    def _boundary(self, method, block_output, residuals):
        self.calls.add(f"{self.name}.{method}", block_output, residuals)
        assert isinstance(residuals, tuple) and len(residuals) == 2, (
            f"{method} takes the residual pair `combine` would have taken, in order"
        )
        assert block_output.width == HS, f"{method} consumes the block, never a pack"

    def combine(self, block_output, residuals):
        self._boundary("combine", block_output, residuals)
        return _T(PACKED, "combined")

    def combine_then_mix(self, block_output, residuals, next_hc):
        self._boundary("combine_then_mix", block_output, residuals)
        if not self.fused:
            self.calls.add("declined")
            return None
        return _T(HS, "fused"), ("applied", "normed")


class _PLE:
    """Enough of a PLE layer to see whether it was handed a combined residual."""

    def __call__(self, query, forward_batch, ple_batch):
        assert query.width == PACKED, "the PLE query has to be the packed residual"
        return _T(PACKED, "ple")


def _layer(i, calls, *, ple=False, capture=False, fused=True, split_ok=True):
    return types.SimpleNamespace(
        layer_id=i,
        ple=_PLE() if ple else None,
        _is_layer_to_capture=capture,
        hc_count=HC,
        hidden_size=HS,
        attn_hyper_connection=_HC(calls, f"a{i}", fused, split_ok),
        mlp_hyper_connection=_HC(calls, f"m{i}", fused, split_ok),
    )


def _layout(calls, **kw):
    """A 48-layer backbone: alternating branches, the PLE at its real index."""
    return [_layer(i, calls, ple=(i == PLE_LAYER), **kw) for i in range(N_LAYERS)]


def _model(layers, dflash=()):
    return types.SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        hc_count=HC,
        hidden_size=HS,
        _dflash_completed_layer_ids=tuple(dflash),
    )


def _namespace(calls, flag_rows, tp_size, compiling):
    """The lifted code's own globals, with the two context reads recorded."""
    calls.compiling = compiling
    reads = []

    def get_forward():
        reads.append("forward")
        return types.SimpleNamespace(penny_m16_both=flag_rows)

    def get_parallel():
        reads.append("parallel")
        return types.SimpleNamespace(tp_size=tp_size)

    ns = {
        # Its annotations are evaluated at def time, so `torch` has to carry a
        # Tensor, a `cat` and a compiler probe, and `Optional` a subscriptable --
        # nothing more. `cat` is recorded: a block reaching the repeat is the
        # fold being missed.
        "torch": calls.torch,
        "Optional": Optional,
        "Any": object,
        "ForwardBatch": object,
        "_PLEBatch": object,
        "_get_ple_forward_mode": lambda batch: batch.forward_mode,
        "get_forward": get_forward,
        "get_parallel": get_parallel,
    }
    exec(_LIFT, ns)
    ns["_reads"] = reads
    return ns


def _walk(model, ns, diagnostics=None):
    """One forward's worth of the shipped loop; returns the layer ids that deferred.

    Every layer is driven through the lifted ``_prepare_qwen4_exp_attn`` (the
    hand-off's only consumer), the in-layer boundary step 1 already owns, and the
    lifted ``_postprocess_qwen4_exp_layer`` (its producer).
    """
    decide, produce, consume = (
        ns["_hc_defer_to_next_layer"],
        ns["_postprocess_qwen4_exp_layer"],
        ns["_prepare_qwen4_exp_attn"],
    )
    deferred, hidden, residual = [], _T(PACKED, "embed"), None
    for i, layer in enumerate(model.layers):
        defer = decide(model, i, hidden.shape[0], diagnostics)
        hidden, residual = consume(layer, hidden, residual, BATCH, ple_batch=BATCH)
        assert not isinstance(residual, ns["_PendingHCCombine"]), (
            "a hand-off is consumed by the layer it was handed to, exactly once"
        )
        hidden = layer.attn_hyper_connection.combine(hidden, residual)
        hidden, residual = layer.mlp_hyper_connection.mix(hidden)
        handoff, hidden, residual = residual, *produce(
            layer, hidden, residual, BATCH, defer
        )
        if not defer:
            assert residual is None, i
            continue
        deferred.append(i)
        assert isinstance(residual, ns["_PendingHCCombine"]), i
        assert residual.hc is layer.mlp_hyper_connection, (
            "the pending carries the layer that produced it"
        )
        assert residual.residuals == handoff, "the same pair, in the same order"
    assert not isinstance(residual, ns["_PendingHCCombine"]), "none escapes the forward"
    assert hidden.width == PACKED, "the model still returns the packed HC state"
    return deferred


def _state(model):
    return [sorted(vars(layer)) for layer in model.layers]


def check_eligible_and_disabled():
    """46 of the 47 boundaries fuse; none does once the trial's proof is missing."""
    calls = _Calls()
    model = _model(_layout(calls))
    before = _state(model)
    ns = _namespace(calls, ROWS, tp_size=1, compiling=False)
    deferred = _walk(model, ns)
    assert deferred == ELIGIBLE and len(deferred) == 46, deferred
    assert deferred == list(range(1, 47)), "layer 0 runs into the PLE at layer 1"
    assert "cat" not in calls.names(), "a deferred block is never repeated instead"
    assert _state(model) == before, "the hand-off left no state on any layer"
    for flag, tp, compiling, reads, why in (
        (False, 1, False, {"forward"}, "flag off: draft, prefill, idle, warmup"),
        (6, 1, False, {"forward"}, "a row count nobody qualified"),
        (ROWS, 2, False, {"forward", "parallel"}, "TP2 is MIX2-wide, not this target"),
        (ROWS, 1, True, set(), "tracing reads no context at all"),
    ):
        calls.clear()
        off_ns = _namespace(calls, flag, tp, compiling)
        assert _walk(model, off_ns) == [], why
        assert set(off_ns["_reads"]) == reads, (why, set(off_ns["_reads"]))
    print(f"48-layer layout: {len(deferred)} deferred when eligible, 0 when not")


def check_fused_and_declined():
    """The consumer folds the previous block into its own mix, or materializes once."""
    calls = _Calls()
    ns = _namespace(calls, ROWS, tp_size=1, compiling=False)
    produce, consume = ns["_postprocess_qwen4_exp_layer"], ns["_prepare_qwen4_exp_attn"]
    block, pair = _T(HS, "moe_out"), ("residual", "normed")
    prev, nxt = _layer(0, calls), _layer(1, calls)
    carried, pending = produce(prev, block, pair, BATCH, True)
    assert carried is block, "the block itself travels, not a pack"
    calls.clear()
    out = consume(nxt, carried, pending, BATCH, ple_batch=None)
    assert calls.entries == [("m0.combine_then_mix", block, pair)], calls.entries
    assert out[1] == ("applied", "normed"), out

    # A fold that declines -- unsupported layout, `SGLANG_HC_COMBINE_SPLIT=0`, a
    # deterministic run -- launches the ordinary combine once and then the
    # ordinary mix: the same two calls, in the same order, that this boundary
    # made before step 2 existed.
    calls.clear()
    _, pending = produce(_layer(0, calls, fused=False), block, pair, BATCH, True)
    calls.clear()
    out = consume(nxt, block, pending, BATCH, ple_batch=None)
    assert calls.names() == [
        "m0.combine_then_mix",
        "declined",
        "m0.combine",
        "a1.mix",
    ], calls.entries
    assert calls.entries[2][1:] == (block, pair), "materialized from the same operands"
    assert out[1][0].tag == "combined" and out[1][1] == "normed", out
    assert "cat" not in calls.names(), "the materialized pack is not repeated either"

    # The safety net: a PLE at the consuming layer, however it got there, is not
    # offered the fold at all -- the apply launches first and the PLE reads the
    # combined residual, as the mix did before.
    calls.clear()
    out = consume(_layer(1, calls, ple=True), block, pending, BATCH, ple_batch=BATCH)
    assert calls.names() == ["m0.combine", "a1.mix"], calls.entries
    assert calls.entries[0][1:] == (block, pair), "materialized from the same operands"
    assert out[1][0].tag == "ple+combined", out

    # And a layer entered with a plain block and no hand-off still repeats it --
    # the embedding layer's path is untouched.
    calls.clear()
    consume(nxt, block, None, BATCH, ple_batch=None)
    assert calls.names() == ["cat", "a1.mix"], calls.entries
    print(
        "hand-off: block folded once into the next mix, declined -> the old two calls"
    )


def check_exclusions():
    """Nothing that reads a completed layer's hidden state gets a block instead."""
    calls = _Calls()
    ns = _namespace(calls, ROWS, tp_size=1, compiling=False)
    decide = ns["_hc_defer_to_next_layer"]
    plain = _model(_layout(calls))

    def eligible(model, diagnostics=None):
        return [i for i in range(N_LAYERS - 1) if decide(model, i, ROWS, diagnostics)]

    assert eligible(plain) == ELIGIBLE
    # The last layer's combine is the packed HC state the model returns, which
    # NEXTN and the draft read, so it never travels: the bound is the loop's own.
    assert not decide(plain, N_LAYERS - 1, ROWS, None), "layer 47 stays packed"
    # A DFlash2 target feature reads this layer's completed output; an aux
    # capture is passed in for the layer being entered, so it excludes the
    # boundary on either side of it.
    layers = _layout(calls)
    assert eligible(_model(layers, dflash=(3,))) == [i for i in ELIGIBLE if i != 3]
    layers = _layout(calls)
    layers[10]._is_layer_to_capture = True
    assert eligible(_model(layers)) == [i for i in ELIGIBLE if i not in (9, 10)]
    # The stall diagnostics record the packed layer-entry shape, so a tracking
    # forward keeps every boundary as it was -- without being switched off for
    # it, and without a pending surviving into the forward after it.
    assert _walk(plain, ns, diagnostics=object()) == []
    assert eligible(plain, diagnostics=object()) == []
    assert _walk(plain, ns) == ELIGIBLE, "the next forward defers exactly what it did"
    # A layer whose split pair is off has no fold to hand the apply to, and a
    # block whose row count is not the count the flag named has no proof either.
    layers = _layout(calls)
    layers[7].mlp_hyper_connection._split_combine_ok = False
    off = eligible(_model(layers))
    assert 7 not in off and len(off) == 45, off
    assert not decide(plain, 1, ROWS * 2, None), "rows must match the block"
    print("exclusions: PLE, dflash, aux, diagnostics, last layer, split off, rows")


def check_branches_are_consistent():
    """Both decoder-layer branches hand the hint to the one shared producer."""
    src = _source(_MODEL)
    tree = ast.parse(src, _MODEL)
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        if cls.name not in (
            "Qwen4ExpLinearDecoderLayer",
            "Qwen4ExpAttentionDecoderLayer",
        ):
            continue
        forward = next(
            child
            for child in cls.body
            if isinstance(child, ast.FunctionDef) and child.name == "forward"
        )
        call = next(
            node
            for node in ast.walk(forward)
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "_postprocess_qwen4_exp_layer"
        )
        assert not call.keywords and len(call.args) == 4, cls.name
        assert ast.unparse(call.args[3]) == "kwargs.get('defer_hc_combine', False)", (
            f"{cls.name} must hand the loop's hint to the shared postprocess"
        )
    loop = src[src.index("for i in range(self.start_layer, self.end_layer):") :]
    loop = loop[: loop.index("_commit_ple_batch(")]
    assert loop.count("_hc_defer_to_next_layer") == 1, "one decision per transition"
    assert "defer_hc_combine=defer_hc_combine" in loop, "the loop passes the hint once"
    print("both branches and the loop: one shared hint, one decision")


def check_gate_order_and_bare_layers():
    """The gate runs before anything on the layers, so fixtures survive it.

    A capture or MTP fixture whose layers carry no hyper-connection at all is
    not a W4 candidate, and must not be reached by the candidate's own reads:
    the flag goes first, and the split switch is asked with `getattr`.
    """
    calls = _Calls()
    bare = types.SimpleNamespace(
        layers=[], start_layer=0, end_layer=N_LAYERS, _dflash_completed_layer_ids=()
    )
    for flag, tp, why in (
        (False, 1, "flag off"),
        (6, 1, "unqualified rows"),
        (ROWS, 2, "TP2"),
    ):
        ns = _namespace(_Calls(), flag, tp, False)
        assert not ns["_hc_defer_to_next_layer"](bare, 1, ROWS, None), (
            f"{why}: no layer attribute, no index read ({ns['_reads']})"
        )
        assert set(ns["_reads"]) == (
            {"forward"} if tp == 1 else {"forward", "parallel"}
        ), f"{why}: the flag is read, and TP only once the flag says candidate"
    # A candidate by the flag alone does reach the layers -- and a bare layer on
    # such a forward still declines instead of raising.
    ns = _namespace(_Calls(), ROWS, 1, False)
    try:
        ns["_hc_defer_to_next_layer"](bare, 1, ROWS, None)
    except IndexError:
        pass
    else:
        raise AssertionError("a candidate was expected to look at the layers")
    empty = types.SimpleNamespace(
        layers=[object()] * 3,
        start_layer=0,
        end_layer=N_LAYERS,
        _dflash_completed_layer_ids=(),
    )
    assert not ns["_hc_defer_to_next_layer"](empty, 1, ROWS, None), (
        "a layer with no hyper-connection has no split pair to fold into"
    )
    print("gate order: flag before layers/TP; a layer without an HC declines")


def main():
    check_eligible_and_disabled()
    check_fused_and_declined()
    check_exclusions()
    check_gate_order_and_bare_layers()
    check_branches_are_consistent()
    print("OK")


if __name__ == "__main__":
    main()
