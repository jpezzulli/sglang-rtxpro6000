#!/usr/bin/env python3
"""GPU check for the fused HC residual update + norm (the MIX2 K0 apply).

Manual diagnostic; not registered with CI. On an SM120 box:

    PYTHONPATH=python [QWEN_EP_HC_WIDE=1] python3 \
        test/manual/core/check_penny_hc_fusion_gpu.py --model <ckpt> \
        [--boundary inside|cross] [--rows 4,8,12,16]

Per boundary it compares the two routes over real checkpoint weights (BF16 mix
weights are quantised on CPU with ``quantize_rowwise_fp8``, as
``_ingest_rowwise_weight`` does, so only FP8 values and FP32 row scales travel
to the device):

    unfused  hc_combine_split(...) -> hc_norm_mix2(applied, ...)
    fused    hc_combine_gate(...)  -> hc_norm_mix2(resid, ..., apply_inputs=(block, partials))

``inside`` uses layer i's ATTENTION inject with layer i's MLP norm and mix
weights (i = 0..47). ``cross`` uses layer i's MLP inject with layer i+1's
ATTENTION norm and mix weights (i = 1..46: prior 0 is excluded because layer 1
carries the PLE -- ``qwen4_exp`` builds it where ``layer_id + 1`` is a PLE layer,
i.e. at zero-based layer 1 for ``ple_layer_ids = [2]`` -- and that PLE reads the
residual ahead of the mix, which interrupts the boundary; prior 47 is excluded
because there is no next layer). Every tensor is required -- a missing key or an
unexpected shape is an error, never a silently skipped layer.

``applied`` and ``normed`` must be byte-identical, compared as raw bytes so a
signed zero cannot slip through. ``mixed`` comes from K1's split-K atomics and
is not reproducible by design, so its discrepancy (unfused against itself, and
unfused against fused) is reported for judgment; only finiteness is required of
it, graph replays included. The captured sequences are checked against eager
for changed (B) and then restored (A) inputs, both arms, before any timing: a
failed check exits non-zero and times nothing.
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
from safetensors.torch import safe_open

from sglang.kernels.ops.elementwise import hc_combine
from sglang.kernels.ops.elementwise.hc_combine import hc_combine_gate, hc_combine_split
from sglang.kernels.ops.gemm.sm120_online_fp8 import quantize_rowwise_fp8
from sglang.srt.layers.hc_mix2_triton import hc_norm_mix2

HC, HS, LOWRANK = 4, 2560, 320
K = HC * HS
EPS = 1e-6
CROSS_PRIORS = tuple(range(1, 47))  # priors 1..46: 46 boundaries (no 0, see docstring)
PREFIX = "model.language_model.layers."
ERRORS: list = []


def _tensor(model_dir, weight_map, name, shape):
    shard = weight_map.get(name)
    if shard is None:
        raise KeyError(f"{name} is not in model.safetensors.index.json")
    with safe_open(str(model_dir / shard), framework="pt") as handle:
        tensor = handle.get_tensor(name)
    if tuple(tensor.shape) != shape or tensor.dtype is not torch.bfloat16:
        raise RuntimeError(
            f"{name}: {tuple(tensor.shape)} {tensor.dtype}, expected {shape} bf16"
        )
    return tensor


def _fp8_pair(model_dir, weight_map, layer, block, down):
    """One mix projection as (FP8, FP32 row scales) on the device, quantised on CPU."""
    name = f"{PREFIX}{layer}.{block}_hyper_connection.input_mix_weight_{'down' if down else 'up'}.weight"
    tensor = _tensor(
        model_dir, weight_map, name, (LOWRANK, K) if down else (K, LOWRANK)
    )
    quantised, scale = quantize_rowwise_fp8(
        tensor.cpu()
    )  # never quantise on the device
    return quantised.to("cuda"), scale.to("cuda")


def load_transitions(model_dir, boundary):
    """[(layer, inject, norm_w, w_down, s_down, w_up, s_up)] for every boundary."""
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    inside = boundary == "inside"
    out = []
    for i in range(48) if inside else CROSS_PRIORS:
        gate_block, mix_layer, mix_block = (
            "attn" if inside else "mlp",
            i if inside else i + 1,
            "mlp" if inside else "attn",
        )
        inject = _tensor(
            model_dir,
            weight_map,
            f"{PREFIX}{i}.{gate_block}_hyper_connection.block_inject_weight.weight",
            (HC, K),
        ).to("cuda")
        norm_w = _tensor(
            model_dir,
            weight_map,
            f"{PREFIX}{mix_layer}.{mix_block}_hyper_connection.hc_norm.weight",
            (K,),
        ).to("cuda")
        w_down, s_down = _fp8_pair(
            model_dir, weight_map, mix_layer, mix_block, down=True
        )
        w_up, s_up = _fp8_pair(model_dir, weight_map, mix_layer, mix_block, down=False)
        out.append((i, inject, norm_w, w_down, s_down, w_up, s_up))
    return out


class States:
    """A and B static inputs: distinct contents, kept alive, restored by copy."""

    def __init__(self, count, rows, seed=0):
        def buffers(shape):
            return [
                torch.empty(shape, dtype=torch.bfloat16, device="cuda")
                for _ in range(count)
            ]

        self.resid, self.normed, self.block = (
            buffers((rows, K)),
            buffers((rows, K)),
            buffers((rows, HS)),
        )
        generator = torch.Generator(device="cuda")
        self.states = []
        for variant in (0, 1):
            contents = []
            for i in range(count):
                generator.manual_seed(seed + 1000003 * (i + 1) + 7919 * variant)
                tensors = []
                for shape, scale in (
                    ((rows, K), 3.0),
                    ((rows, K), 1.0),
                    ((rows, HS), 0.5),
                ):
                    x = torch.randn(shape, generator=generator, device="cuda") * scale
                    # non-zero by construction: a zero could hide the gate's sign path
                    tensors.append(
                        torch.where(x == 0, torch.where(x < 0, -1e-3, 1e-3), x)
                        .bfloat16()
                        .cpu()
                    )
                contents.append(tensors)
            self.states.append(contents)
        self.apply(0)

    def apply(self, variant):
        target = torch.device("cuda")
        for slot, column in zip((self.resid, self.normed, self.block), (0, 1, 2)):
            for buffer, content in zip(
                slot, (state[column] for state in self.states[variant])
            ):
                buffer.copy_(content.to(target, non_blocking=True))


def step_unfused(trans, index, inputs):
    """Consumes hc_combine_split's own output; nothing is copied or preallocated."""
    inject, norm_w, w_down, s_down, w_up, s_up = trans[1:]
    applied = hc_combine_split(
        inputs.block[index], inputs.resid[index], inputs.normed[index], inject, HC, HS
    )
    mixed, normed = hc_norm_mix2(
        applied, norm_w, EPS, w_down, w_up, HC, HS, s_down, s_up
    )
    return applied, normed, mixed


def step_fused(trans, index, inputs):
    inject, norm_w, w_down, s_down, w_up, s_up = trans[1:]
    partials = hc_combine_gate(inputs.normed[index], inject, HC, HS)
    mixed, normed, applied = hc_norm_mix2(
        inputs.resid[index],
        norm_w,
        EPS,
        w_down,
        w_up,
        HC,
        HS,
        s_down,
        s_up,
        apply_inputs=(inputs.block[index], partials),
    )
    return applied, normed, mixed


def sequence(step, transitions, inputs):
    """One independent transition per loaded weight set, no copies between them."""
    return [step(trans, i, inputs) for i, trans in enumerate(transitions)]


def raw(tensor):
    return tensor.detach().contiguous().view(torch.uint8)


def require_bytes(a, b, label):
    x, y = raw(a), raw(b)
    if x.shape != y.shape:
        return ERRORS.append(f"{label}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
    bad = x != y
    count = int(bad.sum())
    if count:
        flat = bad.reshape(-1).nonzero(as_tuple=True)[0][:4]
        size = a.element_size()
        values = ", ".join(
            f"elem{j // size} {float(a.reshape(-1)[j // size]):+.6g} vs {float(b.reshape(-1)[j // size]):+.6g}"
            for j in flat.tolist()
        )
        ERRORS.append(f"{label}: {count}/{x.numel()} differing bytes; {values}")


def require_finite(tensor, label):
    if not bool(torch.isfinite(tensor).all()):
        ERRORS.append(
            f"{label}: {int(torch.isnan(tensor).sum())} NaN, {int(torch.isinf(tensor).sum())} Inf"
        )


def mixed_discrepancy(reference, other):
    """(differing element count, max |diff|) -- K1's atomics, so reported not asserted.

    Counted through an int16 view (the mixed tensors are BF16, same itemsize) so
    one changed element counts exactly once, not once per changed byte.
    """
    differing = int(
        (
            reference.contiguous().view(torch.int16)
            != other.contiguous().view(torch.int16)
        ).sum()
    )
    return differing, float((reference.float() - other.float()).abs().max())


def check_row_case(rows, transitions, inputs):
    print(f"\n=== rows={rows}: {len(transitions)} transitions ===")
    steps = (("unfused", step_unfused), ("fused", step_fused))
    for _, step in steps:
        for _ in range(2):  # compile and prime the allocator outside any capture
            sequence(step, transitions, inputs)
    torch.cuda.synchronize()

    inputs.apply(0)
    eager = sequence(step_unfused, transitions, inputs)
    torch.cuda.synchronize()
    # The sequence ended on the last transition, so the shared cache now holds
    # that row's partials: clone them before the gate-only call overwrites it.
    cached = hc_combine._get_partials(HC, inputs.resid[-1].device, rows)[:rows].clone()
    repeat = sequence(step_unfused, transitions, inputs)  # the atomics' own spread
    eager_fused = sequence(step_fused, transitions, inputs)
    require_bytes(
        cached,
        hc_combine_gate(inputs.normed[-1], transitions[-1][1], HC, HS),
        "gate partials, split cache vs gate-only (last layer)",
    )

    aggregates = {
        "self": [0, 0.0],
        "cross": [0, 0.0],
        "graph": [0, 0.0],
        "graph-vs-eager-unfused": [0, 0.0],
        "graph-vs-eager-fused": [0, 0.0],
    }
    for i, trans in enumerate(transitions):
        layer, u, r, f = trans[0], eager[i], repeat[i], eager_fused[i]
        for field, label in ((0, "applied"), (1, "normed")):
            require_bytes(
                u[field], f[field], f"layer {layer} {label}, unfused vs fused"
            )
        for tensor in (u[0], u[1], u[2], r[0], r[1], r[2], f[0], f[1], f[2]):
            require_finite(tensor, f"layer {layer} eager applied/normed/mixed")
        for key, a, b in (("self", u[2], r[2]), ("cross", u[2], f[2])):
            count, largest = mixed_discrepancy(a, b)
            aggregates[key][0] += count
            aggregates[key][1] = max(aggregates[key][1], largest)

    graphs = {}
    inputs.apply(0)  # the capture records the A state
    for name, step in steps:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            outputs = sequence(step, transitions, inputs)
        graphs[name] = (graph, outputs)
    torch.cuda.synchronize()

    # Changed inputs (B), then restored inputs (A): every replay is compared with
    # a fresh eager run over those same contents, and the two arms with each other.
    for state in (1, 0):
        # These three are per-state totals, reported once per state; reset them so
        # the B line is not carried into the A line. "self"/"cross" are eager
        # pre-capture totals and stay as they are.
        for key in ("graph", "graph-vs-eager-unfused", "graph-vs-eager-fused"):
            aggregates[key] = [0, 0.0]
        inputs.apply(state)
        tag_state = "AB"[state]
        fresh = {name: sequence(step, transitions, inputs) for name, step in steps}
        for name, (graph, _) in graphs.items():
            graph.replay()
        torch.cuda.synchronize()
        for i, trans in enumerate(transitions):
            for name, (graph, outputs) in graphs.items():
                for field, label in ((0, "applied"), (1, "normed")):
                    require_bytes(
                        outputs[i][field],
                        fresh[name][i][field],
                        f"rows={rows} state {tag_state} {name} {label}, replay vs eager, layer {trans[0]}",
                    )
                    require_finite(
                        outputs[i][field],
                        f"rows={rows} state {tag_state} {name} {label}, layer {trans[0]}",
                    )
                require_finite(
                    outputs[i][2],
                    f"rows={rows} state {tag_state} {name} mixed on graph, layer {trans[0]}",
                )
                require_finite(
                    fresh[name][i][2],
                    f"rows={rows} state {tag_state} {name} mixed eager reference, layer {trans[0]}",
                )
                count, largest = mixed_discrepancy(outputs[i][2], fresh[name][i][2])
                key = f"graph-vs-eager-{name}"
                aggregates[key][0] += count
                aggregates[key][1] = max(aggregates[key][1], largest)
            for field, label in ((0, "applied"), (1, "normed")):
                require_bytes(
                    graphs["unfused"][1][i][field],
                    graphs["fused"][1][i][field],
                    f"rows={rows} state {tag_state} {label}, arms on graph, layer {trans[0]}",
                )
            count, largest = mixed_discrepancy(
                graphs["unfused"][1][i][2], graphs["fused"][1][i][2]
            )
            aggregates["graph"][0] += count
            aggregates["graph"][1] = max(aggregates["graph"][1], largest)
        print(
            f"  mixed state {tag_state} (atomics, reported only): graph arms "
            f"{aggregates['graph'][0]} differing max|d|={aggregates['graph'][1]:.3e}; "
            f"graph vs eager unfused {aggregates['graph-vs-eager-unfused'][0]} differing "
            f"max|d|={aggregates['graph-vs-eager-unfused'][1]:.3e}, "
            f"fused {aggregates['graph-vs-eager-fused'][0]} differing "
            f"max|d|={aggregates['graph-vs-eager-fused'][1]:.3e}"
        )

    print(
        f"  mixed eager (atomics, reported for judgment): unfused self-repeat {aggregates['self'][0]} differing "
        f"max|d|={aggregates['self'][1]:.3e}; unfused vs fused {aggregates['cross'][0]} differing "
        f"max|d|={aggregates['cross'][1]:.3e}"
    )
    return graphs


def time_case(rows, inputs, graphs, pairs, replays):
    events = {name: (torch.cuda.Event(True), torch.cuda.Event(True)) for name in graphs}
    per_arm = {name: [] for name in graphs}
    savings = []
    for pair in range(pairs):
        # A/B in pairs of two, so each of the two measurement orderings sees the
        # same number of A and B replays; refills stay outside the event window.
        inputs.apply((pair // 2) % 2)
        for name in (("unfused", "fused") if pair % 2 == 0 else ("fused", "unfused")):
            graph, _ = graphs[name]
            start, stop = events[name]
            start.record()
            for _ in range(replays):
                graph.replay()
            stop.record()
        torch.cuda.synchronize()
        for name in graphs:
            per_arm[name].append(
                events[name][0].elapsed_time(events[name][1]) * 1000.0 / replays
            )
        savings.append(per_arm["unfused"][-1] - per_arm["fused"][-1])
    low, high = (
        sorted(savings)[: len(savings) // 2],
        sorted(savings)[(len(savings) + 1) // 2 :],
    )
    medians = {name: statistics.median(values) for name, values in per_arm.items()}
    print(
        f"  median full sequence: unfused {medians['unfused']:.2f} us, fused {medians['fused']:.2f} us"
    )
    print(
        f"  savings (unfused - fused), us/sequence: median {statistics.median(savings):+.2f}, "
        f"IQR {statistics.median(high) - statistics.median(low):.2f}, "
        f"fused faster in {sum(1 for s in savings if s > 0)}/{pairs} pairs"
    )
    return {
        name: outputs for name, (_, outputs) in graphs.items()
    }  # last replay's results


def main():
    parser = argparse.ArgumentParser(
        description="GPU check for the fused HC residual update + norm."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="checkpoint dir with model.safetensors.index.json",
    )
    parser.add_argument("--boundary", choices=("inside", "cross"), default="inside")
    parser.add_argument(
        "--rows",
        default="4,8,12,16",
        help="CSV row counts (20/24/28 need QWEN_EP_HC_WIDE)",
    )
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--replays", type=int, default=5)
    args = parser.parse_args()
    if args.pairs < 20 or args.replays < 5:
        parser.error("--pairs >= 20 and --replays >= 5")
    rows = [int(chunk) for chunk in args.rows.split(",") if chunk.strip()]
    if not rows or not all(1 <= r <= 64 for r in rows):
        parser.error("--rows: comma separated, 1..64")
    torch.manual_seed(0)

    model_dir = Path(args.model).expanduser()
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        print(f"FAIL: {index_path} not found")
        return 2
    transitions = load_transitions(model_dir, args.boundary)
    print(
        f"{len(transitions)} boundaries, boundary={args.boundary}, HC={HC} HS={HS} lowrank={LOWRANK}, eps={EPS}"
    )

    for row_count in rows:
        inputs = States(len(transitions), row_count)
        graphs = check_row_case(row_count, transitions, inputs)
        if ERRORS:
            print(f"  rows={row_count} checks FAILED: nothing is timed")
            break
        timed = time_case(row_count, inputs, graphs, args.pairs, args.replays)
        for name, outputs in timed.items():
            for i, trans in enumerate(transitions):
                for field, label in ((0, "applied"), (1, "normed"), (2, "mixed")):
                    require_finite(
                        outputs[i][field],
                        f"rows={row_count} {name} {label} after timing, layer {trans[0]}",
                    )
        del (
            timed,
            graphs,
            inputs,
            outputs,
        )  # this case's state is released before the next one
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    print(f"\n{'FAIL' if ERRORS else 'PASS'}: {len(ERRORS)} failed check(s)")
    for line in ERRORS:
        print(f"  - {line}")
    return 1 if ERRORS else 0


if __name__ == "__main__":
    raise SystemExit(main())
