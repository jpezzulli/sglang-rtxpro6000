#!/usr/bin/env python3
"""Standalone GPU screen of the two low-rank HC MIX2 projections (K1 down, K2 up).

Manual experiment; not registered with CI, changes nothing in serving. On the
SM120 box, from this directory:

    PYTHONPATH=python SGLANG_TRITON_PDL=1 QWEN_EP_HC_WIDE=1 python3 \
        test/manual/core/check_penny_hc_projection_gpu.py --model <ckpt> \
        --rows 4,8,12,16,20,24,28 [--proj k1|k2] [--only SUBSTR,SUBSTR]

It measures the two projections the fused MIX2 launch still runs at the pinned
geometry -- ``_hc_down_kernel`` (K1) and ``_hc_up_kernel`` (K2) -- one at a time,
over the 48 distinct FP8 weight pairs (and their FP32 row scales) that
``check_penny_hc_fusion_gpu.load_transitions(model_dir, "inside")`` reads from the
real checkpoint, on that module's own ``States`` BF16 rows. Every activation buffer
is allocated before capture and shared by every arm, so a captured graph performs no
allocation and no new memory pool appears. Each arm is ONE graph holding all 48
projections at one geometry; arms are replayed against the arm at the existing
launcher's geometry (``hillclimb_hc_wide.GEOM[16/32]``, which for 1..16 rows is the
resident ``hc_norm_mix2`` launch -- asserted below), 24 pairs x 6 replays, arm order
alternated per pair, CUDA events around the replays only and every check outside the
event windows.

What varies and what does not:
  * K1 holds ``BLOCK_K=128`` and ``BLOCK_G=4``, so the k-split grouping -- the set of
    partials the atomics sum, and the order they are summed in -- is the same in
    every arm; ``BLOCK_N``, ``num_warps`` and ``NUM_STAGES`` vary.
  * K2 holds ``BLOCK_R=64``, so the whole r reduction of a column stays one
    ``tl.dot`` chain in one order; ``BLOCK_J``, ``num_warps`` and ``NUM_STAGES``
    vary. (``BLOCK_J`` is the pre-flatten column tile: the dot's N is ``HC *
    BLOCK_J``, so ``J=8`` is really N=32, the smallest tile worth a look and the
    reason it sits last on the list.)
  * ``K``/``HS``/``LOWRANK``/``inv_hc`` are either the runtime ints the launcher
    passes (``dyn``) or the 10240/2560/320/0.25 compile-time constants that the thin
    ``_k1``/``_k2`` wrappers hand to the very same kernel bodies, in the same
    positional order (``static``). Those two wrappers are the only new device-side
    code here: no math, no copy, no reordering, and the PDL waits, the at-exit form
    and ``launch_pdl`` are carried through untouched.
  * ``num_rows`` stays a runtime argument everywhere and ``ROWS`` stays the
    launcher's own 16/32 padding, so no arm is a batch-size claim.

K1's workspace is cleared by the real K0 inside every K1 graph, so no arm accumulates
atomics across repeats and every K1 number carries the same clear. K1's ``t_raw`` is
FP32 atomics and is not reproducible by design, so its disagreement with the
reference arm is printed next to the reference's own ordinary self-repeat spread, the
only yardstick that means anything for it -- and it is also the gate: any arm whose
graph-vs-eager max|diff| (changed or restored input) or combined replay-vs-reference
max|diff| -- including the reference's own A/B/vs, measured once its spread and
both-state peak are known, before it is used as a baseline -- exceeds
``max(8 * reference self-repeat maxabs, 1e-5 * reference absolute peak, 1e-7)`` is a
grossly wrong finite output and is rejected before it is timed; a failed reference
skips its whole case. K2 is fed one frozen set of real K1 output
(the K0/K1 pair above, on the same rows, non-zero, checked) with the same contents for
every arm, and with ``BLOCK_R`` fixed, so a K2 output is *required* to be
byte-identical across arms and across replays: any byte difference is reported as a
failure of that arm, not as noise. For both projections the arm's *input* bytes are
compared with the reference arm's, which is what makes each comparison an
input-identical one. Non-finite output is always a failure.

Changing (B) and then restored (A) inputs are replayed and compared with a fresh eager
run over those same contents, for every arm, before anything is timed, and every
output (reference or candidate, eager, self-repeat or replayed) must be finite. Each
untimed eager run and correctness replay first fills its live output buffer with NaN,
so a stale previous-arm output cannot pose as this run's write (for K1 the poisoned
``t_raw`` doubles as the proof that K0 cleared it). Every arm is compared against the
reference on *both* input states -- the two comparisons aggregate into ``vs`` and
``in`` -- so neither state can hide an arm that only read or wrote one of them; the
refills are plain copies, outside the captured region and outside the event window. A variant that
fails to build or run, is non-finite, or misses its check -- byte-exact for K2, within
the atomic-noise gate for K1 -- is marked FAILED, skips its timing, and makes the run
exit nonzero; the case's surviving variants are still measured, but a failed reference
arm skips its whole case. A ``--only`` filter that matches nothing is a failure too,
not a silent pass.
``--only`` takes comma-separated substrings of the printed per-arm key
(``rows=16 k1 N=32 w=4 s=4 static``) so one row count or one arm can be examined
alone; the reference arm of a case that runs is always included, being the paired
baseline. Above 32 rows the 64-row bucket moves ``BLOCK_G`` and ``BLOCK_R`` themselves,
which is this screen's held geometry, so it is out of scope here.
"""

import argparse
import os
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The weights, the rows and the byte-level comparison come from the adjacent boundary
# diagnostic, so the two screens cannot disagree about the input.
from check_penny_hc_fusion_gpu import (  # noqa: E402
    EPS,
    HC,
    HS,
    LOWRANK,
    K,
    States,
    load_transitions,
    raw,
)

from sglang.kernels.triton_pdl import PDL, pdl_at_exit  # noqa: E402
from sglang.srt.layers.hc_mix2_triton import (  # noqa: E402
    _FP8_BLOCK_G,
    _FP8_BLOCK_J,
    _FP8_BLOCK_K,
    _FP8_BLOCK_N,
    _FP8_BLOCK_R,
    _FP8_DOWN_STAGES,
    _FP8_DOWN_WARPS,
    _FP8_UP_STAGES,
    _FP8_UP_WARPS,
    _STATS_BLOCK,
    _STATS_WARPS,
    _apply_prologue,
    _hc_branch_stats_kernel,
    _hc_down_kernel,
    _hc_up_kernel,
    _hillclimb_hc_wide,
)
from sglang.srt.layers.hillclimb_hc_wide import GEOM, rows_bucket  # noqa: E402

# Held by every arm of this screen, whatever tile it runs: K1's k-split grouping and
# K2's r-blocking are the resident launch's.
BLOCK_K, BLOCK_G, BLOCK_R = _FP8_BLOCK_K, _FP8_BLOCK_G, _FP8_BLOCK_R
# ((BLOCK_N|BLOCK_J, warps, stages), static). The reference tile is prepended at run
# time from GEOM[bucket]; for 1..16 rows these first entries are exactly it.
K1_TILES = ((64, 8, 4), (64, 4, 4), (32, 8, 4), (32, 4, 4), (64, 8, 3), (32, 4, 2))
K2_TILES = ((16, 4, 4), (16, 8, 4), (32, 4, 4), (32, 8, 4), (16, 4, 2), (8, 4, 4))
ERRORS: list = []
FAILED: list = []
CHECKED: list = []
AT_EXIT = False  # main() asks the device; see triton_pdl.pdl_at_exit


@triton.jit
def _k1(
    w_down_ptr,
    normed_ptr,
    t_raw_ptr,
    s_down_ptr,
    num_rows,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
    PDL_AT_EXIT: tl.constexpr,
):
    """K1 with its dimensions as literals. The same body, nothing else changed."""
    _hc_down_kernel(
        w_down_ptr,
        normed_ptr,
        t_raw_ptr,
        s_down_ptr,
        num_rows,
        10240,
        320,
        ROWS=ROWS,
        BLOCK_N=BLOCK_N,
        BLOCK_K=128,
        BLOCK_G=4,
        NUM_STAGES=NUM_STAGES,
        USE_PDL=USE_PDL,
        PDL_AT_EXIT=PDL_AT_EXIT,
    )


@triton.jit
def _k2(
    normed_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    s_up_ptr,
    num_rows,
    ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
    PDL_AT_EXIT: tl.constexpr,
):
    """K2 with its dimensions as literals. The same body, nothing else changed."""
    _hc_up_kernel(
        normed_ptr,
        w_up_ptr,
        t_raw_ptr,
        out_ptr,
        s_up_ptr,
        num_rows,
        10240,
        2560,
        320,
        0.25,
        ROWS=ROWS,
        HC=4,
        BLOCK_J=BLOCK_J,
        BLOCK_R=64,
        NUM_STAGES=NUM_STAGES,
        USE_PDL=USE_PDL,
        PDL_AT_EXIT=PDL_AT_EXIT,
    )


def geometry(rows):
    """(down, up, ROWS padding) of the launch this row count actually gets."""
    bucket = rows_bucket(rows)
    if bucket == 64:
        raise SystemExit(
            f"--rows {rows}: the 64-row bucket splits k by 2 and r by 32, so it is"
            " not the grouping this screen holds fixed"
        )
    down, up = GEOM[bucket]["down"], GEOM[bucket]["up"]
    if bucket == 16:
        assert down == (
            _FP8_BLOCK_N,
            _FP8_BLOCK_K,
            _FP8_BLOCK_G,
            _FP8_DOWN_WARPS,
            _FP8_DOWN_STAGES,
        ) and up == (
            _FP8_BLOCK_J,
            _FP8_BLOCK_R,
            _FP8_UP_WARPS,
            _FP8_UP_STAGES,
        ), "the resident 1..16-row launch is no longer GEOM[16]"
    assert down[1] == BLOCK_K and down[2] == BLOCK_G and up[1] == BLOCK_R
    return down, up, max(16, bucket)


def arm_id(proj, arm):
    tile, static = arm
    return (
        f"{'N' if proj == 'k1' else 'J'}={tile[0]} w={tile[1]} s={tile[2]}"
        f" {'static' if static else 'dyn'}"
    )


def arm_set(tiles, ref_tile):
    """Reference arm first, then that tile static, then the alternate tiles.

    One dynamic alternate is included too, so the static/dynamic difference can be
    read at a tile other than the reference's. Deduplicated, because at the 32-row
    bucket the reference tile is one of the alternates.
    """
    other = next(t for t in tiles if t != ref_tile)
    out = []
    for arm in (
        [(ref_tile, False), (ref_tile, True)]
        + [(t, True) for t in tiles if t != ref_tile]
        + [(other, False)]
    ):
        if arm not in out:
            out.append(arm)
    return out


class Buffers:
    """One set of preallocated activations per layer, shared by every arm.

    Shapes are the launcher's: ``normed``/``mixed`` are the real BF16 outputs at
    ``rows``, ``t_raw`` is FP32 and padded to the ``ROWS`` the kernel is told about, so
    the padding rows exist and are simply never read (K1's atomic and K2's load are
    both masked to ``num_rows``). Nothing here is allocated during a capture.
    """

    def __init__(self, count, rows, rp):
        blank = lambda shape, dtype: [
            torch.empty(shape, dtype=dtype, device="cuda") for _ in range(count)
        ]
        self.normed = blank((rows, K), torch.bfloat16)
        self.t_raw = blank((rp, LOWRANK), torch.float32)
        self.mixed = blank((rows, HS), torch.bfloat16)
        for t in self.t_raw:
            t.zero_()  # so an unread padding row holds defined bytes, not stale ones


def launch_k0(x, norm_w, normed, t_raw, rows):
    """K0 as both launchers launch it: the normed row and the clear of t_raw.

    No apply prologue -- ``_apply_prologue(None, ...)`` hands the three apply operands
    back as aliases of ``x``, and ``FUSE_APPLY=False`` leaves them untraced -- plus the
    resident launcher's own ``ZERO_BLOCK``, ``num_warps`` and PDL arguments. Being in
    every K1 graph puts the clear in every K1 number, and keeps the graph free of a
    separate memset node exactly as serving does.
    """
    num_tasks, zero_span = rows * HC, rows * LOWRANK
    x_for_k0, resid, block, part, fuse, splits, _ = _apply_prologue(None, x, HS)
    _hc_branch_stats_kernel[(num_tasks,)](
        x_for_k0,
        norm_w,
        normed,
        t_raw,
        num_tasks,
        zero_span,
        K,
        HS,
        EPS,
        resid,
        block,
        part,
        HC=HC,
        BLOCK_S=_STATS_BLOCK,
        ZERO_BLOCK=max(64, triton.next_power_of_2(zero_span // num_tasks)),
        FUSE_APPLY=fuse,
        PREV_SPLITS=splits,
        USE_PDL=PDL,
        PDL_AT_EXIT=AT_EXIT,
        launch_pdl=PDL,
        num_warps=_STATS_WARPS,
    )


def launch_k1(arm, trans, normed, t_raw, rows, rp):
    """K1 at one tile, its dimensions either runtime (dyn) or literals (static)."""
    (bn, warps, stages), static = arm
    w_down, s_down = trans[3], trans[4]
    grid = (K // (BLOCK_K * BLOCK_G), triton.cdiv(LOWRANK, bn))
    if static:
        _k1[grid](
            w_down,
            normed,
            t_raw,
            s_down,
            rows,
            ROWS=rp,
            BLOCK_N=bn,
            NUM_STAGES=stages,
            USE_PDL=PDL,
            PDL_AT_EXIT=AT_EXIT,
            launch_pdl=PDL,
            num_warps=warps,
        )
    else:
        _hc_down_kernel[grid](
            w_down,
            normed,
            t_raw,
            s_down,
            rows,
            K,
            LOWRANK,
            ROWS=rp,
            BLOCK_N=bn,
            BLOCK_K=BLOCK_K,
            BLOCK_G=BLOCK_G,
            NUM_STAGES=stages,
            USE_PDL=PDL,
            PDL_AT_EXIT=AT_EXIT,
            launch_pdl=PDL,
            num_warps=warps,
        )


def launch_k2(arm, trans, normed, t_raw, mixed, rows, rp):
    """K2 at one tile, its dimensions either runtime (dyn) or literals (static)."""
    (bj, warps, stages), static = arm
    w_up, s_up = trans[5], trans[6]
    grid = (triton.cdiv(HS, bj),)
    if static:
        _k2[grid](
            normed,
            w_up,
            t_raw,
            mixed,
            s_up,
            rows,
            ROWS=rp,
            BLOCK_J=bj,
            NUM_STAGES=stages,
            USE_PDL=PDL,
            PDL_AT_EXIT=AT_EXIT,
            launch_pdl=PDL,
            num_warps=warps,
        )
    else:
        _hc_up_kernel[grid](
            normed,
            w_up,
            t_raw,
            mixed,
            s_up,
            rows,
            K,
            HS,
            LOWRANK,
            1.0 / HC,
            ROWS=rp,
            HC=HC,
            BLOCK_J=bj,
            BLOCK_R=BLOCK_R,
            NUM_STAGES=stages,
            USE_PDL=PDL,
            PDL_AT_EXIT=AT_EXIT,
            launch_pdl=PDL,
            num_warps=warps,
        )


def k1_sequence(arm, transitions, bufs, inputs, rows, rp):
    """K0 (norm + clear) then K1, over all 48 distinct weight pairs."""
    for i, trans in enumerate(transitions):
        launch_k0(inputs.resid[i], trans[2], bufs.normed[i], bufs.t_raw[i], rows)
        launch_k1(arm, trans, bufs.normed[i], bufs.t_raw[i], rows, rp)


def k2_sequence(arm, transitions, bufs, rows, rp):
    """K2 alone over all 48 pairs: t_raw and normed are frozen inputs."""
    for i, trans in enumerate(transitions):
        launch_k2(arm, trans, bufs.normed[i], bufs.t_raw[i], bufs.mixed[i], rows, rp)


def reference_tile(proj, down, up):
    """The tile of the existing launcher for this projection, as an arm."""
    return (
        ((down[0], down[3], down[4]), False)
        if proj == "k1"
        else ((up[0], up[2], up[3]), False)
    )


def freeze_k2_inputs(transitions, bufs, inputs, rows, rp, down, up):
    """{state: [(normed, t_raw[:rows])]}, real K1 output, for the K2 arms to read.

    One K0+K1 pass at the reference geometry per input state, then a copy. The two
    states are what lets a K2 replay see changed and then restored inputs the way a
    K1 replay does, with the same contents for every arm.
    """
    ref = reference_tile("k1", down, up)
    frozen = {}
    for state in (0, 1):
        inputs.apply(state)
        k1_sequence(ref, transitions, bufs, inputs, rows, rp)
        torch.cuda.synchronize()
        frozen[state] = [
            (n.clone(), t[:rows].clone()) for n, t in zip(bufs.normed, bufs.t_raw)
        ]
    return frozen


def load_k2_inputs(frozen, state, bufs, rows):
    """Refill a K2 graph's inputs from one frozen state (a copy, never captured)."""
    for i, (normed, t_raw) in enumerate(frozen[state]):
        bufs.normed[i].copy_(normed)
        bufs.t_raw[i][:rows].copy_(t_raw)


def outputs_of(proj, bufs, rows):
    """The live contents of the output one arm's sequence produced.

    K1's ``t_raw`` is sliced to the real rows: the padding the launcher asks for holds
    bytes no kernel ever writes, so comparing it would only compare uninitialized
    memory. K2's ``mixed`` is allocated at ``rows`` and needs no slice.
    """
    return [t[:rows] for t in bufs.t_raw] if proj == "k1" else list(bufs.mixed)


def inputs_of(bufs, proj, rows):
    """Cloned snapshot of what an arm read, so an arm can be shown to have read the
    same bytes as the reference arm (and, for K2, that its replay wrote nothing)."""
    return [n.clone() for n in bufs.normed] + (
        [] if proj == "k1" else [t[:rows].clone() for t in bufs.t_raw]
    )


def diff_layers(a, b, as_bytes):
    """(differing count, max |diff|) over per-layer tensors.

    Counted in *bytes* for the BF16 tensors -- compared raw, so a signed zero cannot
    slip through -- and in elements for K1's FP32 atomic sums, so one changed value
    counts once however many bits moved.
    """
    count, largest = 0, 0.0
    for x, y in zip(a, b):
        largest = max(largest, float((x.float() - y.float()).abs().max()))
        if as_bytes:
            u, v = raw(x), raw(y)
            if u.shape != v.shape:
                ERRORS.append(f"parity: shape {tuple(u.shape)} vs {tuple(v.shape)}")
                continue
            count += int((u != v).sum())
        else:
            count += int((x != y).sum())
    return count, largest


def require_finite(layers, label):
    for i, tensor in enumerate(layers):
        if not bool(torch.isfinite(tensor).all()):
            ERRORS.append(
                f"{label} layer {i}: {int(torch.isnan(tensor).sum())} NaN, "
                f"{int(torch.isinf(tensor).sum())} Inf"
            )


def poison(proj, bufs, rows):
    """NaN-fill the live output buffers immediately before an untimed check run.

    The buffers are shared by every arm, so without this a stale output could match
    the reference while this arm wrote nothing. K1 poisons ``t_raw[:rows]`` too: K0
    clears it anyway, so a surviving NaN means the clear did not happen. Never called
    inside a capture or a timing loop.
    """
    for tensor in bufs.t_raw if proj == "k1" else bufs.mixed:
        (tensor[:rows] if proj == "k1" else tensor).fill_(float("nan"))


def gate(key, stats, field, limit):
    """Reject a finite K1 output the atomics cannot explain, before it is timed.

    The limit comes from the reference arm's own spread and absolute peak; 20 k-split
    FP32 atomic partial sums reorder by rounding steps, never by more.
    """
    if stats[field][1] > limit:
        ERRORS.append(
            f"{key} {field}: max|d|={stats[field][1]:.1e} over the {limit:.1e} that"
            f" {K // (BLOCK_K * BLOCK_G)} FP32 atomic partial sums could explain"
        )


def require_exact(proj, key, stats):
    """K2 has no atomic order to lose, and no arm may read a different input: exact.

    K1's parity fields are FP32 atomics and are reported, not asserted; its ``in`` is
    the BF16 row K0 wrote, which has to be the reference arm's bytes for the comparison
    to mean anything.
    """
    for field, value in stats.items():
        if field == "error" or value is None:
            continue
        if (field == "in" or proj == "k2") and value[0]:
            ERRORS.append(
                f"{key} {field}: {value[0]} differing"
                f"{' bytes' if proj == 'k2' or field == 'in' else ''},"
                f" max|d|={value[1]:.1e}"
                f"{', but every arm reads the same input' if field == 'in' else ''}"
            )


def check_arm(
    proj, arm, transitions, bufs, inputs, apply_state, rows, rp, ref_out, ref_in
):
    """Correctness of one arm: eager A/B and a self-repeat, then A/B graph replays.

    Returns ``(stats, graph, reference)``, or ``(stats, None, None)`` if the arm failed
    to build or run -- reported, never counted as a pass. Every run and replay below
    is untimed and poisoned first. ``stats`` carries:

      ``A``/``B``  the graph replay against a fresh eager run over those same contents,
      ``self``     the arm's own second eager run at unchanged inputs, which is the
                   ordinary self-repeat spread of K1's FP32 atomic sums,
      ``vs``       this arm's A and B replays against the reference arm's same-state
                   outputs, the two comparisons aggregated into one count and max,
      ``in``       the bytes by which this arm's inputs, both states, differ from the
                   reference arm's, which for K2 also says the replays wrote nothing
                   of their inputs.

    ``reference`` is this arm's (A out, B out, A in, B in): the reference arm hands
    both input states' snapshots to every arm that comes after it, so each is checked
    against the reference on identical frozen contents in both states.
    """
    is_up = proj == "k2"
    as_bytes = is_up  # K2's output is BF16, so compare bytes; K1's is FP32

    def run():
        if is_up:
            k2_sequence(arm, transitions, bufs, rows, rp)
        else:
            k1_sequence(arm, transitions, bufs, inputs, rows, rp)

    def out():
        return outputs_of(proj, bufs, rows)

    stats = {k: None for k in ("error", "A", "B", "self", "vs", "in")}
    try:
        for _ in range(2):  # compile and prime the allocator outside any capture
            apply_state(0)
            run()
        torch.cuda.synchronize()
        poison(proj, bufs, rows)
        apply_state(0)
        run()
        eager_a = [t.clone() for t in out()]
        require_finite(eager_a, f"rows={rows} {arm_id(proj, arm)} eager A")
        poison(proj, bufs, rows)
        run()
        require_finite(out(), f"rows={rows} {arm_id(proj, arm)} eager self-repeat")
        stats["self"] = diff_layers(eager_a, out(), as_bytes)
        poison(proj, bufs, rows)
        apply_state(1)
        run()
        eager_b = [t.clone() for t in out()]
        require_finite(eager_b, f"rows={rows} {arm_id(proj, arm)} eager B")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            run()
        torch.cuda.synchronize()
        poison(proj, bufs, rows)
        apply_state(1)
        graph.replay()
        torch.cuda.synchronize()
        require_finite(out(), f"rows={rows} {arm_id(proj, arm)} replay B")
        replay_b, in_b = [t.clone() for t in out()], inputs_of(bufs, proj, rows)
        stats["B"] = diff_layers(eager_b, replay_b, as_bytes)
        poison(proj, bufs, rows)
        apply_state(0)
        graph.replay()
        torch.cuda.synchronize()
        require_finite(out(), f"rows={rows} {arm_id(proj, arm)} replay A")
        replay_a, in_a = [t.clone() for t in out()], inputs_of(bufs, proj, rows)
        stats["A"] = diff_layers(eager_a, replay_a, as_bytes)
        stats["in"] = (
            diff_layers(ref_in[0] + ref_in[1], in_a + in_b, True)
            if ref_in
            else (0, 0.0)
        )
        stats["vs"] = (
            diff_layers(ref_out[0] + ref_out[1], replay_a + replay_b, as_bytes)
            if ref_out
            else (0, 0.0)
        )
        reference = (replay_a, replay_b, in_a, in_b)
    except Exception as exc:  # a bad tile is a result, not a pass
        torch.cuda.synchronize()
        stats["error"] = f"{type(exc).__name__}: {exc}"
        graph, reference = None, None
    return stats, graph, reference


def time_arm(graph, ref_graph, pairs, replays):
    """Candidate and reference timed in the same pair, arm order flipped per pair.

    Nothing touches the inputs between pairs -- K0 clears ``t_raw`` inside the K1 graph,
    K2's inputs are frozen and its graph writes only ``mixed`` -- so there is no refill
    in the loop and nothing between an event and its stop but replays.
    """
    events = {slot: (torch.cuda.Event(True), torch.cuda.Event(True)) for slot in (0, 1)}
    base, cand, savings = [], [], []
    for pair in range(pairs):
        order = (
            ((0, ref_graph), (1, graph))
            if pair % 2 == 0
            else ((1, graph), (0, ref_graph))
        )
        for slot, arm_graph in order:
            start, stop = events[slot]
            start.record()
            for _ in range(replays):
                arm_graph.replay()
            stop.record()
        torch.cuda.synchronize()
        timed = {
            slot: events[slot][0].elapsed_time(events[slot][1]) * 1000.0 / replays
            for slot in (0, 1)
        }
        base.append(timed[0])
        cand.append(timed[1])
        savings.append(timed[0] - timed[1])
    low, high = sorted(savings)[: pairs // 2], sorted(savings)[(pairs + 1) // 2 :]
    return {
        "base": statistics.median(base),
        "cand": statistics.median(cand),
        "saved": statistics.median(savings),
        "iqr": statistics.median(high) - statistics.median(low),
        "faster": sum(1 for s in savings if s > 0),
    }


def print_arm(proj, arm, stats, timing, coverage, index, total, pairs):
    tile = arm[0]
    grid = (
        f"{K // (BLOCK_K * BLOCK_G)}x{triton.cdiv(LOWRANK, tile[0])}"
        if proj == "k1"
        else str(triton.cdiv(HS, tile[0]))
    )
    head = f"  [{index}/{total}] {arm_id(proj, arm):<22} grid {grid:<6}"
    if stats["error"]:
        print(f"{head} FAILED")
        print(f"          {stats['error']}")

    def parity(field):
        value = stats[field]
        if not value:
            return f" {field} not run"
        # ``in`` spans the normed row and (for K2) the frozen t_raw as well, whose
        # byte total is not the output's, so it is printed as a bare count. ``vs``
        # aggregates both input states, so its denominator is twice the output's.
        total = "" if field == "in" else f"/{coverage * (2 if field == 'vs' else 1)}"
        return f" {field} {value[0]:>9}{total} {value[1]:.1e}"

    print(
        f"{head} parity"
        + parity("A")
        + parity("B")
        + parity("self")
        + parity("vs")
        + parity("in")
    )
    if stats["error"] or timing is None:  # a failed variant is marked, never timed
        return
    if timing.pop("reference"):
        print(f"          reference median {timing['cand']:.2f} us/sequence")
        return
    print(
        f"          baseline {timing['base']:.2f} us  candidate {timing['cand']:.2f} us"
        f"  paired median saved {timing['saved']:+.2f} us  IQR {timing['iqr']:.2f}"
        f"  candidate faster in {timing['faster']}/{pairs} pairs"
    )


def screen(proj, transitions, rows, rp, down, up, pairs, replays, only):
    """One projection at one row count: every selected arm checked, then timed."""
    ref = reference_tile(proj, down, up)
    arms = arm_set(K1_TILES if proj == "k1" else K2_TILES, ref[0])
    keys = [f"rows={rows} {proj} {arm_id(proj, a)}" for a in arms]
    selected = [
        i for i, key in enumerate(keys) if not only or any(c in key for c in only)
    ]
    if not selected:
        print(f"\n=== rows={rows} {proj.upper()}: no arm matched --only")
        return
    if 0 not in selected:  # the reference arm is the paired baseline of every other
        selected.insert(0, 0)
    print(
        f"\n=== rows={rows} {proj.upper()}: {len(transitions)} weight pairs, ROWS={rp},"
        f" held BLOCK_K={BLOCK_K} BLOCK_G={BLOCK_G} BLOCK_R={BLOCK_R},"
        f" reference {arm_id(proj, ref)}"
    )

    inputs = States(len(transitions), rows)
    bufs = Buffers(len(transitions), rows, rp)
    if proj == "k1":
        apply_state, frozen = inputs.apply, None
        print(
            f"  input: K0 over States.resid {len(transitions)}x{rows}x{K} bf16 ->"
            f" normed, t_raw {len(transitions)}x{rp}x{LOWRANK} fp32 cleared by K0"
            f" inside every arm, FP32 row scales, eps={EPS}"
        )
    else:
        frozen = freeze_k2_inputs(transitions, bufs, inputs, rows, rp, down, up)
        require_finite(
            [t for state in (0, 1) for tensors in frozen[state] for t in tensors],
            f"rows={rows} {proj} frozen K1 output, both input states",
        )
        apply_state = lambda state, frozen=frozen, bufs=bufs: load_k2_inputs(
            frozen, state, bufs, rows
        )
        zeros = sum(int((t == 0).sum()) for _, t in frozen[0])
        print(
            f"  input: frozen K1 t_raw {len(transitions)}x{rows}x{LOWRANK} fp32,"
            f" {zeros} exact zeros of {len(transitions) * rows * LOWRANK} elements, and"
            f" the normed rows they came from, the same contents for every arm;"
            f" FP32 row scales, eps={EPS}"
        )
    # K1's normed is uninitialized until its first pass, and a BF16 NaN can be any
    # bit pattern, so the inputs are checked after an arm has written them (and
    # again after timing) rather than here.
    coverage = len(transitions) * rows * (LOWRANK if proj == "k1" else HS * 2)

    ref_out, ref_in, ref_graph, checked = None, None, None, []
    limit = None  # K1's atomic-noise gate, set once the reference arm has run
    for index in selected:
        mark = len(ERRORS)
        stats, graph, reference = check_arm(
            proj,
            arms[index],
            transitions,
            bufs,
            inputs,
            apply_state,
            rows,
            rp,
            ref_out,
            ref_in,
        )
        CHECKED.append(keys[index])
        if index == 0 and not stats["error"] and proj == "k1":
            # The gate comes from the reference itself, and is applied to the
            # reference before its output becomes anyone's baseline.
            peak = max(float(t.abs().max()) for t in reference[0] + reference[1])
            limit = max(8.0 * stats["self"][1], 1e-5 * peak, 1e-7)
        if not stats["error"] and limit is not None:
            for field in ("A", "B", "vs"):
                gate(keys[index], stats, field, limit)
        if not stats["error"]:
            require_exact(proj, keys[index], stats)
            if ERRORS[
                mark:
            ]:  # a parity, finiteness or gross-error failure is this arm's alone
                stats["error"] = "; ".join(ERRORS[mark:])
        if stats["error"]:
            FAILED.append(keys[index])
            graph = None
        if index == 0:
            if (
                graph is None
            ):  # with no working reference arm there is nothing to pair against
                print(
                    f"  {keys[index]}: reference arm FAILED, case skipped, nothing timed"
                )
                print(f"    {stats['error']}")
                return
            ref_out, ref_in, ref_graph = (
                (reference[0], reference[1]),
                (reference[2], reference[3]),
                graph,
            )
            noise = stats["self"]
            print(
                f"  control self-repeat noise (reference arm): {noise[0]}/{coverage}"
                f" differing, max|d|={noise[1]:.1e}"
                + (
                    f"; every arm over max|d|={limit:.1e} is rejected, reference first"
                    if limit is not None
                    else ""
                )
            )
        checked.append((index, arms[index], stats, graph))
    for index, arm, stats, graph in checked:
        timing = None
        if graph is not None:
            # The reference arm is timed against itself: its median is the baseline
            # every other line subtracts from, and its own spread is the noise floor.
            timing = time_arm(graph, graph if index == 0 else ref_graph, pairs, replays)
            timing["reference"] = index == 0
        print_arm(proj, arm, stats, timing, coverage, index, len(arms), pairs)
    require_finite(bufs.normed, f"rows={rows} {proj} input after timing")
    require_finite(bufs.t_raw, f"rows={rows} {proj} t_raw after timing")
    require_finite(
        outputs_of(proj, bufs, rows), f"rows={rows} {proj} output after timing"
    )
    del inputs, bufs, frozen, checked, ref_out, ref_in, ref_graph, limit


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        required=True,
        help="checkpoint dir with model.safetensors.index.json",
    )
    parser.add_argument(
        "--rows",
        default="4,8,12,16,20,24,28",
        help="CSV row counts (17..32 need QWEN_EP_HC_WIDE)",
    )
    parser.add_argument("--proj", choices=("k1", "k2", "both"), default="both")
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--replays", type=int, default=6)
    parser.add_argument(
        "--only",
        default="",
        help="CSV substrings of the per-arm key, e.g. 'rows=16 k1 N=32'",
    )
    args = parser.parse_args()
    if args.pairs < 20 or args.replays < 5:
        parser.error("--pairs >= 20 and --replays >= 5")
    rows = [int(chunk) for chunk in args.rows.split(",") if chunk.strip()]
    if not rows or not all(1 <= r <= 64 for r in rows):
        parser.error(
            "--rows: comma separated, 1..64 (geometry() refuses the 64-row bucket)"
        )
    if any(r > 16 for r in rows) and not _hillclimb_hc_wide():
        parser.error(
            "--rows above 16 needs QWEN_EP_HC_WIDE=1: those rows are the wide launch"
        )
    torch.manual_seed(0)

    model_dir = Path(args.model).expanduser()
    if not (model_dir / "model.safetensors.index.json").is_file():
        print(f"FAIL: {model_dir / 'model.safetensors.index.json'} not found")
        return 2
    if not torch.cuda.is_available():
        print("FAIL: no CUDA device; without one this screen measures nothing")
        return 2
    global AT_EXIT
    AT_EXIT = pdl_at_exit(torch.device("cuda"))
    cap = torch.cuda.get_device_capability("cuda")
    print(
        f"{torch.cuda.get_device_name('cuda')} sm{cap[0]}{cap[1]}, PDL={PDL},"
        f" terminal trigger at block exit={AT_EXIT},"
        f" QWEN_EP_HC_WIDE={_hillclimb_hc_wide()}"
        + ("" if cap == (12, 0) else "  (not SM120: nothing here describes serving)")
    )
    transitions = load_transitions(model_dir, "inside")
    print(
        f"{len(transitions)} weight pairs, boundary=inside, HC={HC} HS={HS} K={K}"
        f" lowrank={LOWRANK}"
    )

    only = [chunk.strip() for chunk in args.only.split(",") if chunk.strip()]
    for row_count in rows:
        down, up, rp = geometry(row_count)
        for proj in (("k1", "k2") if args.proj == "both" else (args.proj,)):
            screen(
                proj,
                transitions,
                row_count,
                rp,
                down,
                up,
                args.pairs,
                args.replays,
                only,
            )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # one row count's buffers at a time, never all of them

    if FAILED:
        print("\nvariants that failed (marked, not timed, not counted as passes):")
        for line in FAILED:
            print(f"  - {line}")
    if not CHECKED:  # an --only filter matching nothing, or every case skipped
        print("no requested variant was checked")
    verdict = "PASS" if CHECKED and not ERRORS and not FAILED else "FAIL"
    print(
        f"\n{verdict}: {len(CHECKED)} variant(s) checked,"
        f" {len(ERRORS)} failed check(s), {len(FAILED)} variant(s) FAILED"
    )
    for line in ERRORS:
        print(f"  - {line}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
