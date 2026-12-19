"""FlashInfer SM12x CuTe-DSL NVFP4 fused experts for ModelOpt NVFP4 checkpoints.

This is the SM100/SM121-era replacement for the CUTLASS NVFP4 MoE call on
SM120/SM121 (GeForce Blackwell), and the Flash-Next recipe selects it by name:
``configs/pennyroyal/serve-flash-next-frspec.sh`` passes
``--moe-runner-backend flashinfer_sm12x_nvfp4``, while
``--moe-runner-backend flashinfer_cutlass`` stays available for the matched
same-version control.  Generic ``auto`` resolution is unchanged.

Two startup selectors reach this one runner, and they differ in exactly one
representation: ``flashinfer_sm12x_nvfp4`` serves the donor's *prepared* FP8
expert block scales, and ``flashinfer_sm12x_nvfp4_penny`` serves the same numbers
from the lossless packed container (:mod:`.sm12x_csf`).  Both names land here --
one class, one fused func, one FlashInfer key -- and packing is the only thing
the Penny name does differently.

FlashInfer ships it as the ``sm12x_nvfp4`` backend of its unified MoE API
(:class:`flashinfer.fused_moe.SM12xNvfp4Config` plus
``fused_moe.runners.SM12xNvfp4Runner``); the trtllm-gen NVFP4 MoE kernels that
every other Blackwell path uses are SM100-only and cannot run here.

Four things make this a different integration from ``flashinfer_cutlass``, and
they are the reason it lives in its own file rather than in a branch of that one:

* the weight view is built by the donor's own ``prepare_weights`` from
  *checkpoint-order, unswizzled* tensors, and that helper swaps the gate and up
  halves itself.  The runner therefore consumes contiguous ``[Gate, Up]`` rows,
  where the CUTLASS kernel is fed ``[Up, Gate]`` (see
  ``load_up_proj_weight_first``).
* the runner takes raw BF16 activations and quantizes them to NVFP4 inside the
  op against the *inverse* activation global scales of the weight view, so this
  path needs neither the pre-quantized FP4 dispatch nor the folded
  ``g1_alphas``/``g2_alphas`` products the flat CUTLASS API expects.
* the donor returns its *own* contiguous tensors, so publishing them onto the
  layer naively would keep a second copy of every expert weight (see
  :meth:`Sm12xNvfp4Experts.prepare`).
* the runner compiles per shape and keeps mutable scratch per hybrid token bucket
  *per layer* -- one cache for the monolithic kernel and one for the modular chain
  -- for the lifetime of the layer, so the forward bounds the bucket ladder to the
  launch's own capture and prefill maximum and retires buckets no graph references
  (see :meth:`Sm12xNvfp4Experts._bound_scratch`).

The layer is driven through the runner API directly instead of through
``MoELayer``: ``SM12xNvfp4Runner`` has exactly one tactic, so ``MoELayer``'s
cross-backend measurement would only add a timed first call, and its candidate
pool would have nothing to compare.  What this file reproduces from
``MoELayer`` is the sequence around that call -- ``check_support()``, ``build()``,
``pack_inputs()``, ``forward(tactic=-1)``.

CUDA-graph lifetime: kernel compilation and workspace allocation both refuse to
happen inside stream capture, and the decode graph runner drives the layer for
every captured batch size before capturing it, which is what warms them.

One further memory rule is private to Penny and opt-in
(:data:`SHARE_4096_ENV`): the packed prefill dispatches at the pooled buckets
(4096 and the smaller modular ones) hand their Q1 intermediate and their block
scales to one full-size pair shared by the model's layers instead of holding a
pair per layer and bucket, because a 48-layer target forward is serial and
those bytes are written from the inputs on every launch.  See
:class:`Shared4096Intermediate`.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.layers.moe.moe_runner.sm12x_csf import (
    CSF_LAUNCH,
    ScaleGeometry,
    Sm12xCompressedScales,
)
from sglang.srt.runtime_context import (
    cutedsl_moe_max_num_tokens,
    get_exec,
    get_forward,
    get_server_args,
)
from sglang.srt.utils import is_flashinfer_available

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )

# FlashInfer's own key for this backend; also the weight-view key.
BACKEND_KEY = "sm12x_nvfp4"

logger = logging.getLogger(__name__)

# The activations this runner can quantize: the kernel implements SwiGLU with
# its default scalars (an optional finite limit selects the modular operators)
# and ReLU2.
_GATED_ACTIVATIONS = ("silu",)
_UNGATED_ACTIVATIONS = ("relu2",)

# ---------------------------------------------------------------------------
# Private M16 trial (SGLANG_PENNY_M16_BOTH)
#
# The trial hands the qualified layer's *fixed-W4 target verification* to a tested
# build of the same packed W4A4 kernel, whose projections run narrower than the
# pinned build's 32-row tiles on both -- at whichever tiles that module itself picks,
# which is its own report to make and not this wrapper's to assert.  Everything else
# about the launch is the donor's: same signature, same workspace layout, same scale
# container, same compiled-kernel cache
# (the trial module keeps its own, which also keeps the capture/compile key of a
# trial launch distinct from the incumbent's), and the incumbent kernel still serves
# every other dispatch of the same layer.  Eight dispatches qualify, and only these:
# the C1 through C8 comparison points (4, 8, 12, 16, 20, 24, 28, 32 logical rows),
# each at the bucket the pinned FlashInfer rounds it up to (4, 8, 16, 16, 32, 32,
# 32, 32).
# ---------------------------------------------------------------------------

#: Qualified (logical verify rows -> physical launch rows the donor hands ``_run``,
#: after ``token_slices`` and the donor's own bucket padding).  The logical count is
#: what the model counted on the real, unpadded target-verify batch; the launch
#: count is what this wrapper can see.  A 3->4 or 22->32 padding has no entry as a
#: key, and pairs sharing a bucket (12/16 at 16, 20/24/28/32 at 32) hold each other
#: out by their logical count alone, so a wrong pairing reaches neither the trial.
#: C7 and C8 are the two the fixed W4 target adds, both at the donor's 32-row bucket.
M16_BOTH_LAUNCH_BY_LOGICAL = {
    4: 4,
    8: 8,
    12: 16,
    16: 16,
    20: 32,
    24: 32,
    28: 32,
    32: 32,
}
#: (hidden, intermediate, experts, top_k) of the one qualified TP1 Flash-Next layer.
M16_BOTH_GEOMETRY = (2560, 640, 512, 10)

#: (logical rows, launch kind) the selection has already been reported for, so the
#: evidence is one INFO line per logical shape per kind per process and never reads
#: a tensor.
_M16_BOTH_REPORTED: set = set()
#: Cached entry point of the trial module (imported only with the switch on).
_M16_BOTH_KERNEL: Any = None


def _m16_both_kernel():
    """The tested kernel entry point, or a clear failure telling how to fix the launch.

    Imported here, and only from a switch-on launch whose layer qualifies, so an off
    launch and an unrelated layer never touch the trial module, and this file's own
    import stays as cheap as it was.
    """
    global _M16_BOTH_KERNEL
    if _M16_BOTH_KERNEL is None:
        try:
            from sglang.srt.layers.moe.moe_runner.pennyroyal_m16_both import (
                run_moe_w4a4,
            )
        except ImportError as error:
            raise RuntimeError(
                "SGLANG_PENNY_M16_BOTH is on, but "
                "sglang.srt.layers.moe.moe_runner.pennyroyal_m16_both or one of "
                "its dependencies is not importable. Unset the switch: without "
                "it this launch runs the stock flashinfer_sm12x_nvfp4 kernel it "
                "was built for."
            ) from error
        _M16_BOTH_KERNEL = run_moe_w4a4
    return _M16_BOTH_KERNEL


def _install_m16_both(
    runner,
    runner_config: MoeRunnerConfig,
    *,
    num_local_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
) -> None:
    """Branch one layer's monolithic launch to the tested kernel, once, at build.

    ``SM12xNvfp4Runner`` calls its kernel entry point as ``self._run``, and only for
    the monolithic route (the modular chain goes through its own two operators), so
    wrapping that one attribute at construction is the whole integration: no
    per-forward swap, no second runner, no second workspace, and the argument tuple,
    the container proof and the scratch lifetime stay the pinned runner's own.

    The branch is host arithmetic on what the launch already carries.  The geometry
    and the unsharded partition are pinned here, at build; the logical row count and
    the request count that goes with it are counted by the model on the real,
    unpadded target-verify batch and carried by ``penny_m16_both`` (False everywhere
    else, so a prefill -- including one whose tail lands on a qualified bucket, a 3- or
    22-row verify the donor pads to 4 or 32, a draft step, an idle DP rank's
    fabricated verify and an uncompressed or partially packed launch all stay on the
    incumbent kernel); the launch shape is matched here, against the padded hidden
    states the donor hands ``_run``, so only the eight qualified (logical, launch)
    pairs fire.  The packed scale mask is read per call from the launch's own
    keyword proof. Graph replay runs no Python at all, so a captured launch costs
    nothing extra and no replay repays this branch's tests.

    The tested module is resolved only after this layer has answered as the
    qualified one: a launch that cannot use it, or a layer of one, is never held
    hostage by its absence -- only the qualified layer's own build fails on it.
    """
    geometry = (hidden_size, intermediate_size, num_local_experts, top_k)
    if geometry != M16_BOTH_GEOMETRY or (
        not runner_config.is_gated
        or runner_config.activation not in _GATED_ACTIVATIONS
        or (runner_config.gemm1_clamp_limit or runner_config.swiglu_limit) is not None
        # A MoE-TP shard splits the gate/up rows, so an unsharded partition is what
        # says the qualified geometry is the whole layer of a TP1 launch.
        or runner_config.intermediate_size_per_partition != intermediate_size
    ):
        return
    kernel = _m16_both_kernel()
    incumbent = runner._run

    def run_m16_or_incumbent(hidden_states, *args, **csf_kwargs):
        # A tc-piecewise prefill trace compiles this call and cannot read the
        # per-forward flag, so short-circuit it while compiling (the same dance
        # ``radix_attention`` does for its force-eager flag): the trial fires in
        # the decode graph's capture and in an eager verify, both plain Python.
        logical = (
            get_forward().penny_m16_both if not torch.compiler.is_compiling() else False
        )
        launch = hidden_states.shape[0]
        if (
            M16_BOTH_LAUNCH_BY_LOGICAL.get(logical, -1) == launch
            and csf_kwargs.get("csf") == CSF_LAUNCH
            and csf_kwargs.get("csf_verified") == CSF_LAUNCH
        ):
            kind = (
                "graph-captured"
                if torch.cuda.is_current_stream_capturing()
                else "eager"
            )
            result = kernel(hidden_states, *args, **csf_kwargs)
            # Said once, after the tested module came back, and of nothing but what
            # this wrapper can see: the tiles are that module's own to report, and a
            # launch that raised never reaches this line at all.
            if (logical, kind) not in _M16_BOTH_REPORTED:
                _M16_BOTH_REPORTED.add((logical, kind))
                logger.info(
                    "SGLANG_PENNY_M16_BOTH: this layer's %d-row %s MoE launch ran "
                    "the tested kernel module at launch shape %d (H=%d I=%d E=%d "
                    "top%d, expert scales packed and verified at mask %d); that "
                    "module reports the tiles it used, and every other dispatch of "
                    "this layer keeps the pinned kernel",
                    logical,
                    kind,
                    launch,
                    *geometry,
                    CSF_LAUNCH,
                )
            return result
        return incumbent(hidden_states, *args, **csf_kwargs)

    runner._run = run_m16_or_incumbent


# ---------------------------------------------------------------------------
# Private 4096 packed-target intermediate pool (SGLANG_PENNY_SHARE_MOE_4096)
#
# The modular chain a packed prefill reaches keeps three things per bucket: the
# route metadata (counters, offsets, token map -- self-resetting, but the
# kernel's own, and the pair of PDL arms reads it; per stream too once the pool
# is on, because two streams must not write one set of counters), and the Q1
# output pair the gate/up producer writes for the down producer to read: ``q`` (FP4 rows) and
# ``sf`` (their E4M3 block scales, zero-initialised once because the padded
# scale slots of a grouped launch are never written).  At the maintained
# geometry that pair is 13,107,200 B + 4,239,360 B for one 4096-row bucket, and
# every layer of the target holds its own copy for the life of the layer -- 794
# MiB of it at 48 layers, for a forward that runs those layers one after another
# on one stream.  The switch shares the pair; the route metadata (about 640 KiB
# of counters and maps per layer here) stays layer-private.  The smaller modular
# packed buckets pay the same per-layer copy at their own size -- the two prefill
# OOMs at 0.9682 came from a packed turn holding its bucket's pair at each of 48
# layers until the next MoE reached it -- and are served from the leading rows
# of that one pair rather than from a pair per bucket.
# ---------------------------------------------------------------------------

#: (hidden, intermediate, experts, top_k) of the one qualified TP1 Flash-Next
#: layer.  The pool's shapes are computed from this geometry below, so these
#: constants say both which dispatch may be pooled and what its bytes look like.
SHARE_4096_GEOMETRY = (2560, 640, 512, 10)
SHARE_4096_ROWS = 4096
#: The smaller physical packed buckets whose modular dispatch is pooled too --
#: the real modular buckets on 188 SMs at this geometry.  A launch at one of
#: these shows an FC1 tile of M32 (4096 alone shows M64) and shares its
#: scratch-cache key with the bucket's raw dispatch, which is not pooled (see
#: :func:`_install_shared_4096`).
SHARE_4096_SMALL_ROWS = (1792, 2048, 2560, 3072, 3584)
#: Every pooled bucket's physical row count.
SHARE_4096_BUCKETS = SHARE_4096_SMALL_ROWS + (SHARE_4096_ROWS,)
#: Third element of a pooled entry's cache key.  The modular scratch cache is
#: the donor's, and at every smaller bucket its own ``(rows, hidden, packed and
#: _packed_fc1_m64(x))`` key is the raw dispatch's too, so a pooled tuple is
#: cached one slot longer and keyed by the stream that warmed it -- ``(rows,
#: hidden, SHARE_4096_POOLED, stream)``.  No stream can then retire another's
#: entry (and the route metadata a captured graph references), and the marker
#: lets ``_bound_scratch`` tell the pinned 4096 pooled entries from donor
#: scratch by a tuple guard.
SHARE_4096_POOLED = "penny_packed_pool"
#: Third element of the key of a packed route's retained fallback: the donor tuple
#: an out-of-spec tactic or an out-of-spec donor pair left the pooled branch with,
#: kept for the stream that made it (see :func:`_install_shared_4096`).  Not the
#: pooled marker, so ``_bound_scratch`` pins it no more than the donor's own slot.
SHARE_4096_DECLINED = "penny_packed_declined"


def _shared_q_shape(rows):
    """The donor's Q1 output for a ``rows``-row dispatch: FP4-packed rows."""
    return (rows * SHARE_4096_GEOMETRY[3], SHARE_4096_GEOMETRY[1] // 2)


def _shared_sf_shape(rows):
    """The donor's block-scale buffer for a ``rows``-row dispatch.

    ``compute_padded_offset(rows * top_k, experts, 128)`` rounded rows -- the
    grouped launch pads each expert's run to 128 -- by one E4M3 byte per
    16-column group rounded up to the donor's 4-column scale tile.
    """
    _, intermediate, experts, top_k = SHARE_4096_GEOMETRY
    return (
        (rows * top_k + experts * (128 - 1)) // 128 * 128,
        (intermediate // 16 + 3) // 4 * 4,
    )


#: How many streams one model may hold packed-workspace bytes for, a shared pair
#: and a retained fallback together counting once.  A pair is what the launch on
#: one stream may overwrite, so streams that can be in flight at the same time
#: must not share one, and a pair the pool does not hold still costs the layer its
#: own bytes.  Past this cap the cache stops growing: a layer whose entry already
#: carries a pair keeps launching on it, and one warming for the first time there
#: keeps the donor's per-layer scratch and the donor's own reuse and capture rules.
SHARE_4096_MAX_STREAMS = 4
#: The private switch, read directly (no public flag): only ``=1`` turns it on.
SHARE_4096_ENV = "SGLANG_PENNY_SHARE_MOE_4096"
#: Attribute the target model's post-load hook leaves on each of its MoE layers'
#: ``MoeRunnerConfig``, which is what reaches this file's ``build()``.
SHARE_4096_STAMP = "penny_share_4096_scratch"


class Shared4096Intermediate:
    """One model's Q1 intermediate pair for the pooled packed buckets, per stream.

    Owned by the model that stamped it (see :func:`stamp_shared_4096_scratch`) and
    referenced by the closures of that model's bound runners, so its bytes are
    alive exactly as long as the launches and graphs that read them: the pair is
    sized for the full 4096 rows and allocated on the first pooled launch of a
    stream -- eager, or the warmup that must precede a capture, at whatever
    pooled bucket arrived first -- and is never freed while this model lives,
    which is what keeps the pointers a captured graph recorded valid through
    replay.  Nothing else allocates, zeroes or frees these bytes: the donor's own
    launch writes them, exactly as it wrote the per-layer pair it replaced.

    A pooled bucket under the full size is served as a contiguous leading-row
    view of the pair, and a donor pair is checked against the shape the geometry
    computes for its bucket before anything is swapped in (contiguous uint8,
    exact shape, 16-byte aligned -- the caching allocator hands out 512 and a
    row view of the backing inherits it), so the pool cannot disagree with the
    contract the operator checks, and a launch whose pair looks different is
    refused and keeps its own.

    One pair serves the layers because a target forward is serial: layer L's
    down-projection is stream-ordered before layer L+1's gate/up rewrites the
    bytes, and the donor already relies on that same ordering for one layer's
    next call rewriting the scratch it caches.  A launch on a second stream gets
    its own pair rather than writing over what the first may still be reading --
    and the reverse -- which is why ``--enable-pdmux`` remains a refusal of this
    backend altogether rather than a case to share across.
    """

    def __init__(self) -> None:
        # stream handle -> the one full-size (q, sf) backing.  Small and capped by
        # SHARE_4096_MAX_STREAMS.
        self._pairs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # (stream handle, bucket rows) -> that stream's leading-row views of its
        # backing, so a pooled bucket hands out one view object per bucket per
        # stream rather than a new one per launch.  Bounded by
        # SHARE_4096_MAX_STREAMS * len(SHARE_4096_BUCKETS).
        self._views: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.bound = 0
        self._reported = False
        self._journalled: set = set()
        # The stream handles this pool has taken bytes for -- a shared pair, a
        # retained fallback, or both, one handle each.  One set because one model
        # bounds the streams it holds bytes for, however it comes to hold them.
        self._admitted: set = set()

    def admits(self, stream: int) -> bool:
        """Whether this pool may still take bytes for ``stream``: admitted, or room left.

        The one cap, counted on admission rather than on allocations, because a
        retained fallback is a pair the pool holds without allocating: two limits,
        one for the shared pairs and one for the fallbacks, would let a model that
        only ever declines reach twice the streams it is allowed to hold bytes for.
        """
        return stream in self._admitted or len(self._admitted) < SHARE_4096_MAX_STREAMS

    def admit(self, stream: int) -> None:
        """Note that this pool now holds bytes for ``stream``: a pair, a fallback, or both."""
        self._admitted.add(stream)

    def pair_for(
        self, q: torch.Tensor, sf: torch.Tensor, bucket: int
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """This stream's shared (q, sf) for a ``bucket``-row packed dispatch, or None.

        ``q``/``sf`` are the pair the donor just made for this dispatch, which
        says the stream and device this launch is on.  A pair that does not match
        the shape the geometry computes for the bucket is refused and keeps its
        own; otherwise the pool's views of this stream's backing are handed back
        in its place, and the backing is sized for the full bucket even when the
        first eligible call arrived small, so one model never grows a pair per
        pooled bucket and the pointers the views carry never move.

        None is returned for a stream the cap will not admit and -- under
        capture, where an allocation would land in the graph's private pool --
        for a stream that has no backing yet, both as a defence-in-depth back
        stop on the one :meth:`admits` cap (taking a pair here is taking bytes for
        that stream, so this is where :meth:`admit` records it): the wrapper asks
        :meth:`admits` first and refuses a cold capture outright, so a refused
        launch runs on the donor's own scratch for this stream, never on another
        stream's pooled pair.
        """
        if (
            tuple(q.shape) != _shared_q_shape(bucket)
            or tuple(sf.shape) != _shared_sf_shape(bucket)
            or q.dtype is not torch.uint8
            or sf.dtype is not torch.uint8
            or not q.is_contiguous()
            or not sf.is_contiguous()
        ):
            return None
        stream = torch.cuda.current_stream(q.device).cuda_stream
        views = self._views.get((stream, bucket))
        if views is not None:
            return views
        pair = self._pairs.get(stream)
        if pair is None:
            if not self.admits(stream) or torch.cuda.is_current_stream_capturing():
                return None
            pair = (
                torch.empty(
                    _shared_q_shape(SHARE_4096_ROWS), dtype=q.dtype, device=q.device
                ),
                torch.zeros(
                    _shared_sf_shape(SHARE_4096_ROWS), dtype=sf.dtype, device=sf.device
                ),
            )
            self._pairs[stream] = pair
            self.admit(stream)
            self._report(pair)
        if bucket == SHARE_4096_ROWS:
            views = pair
        else:
            views = (
                pair[0][: _shared_q_shape(bucket)[0]],
                pair[1][: _shared_sf_shape(bucket)[0]],
            )
            self._journal(bucket)
        self._views[(stream, bucket)] = views
        return views

    def _report(self, pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        """One marker for this model's pool: the shape, the bytes, who shares them."""
        if self._reported:
            return
        self._reported = True
        q, sf = pair
        logger.info(
            "SGLANG_PENNY_SHARE_MOE_4096: this model's packed MoE dispatches at buckets %s share "
            "one %d-row intermediate pair across %d bound layers -- q %s uint8 (%d B) + sf %s "
            "uint8 (%d B, zero-initialised once, as the donor's own is) = %d B per CUDA stream, "
            "every smaller bucket a leading-row view of the same bytes; allocated on first use "
            "and held for this model's life, so a captured launch replays onto the bytes it "
            "warmed; route metadata, worklist and this call's output stay layer-private, and "
            "every other bucket, dispatch kind and layer keeps the donor's scratch",
            ", ".join(map(str, SHARE_4096_BUCKETS)),
            SHARE_4096_ROWS,
            self.bound,
            tuple(q.shape),
            q.numel(),
            tuple(sf.shape),
            sf.numel(),
            q.numel() + sf.numel(),
        )

    def _journal(self, bucket: int) -> None:
        """Once per smaller bucket, and only of what this pool proves: the bytes."""
        if bucket in self._journalled:
            return
        self._journalled.add(bucket)
        logger.info(
            "SGLANG_PENNY_SHARE_MOE_4096: packed MoE %d rows reusing shared 4096-row "
            "Q/SF storage",
            bucket,
        )


def _install_shared_4096(
    runner,
    pool: Shared4096Intermediate,
    *,
    num_local_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
) -> frozenset:
    """Branch one layer's modular scratch to ``pool``, once, at build.

    ``SM12xNvfp4Runner._native_workspace`` is the only place the modular chain
    obtains its scratch and it hands back the tuple it caches, so wrapping that
    one attribute at construction is the whole integration: the tiles, the
    route-metadata workspace, the worklist, the operator calls and their order
    stay the donor's, and no launch argument changes.  The branch is host shape
    arithmetic on what the launch already carries -- the qualified geometry, a
    pooled bucket, and the FC1 tile that bucket's packed default selects (M64 at
    4096, M32 at the smaller modular buckets) -- so an unpooled bucket, the
    uncompressed dispatch, a verify and the draft keep the per-layer pair they
    have today.  A pooled tuple is cached under ``(rows, hidden,
    SHARE_4096_POOLED, stream)``: the donor's own key at every smaller bucket is
    the raw dispatch's key too, and one slot shared between streams lets one
    stream's warmup retire another's entry -- the metadata a captured graph
    references with it, and mutable counters must never serve two streams.  The
    stream is in the key, so the hit is direct and replaces any ownership
    test on the tuple: in steady state the only work for a pooled dispatch is
    one dict lookup -- no donor call, no allocation, no zeroing -- and raw runs the
    donor's path unchanged, same slot, same pair, same reuse, eviction and
    captured references, in both directions.

    Out-of-spec tactics and over-cap streams fall through to the donor's normal
    caching before the pooled branch, so they get the same scratch they get
    today; a capture of an eligible bucket this stream has not pooled yet
    refuses with a warm-first failure rather than allocating or reading the raw
    slot's pointers.  Building an entry pops the exact donor key, so the donor's
    fresh tuple carries fresh route metadata for this (bucket, stream) even
    where raw owns the slot, and the prior raw owner is restored in ``finally``:
    the donor pair is taken for the pooled tuple's metadata and tiles and given
    straight back, so packed-only traffic retains no active second pair per
    layer and a raw owner's pointers are never replaced.  The marker is returned
    so ``_bound_scratch`` pins the 4096 pooled entries of every admitted stream:
    what is in them is this layer's own route metadata, and its addresses may be
    recorded inside a graph.  Smaller pooled buckets need no such pin: their
    entries hold only views of the pool and this layer's metadata, and
    rebuilding one is host arithmetic, so they evict with the bucket ladder and
    route metadata never accumulates per pooled bucket.

    A packed route the pool turns down -- an out-of-spec FC1 tile, or a donor pair
    the shape guard will not take -- is found only once the donor's slot has been
    popped, so the tuple the donor built for it went back with the slot and every
    call of the bucket rebuilt one, at a bucket that a capture then refused
    because capture may not allocate.  Such a tuple is therefore retained, under
    ``(rows, hidden, SHARE_4096_DECLINED, stream)``: this stream's own pair and
    own route metadata, never the raw dispatch's or another stream's, found by the
    exact key ahead of the cap and the capture refusal because returning it
    allocates and pools nothing, and dropped by any other bucket because the
    marker is not the pooled one.  Taking that tuple is taking bytes for its
    stream, so it is admitted on the one :meth:`Shared4096Intermediate.admits`
    cap the shared pairs use, a handle counting once however the pool came to hold
    bytes for it, and a stream past the cap is sent to the donor's path before the
    pop and the capture refusal -- the donor's own reuse of its key and the donor's
    own warm capture, and no entry of its own.
    """
    if (hidden_size, intermediate_size, num_local_experts, top_k) != (
        SHARE_4096_GEOMETRY
    ):
        return frozenset()
    incumbent = runner._native_workspace

    def native_workspace_or_shared(x, ids, packed=False):
        bucket = x.shape[0]
        if (
            not packed
            or bucket not in SHARE_4096_BUCKETS
            or tuple(x.shape) != (bucket, hidden_size)
        ):
            return incumbent(x, ids, packed)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        pooled_key = (bucket, hidden_size, SHARE_4096_POOLED, stream)
        entry = runner._native_workspaces.get(pooled_key)
        if entry is not None:
            return entry
        declined_key = (bucket, hidden_size, SHARE_4096_DECLINED, stream)
        entry = runner._native_workspaces.get(declined_key)
        if entry is not None:
            # This stream's own donor pair for this bucket, kept by a packed route
            # the pool declined: the donor's own answer to this call, ahead of the
            # cap and of the capture refusal because it allocates and pools
            # nothing, and pinned by nothing because it is not the pooled marker.
            return entry
        if not pool.admits(stream):
            # Over the cap: the donor's normal cache, this stream's own pair,
            # no foreign pooled entry in play.
            return incumbent(x, ids, packed)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SGLANG_PENNY_SHARE_MOE_4096: this stream's workspace for the "
                f"{bucket}-row packed dispatch must be warmed first (capture "
                "cannot allocate a pooled pair)"
            )
        # Order matters: the tests above are host-side reads of what the caller
        # already passed and touch no tensor, so no other launch pays.
        # noqa: SLF001 (donor-owned): the exact key the incumbent uses, popped
        # so the fresh tuple carries fresh metadata for this (bucket, stream)
        # and restored so the raw slot's owner is never replaced.
        native = runner._native_workspaces
        donor_key = tuple(x.shape) + (bool(packed and runner._packed_fc1_m64(x)),)
        raw_slot = native.pop(donor_key, None)
        try:
            scratch = incumbent(x, ids, packed)
            pair = None
            if scratch[3][0] == (64 if bucket == SHARE_4096_ROWS else 32):
                pair = pool.pair_for(scratch[1], scratch[2], bucket)
            if pair is None:
                # Out of spec -- the FC1 tile or the donor's own pair -- so the
                # donor's slot goes back below and this tuple is the only copy of
                # the pair this launch has.  Keep it, and count the handle: the
                # next launch of this bucket on this stream finds it at these
                # pointers instead of building a fresh one per call, warm-capturable
                # because capture may not allocate and this needs no allocation.
                # The cap test above is what bounds these retentions -- nothing
                # between it and here can admit another stream.
                pool.admit(stream)
                native[declined_key] = scratch
                return scratch
            shared = (scratch[0], pair[0], pair[1]) + tuple(scratch[3:])
            native[pooled_key] = shared
            return shared
        finally:
            if raw_slot is not None:
                native[donor_key] = raw_slot
            else:
                native.pop(donor_key, None)

    pool.bound += 1
    runner._native_workspace = native_workspace_or_shared
    return frozenset({SHARE_4096_POOLED})


def stamp_shared_4096_scratch(model: torch.nn.Module) -> int:
    """Point one model's SM12x MoE layers at one shared 4096 intermediate pair.

    Call this from the *target* model's post-load hook, which the loader runs
    before it post-processes the layers: the hook leaves the pool on each of the
    model's own ``MoeRunnerConfig`` objects and ``Sm12xNvfp4Experts.build`` picks
    it up where the layer is already qualified, so the binding is per model (the
    draft worker's layers never see this stamp and keep their own scratch), needs
    no public flag, and is in place before any graph is captured.  A layer of
    another shape is stamped harmlessly and declines it in the install.  Returns
    how many MoE layers were offered the pool, which is zero for a launch that
    did not name the switch.
    """
    if os.environ.get(SHARE_4096_ENV) != "1":
        return 0
    pool = getattr(model, "_penny_moe_4096_scratch", None)
    first_load = pool is None
    if first_load:
        # A weight reload re-enters here: reuse the pool the first load bound, so
        # one model never holds two pairs and its graphs keep their pointers.
        pool = Shared4096Intermediate()
        model._penny_moe_4096_scratch = pool
    stamped = 0
    for module in model.modules():
        config = getattr(module, "moe_runner_config", None)
        if isinstance(config, MoeRunnerConfig):
            setattr(config, SHARE_4096_STAMP, pool)
            stamped += 1
    if first_load:
        # The startup half of the marker; the bytes themselves are reported by the
        # first launch that allocates them, with the layers it shares them with.  A
        # count here of zero says no layer of this model can be pooled at all.
        logger.info(
            "SGLANG_PENNY_SHARE_MOE_4096: offering one shared %d-row packed MoE "
            "intermediate pair (buckets %s) to %d MoE layers of this model",
            SHARE_4096_ROWS,
            ", ".join(map(str, SHARE_4096_BUCKETS)),
            stamped,
        )
    return stamped


def _flashinfer_moe():
    if not is_flashinfer_available():
        raise RuntimeError(
            "flashinfer_sm12x_nvfp4 MoE requires flashinfer with the SM12x "
            "CuTe-DSL NVFP4 backend (flashinfer-python 0.7.5.post1 or newer) "
            "and the CuTe DSL package (nvidia-cutlass-dsl>=4.8.0)."
        )
    from flashinfer.fused_moe import MoEActivationPack, MoEConfig, MoEWeightPack
    from flashinfer.fused_moe.api import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEFinalizeConfig,
        QuantConfig,
        QuantFormat,
        ReLU2,
        RoutingConfig,
        SM12xNvfp4Config,
        SwiGLU,
    )
    from flashinfer.fused_moe.core import RoutingInputMode
    from flashinfer.fused_moe.runners import SM12xNvfp4Runner

    return {
        "MoEActivationPack": MoEActivationPack,
        "MoEConfig": MoEConfig,
        "MoEWeightPack": MoEWeightPack,
        "BackendOptions": BackendOptions,
        "ExpertConfig": ExpertConfig,
        "ExecutionConfig": ExecutionConfig,
        "MoEFinalizeConfig": MoEFinalizeConfig,
        "QuantConfig": QuantConfig,
        "QuantFormat": QuantFormat,
        "ReLU2": ReLU2,
        "RoutingConfig": RoutingConfig,
        "SM12xNvfp4Config": SM12xNvfp4Config,
        "SwiGLU": SwiGLU,
        "RoutingInputMode": RoutingInputMode,
        "SM12xNvfp4Runner": SM12xNvfp4Runner,
    }


def sm12x_nvfp4_rejection_reason(
    *,
    compute_dtype: Optional[str],
    concurrent_streams: bool,
    generic_module_offload: bool,
    tp_size: int,
    attention_data_parallel: bool,
    context_parallel: bool,
    pipeline_parallel: bool,
    moe_tp_size: int,
    moe_ep_size: int,
    a2a_backend: str,
    is_gated: bool,
    activation: str,
    hidden_size: int,
    intermediate_size: int,
    gemm1_alpha: Optional[float],
) -> Optional[str]:
    """Why this layer cannot run on the SM12x NVFP4 kernel, or None.

    Penny Royal 3.2 is Qwen Flash-Next only, and the QFN recipe selects this
    backend by name, so there is no automatic-selection matrix here and nothing
    about model identity is inspected: what remains is the kernel's own dtype,
    topology and geometry contract, checked at the point the backend is asked for
    (``--moe-runner-backend flashinfer_cutlass`` remains the explicit alternative).
    A two-rank MoE shard is admitted only for the plain two-GPU tensor-parallel
    launch it was built for: the shard itself is SGLang's own (``moe_tp_size`` is
    ``tp_size // ep_size // moe_dp_size``, reported by the live parallel context)
    and the reduction stays in the model path that already runs it, so pipeline
    stages and context-parallel ranks -- prefill or decode -- are out, as is
    attention data parallelism. Whether a 64-aligned gated width can use the
    modular operators is left to the pinned kernel's own ``_check_support``, which
    refuses a non-default gated activation there -- it knows its equality and PDL
    rules, this predicate does not.
    """
    if compute_dtype not in (None, "auto", "bfloat16"):
        return (
            f"dtype={compute_dtype}: the kernel quantizes BF16 activations, so a "
            "checkpoint running FP16 or FP32 dense activations cannot use it"
        )
    if concurrent_streams:
        return (
            "--enable-pdmux: decode and split prefill can run concurrently on "
            "separate streams, and the kernel's per-bucket workspace forbids two "
            "launches that may run at the same time from sharing it"
        )
    if generic_module_offload:
        return (
            "--cpu-offload-gb / --offload-group-size: the generic layer offloader "
            "puts the expert parameters back on the CPU after post-load, while this "
            "backend's view is bound to those parameters' device storage, so the "
            "packed experts the graphs and launches read would stay pinned on the "
            "device. PLE embedding offload (--ple-offload-embedding and the "
            "buffered CPU n-gram reader) is a different path and is unaffected."
        )
    if moe_tp_size == 2 and (
        tp_size != 2 or attention_data_parallel or context_parallel or pipeline_parallel
    ):
        return (
            f"moe_tp_size=2 from tp_size={tp_size}, with attention data parallelism "
            f"{'on' if attention_data_parallel else 'off'}, context parallelism "
            f"{'on' if context_parallel else 'off'} and pipeline parallelism "
            f"{'on' if pipeline_parallel else 'off'}: this kernel is admitted for the "
            "plain two-rank tensor-parallel launch only, where the shard SGLang "
            "derives is exactly that pair and the tensor-parallel all-reduce already "
            "in the model path combines the partial rows"
        )
    if moe_tp_size not in (1, 2):
        return (
            f"moe_tp_size={moe_tp_size}: only the unsharded layer and the plain "
            "two-rank MoE shard are admitted; the shard is SGLang's own "
            "``tp_size // ep_size // moe_dp_size`` group and the reduction stays "
            "in the existing model path, so any wider or differently shaped "
            "sharding has no path here"
        )
    if moe_ep_size != 1:
        return (
            f"moe_ep_size={moe_ep_size}: expert parallelism is not implemented "
            "by the sm12x_nvfp4 backend"
        )
    if a2a_backend != "none":
        return (
            f"moe_a2a_backend={a2a_backend!r}: this backend runs the standard "
            "pre-routed dispatcher only"
        )
    allowed = _GATED_ACTIVATIONS if is_gated else _UNGATED_ACTIVATIONS
    if activation not in allowed:
        return f"activation={activation!r} (is_gated={is_gated})"
    if gemm1_alpha is not None:
        return f"gemm1_alpha={gemm1_alpha}: only default SwiGLU scalars are supported"
    if hidden_size % 128:
        return f"hidden_size={hidden_size} is not a multiple of 128"
    if intermediate_size % 64:
        return f"intermediate_size={intermediate_size} is not a multiple of 64"
    if not is_gated and intermediate_size < 128:
        return (
            f"intermediate_size={intermediate_size}: the ReLU2 operators require at "
            "least 128"
        )
    return None


def _pad(n: int, m: int) -> int:
    return -(-n // m) * m


def prefill_capture_max_num_tokens() -> int:
    """Largest prefill graph this launch is configured to capture, in tokens.

    ``cutedsl_moe_max_num_tokens`` folds the prefill capture size only for the
    tensor-compact piecewise backend. A breakable or full prefill graph is
    admitted from its own resolved bucket list, which may name a num_tokens above
    the chunked-prefill bound (chunk 4096 with an admitted bucket of 4608 is the
    example), and capture cannot allocate: a forward that wide would be sliced by
    a smaller ceiling, the slice scratch would be evicted by the next slice, and
    the capture itself would then find its workspace missing. The ceiling has to
    cover it, so the captured shape is one forward and one warm bucket. Reading
    the published bag rather than ``server_args`` follows a post-publish override
    the same way the shared CuteDSL derivation does; the list is already the
    context- and request-capacity-bounded one ``cuda_graph_setup`` resolved, and
    an empty or absent list means no prefill capture.
    """
    from sglang.srt.model_executor.cuda_graph_config import Backend

    graph = getattr(get_exec().graph, "cuda_graph_config", None)
    if graph is None:
        return 0
    prefill = graph.prefill
    if prefill.backend not in (Backend.FULL, Backend.BREAKABLE, Backend.TC_PIECEWISE):
        return 0
    sizes = list(prefill.bs or []) + [prefill.max_bs or 0]
    return max(sizes)


def token_slices(rows: int, ceiling: int) -> list[tuple[int, int]]:
    """Row ranges of one MoE forward, none wider than the layer's ceiling.

    A forward at or under the ceiling stays one range, so the common case pays no
    slicing, no concatenation and no second activation buffer.
    """
    if rows <= 0:
        return [(0, 0)]
    if rows <= ceiling:
        return [(0, rows)]
    return [(start, min(start + ceiling, rows)) for start in range(0, rows, ceiling)]


@dataclass
class Sm12xNvfp4Experts:
    """One FusedMoE layer's prepared SM12x NVFP4 experts.

    ``view`` is the cuTile NVFP4 weight view the kernel reads.  Its weight and
    scale entries are the layer's *own* registered parameter storage (only
    reinterpreted into the donor's swizzled shape), so the layer holds one
    expert weight copy and one scale copy and a weight reload rewrites them in
    place.  ``runner`` owns this layer's workspaces, which the kernel docstring
    forbids two layers, or two concurrent launches, from sharing -- except the
    pooled packed dispatches' intermediate pair under :data:`SHARE_4096_ENV`,
    which one model's serial layers do share (see :class:`Shared4096Intermediate`).

    The runner keeps scratch per token bucket for the life of the layer -- one set
    for the monolithic kernel and one for the modular chain, in two dicts keyed by
    bucket -- and a bucket's scratch is linear in its row count (about 5 KiB per
    token of batch at the maintained geometry for the monolithic set, and far more
    for the modular one, whose intermediate NVFP4 activations and their block
    scales dominate: ~36 MiB per layer for one 1792-row bucket on this geometry).
    Every MoE layer holds its own.  Slicing bounds the *largest* bucket, not how
    many get retained, and a serving process reaches a new prefill width for
    hours: the donor's own bucket ladder below 4096 has 20 rungs.
    ``_bound_scratch`` therefore retains at most one non-captured bucket per layer
    in each map.
    """

    runner: Any
    view: Optional[dict] = field(default=None, repr=False)
    pack: Any = field(default=None, repr=False)
    activation_pack: Any = field(default=None, repr=False)
    max_num_tokens: int = 0
    # This layer's packed block scales, or None when it keeps the donor's prepared
    # tensors.  When set, ``view["w1_scale"]``/``["w2_scale"]`` are the canonical
    # regions of the process's shared scale scratch and the layer's registered
    # ``w13_weight_scale``/``w2_weight_scale`` no longer hold them.
    scales: Optional[Sm12xCompressedScales] = field(default=None, repr=False)
    _scales: tuple = field(default=(), repr=False)
    # Buckets a CUDA graph recorded: their scratch is referenced by replayed
    # launches and must outlive this process' eager traffic.
    _captured_buckets: set = field(default_factory=set, repr=False)
    # The marker of the pooled entries this layer must not evict (see
    # :func:`_install_shared_4096`): what is in such an entry is this layer's
    # own route metadata, at addresses a graph may have recorded, so the bucket
    # binding below never gives a pinned entry back.
    _shared_4096_scratch: frozenset = field(default_factory=frozenset, repr=False)

    @classmethod
    def build(
        cls,
        *,
        num_local_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        runner_config: MoeRunnerConfig,
        device: torch.device,
    ) -> Sm12xNvfp4Experts:
        api = _flashinfer_moe()
        # The bucket ladder this layer can ever reach.  The kernel keeps one
        # workspace per bucket reached for the layer's life, so the ceiling is
        # the launch's own per-rank prefill bound (and, with chunking off, the
        # scheduler will still accept a first prefill of any length: that is
        # sliced below rather than widening the ladder to the context length).
        ceiling = max(
            cutedsl_moe_max_num_tokens(),
            get_server_args().max_prefill_buffer_tokens() or 0,
            prefill_capture_max_num_tokens(),
        )
        config = api["MoEConfig"](
            routing=api["RoutingConfig"](
                num_experts=num_local_experts,
                top_k=top_k,
            ),
            quant=api["QuantConfig"](
                weight=api["QuantFormat"].NVFP4, activation=api["QuantFormat"].NVFP4
            ),
            experts=api["ExpertConfig"](
                intermediate_size=intermediate_size,
                local_expert_offset=0,
                local_num_experts=num_local_experts,
            ),
            activation=_activation_config(api, runner_config),
            backend=api["BackendOptions"](candidates=(api["SM12xNvfp4Config"](),)),
            execution=api["ExecutionConfig"](tune_max_num_tokens=ceiling),
            # The sm12x kernel always reduces the routed rows into the output;
            # use_fused_finalize is a CUTLASS/trtllm knob and this backend
            # ignores it, so the SGLANG_FLASHINFER_MOE_FUSED_FINALIZE switch
            # deliberately does not reach here.
            finalize=api["MoEFinalizeConfig"](do_finalize=True),
        )
        runner = api["SM12xNvfp4Runner"](config, device)
        runner.check_support()
        runner.build()
        shared_4096 = frozenset()
        pool = getattr(runner_config, SHARE_4096_STAMP, None)
        if pool is not None:
            shared_4096 = _install_shared_4096(
                runner,
                pool,
                num_local_experts=num_local_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
            )
        if envs.SGLANG_PENNY_M16_BOTH.get():
            _install_m16_both(
                runner,
                runner_config,
                num_local_experts=num_local_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
            )
        if envs.SGLANG_QSA_STALL_DIAGNOSTICS.get():
            from sglang.srt.layers.attention.qsa.stall_diagnostics import (
                instrument_packed_prefill,
            )

            instrument_packed_prefill(runner)
        return cls(
            runner=runner, max_num_tokens=ceiling, _shared_4096_scratch=shared_4096
        )

    def prepare(
        self,
        *,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_weight_global_scale: torch.Tensor,
        w2_weight_global_scale: torch.Tensor,
        w13_input_scale_quant: torch.Tensor,
        w2_input_scale_quant: torch.Tensor,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        runner_config: MoeRunnerConfig,
        compress: bool = False,
        scale_cache: Optional[tuple] = None,
    ) -> Optional[str]:
        """Publish the donor's view onto the layer's own resident storage.

        Returns the reason this layer could *not* be packed when ``compress`` was asked
        for and the packer declined it, and None otherwise; a declined layer is left
        exactly as the unmodified backend leaves it, so the answer is a line in the
        startup log rather than a failed launch.

        ``SM12xNvfp4Config.prepare_weights`` is the only supported route to the
        layout this kernel reads: it takes the packed weights and *linear* E4M3
        block scales as they were loaded, swaps the gate/up halves, and returns
        the 128x4-swizzled scales the scaled MMA wants.  It returns its own
        ``contiguous()`` allocations, so simply handing those to the runner (or
        copying them into a same-shaped parameter and keeping the view) would
        leave the layer holding a second set of expert weights next to the
        parameters the loader still owns -- hundreds of MiB per layer.  Instead
        the result is written back into the registered parameters and the view
        entries alias that storage, which also keeps the pointers a captured
        graph recorded valid and lets a weight reload reuse this object.

        The registered scale parameters keep their checkpoint rank-3 shape (the
        loader and ``update_weights_from_disk`` address them that way); only the
        view reinterprets the same bytes as the donor's swizzled rank-5 layout.
        That is exact when the scale tiles need no padding, which is what the
        check below enforces for this geometry; a geometry that pads rebonds the
        parameter to the donor tensor instead, since the registered shape changes
        anyway (as it already does for the CUTLASS path's padded intermediate).
        """
        api = _flashinfer_moe()
        donor = api["SM12xNvfp4Config"].prepare_weights(
            w13_weight.view(torch.uint8),
            w13_weight_scale,
            w13_weight_global_scale.to(torch.float32),
            w2_weight.view(torch.uint8),
            w2_weight_scale,
            w2_weight_global_scale.to(torch.float32),
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=_activation_config(api, runner_config),
            source_format="modelopt",
            device=w13_weight.device,
        )
        prepared = {}
        for name, param, key, rows, columns in (
            (
                "w13_weight_scale",
                w13_weight_scale,
                "w1_scale",
                2 * intermediate_size,
                hidden_size,
            ),
            (
                "w2_weight_scale",
                w2_weight_scale,
                "w2_scale",
                hidden_size,
                intermediate_size,
            ),
        ):
            tensor = donor[key]
            if tensor.numel() != param.numel():
                raise ValueError(
                    f"flashinfer_sm12x_nvfp4 cannot repack {name} in place: the "
                    f"prepared scales need {tensor.numel()} elements, where one "
                    f"128x4 grid per expert over ({rows}, {columns // 16}) needs "
                    f"{_pad(rows, 128) * _pad(columns // 16, 4)} and the loaded "
                    f"parameter holds {param.numel()}"
                )
            prepared[key] = tensor
        w13_weight.data.copy_(donor["w1"])
        w2_weight.data.copy_(donor["w2"])

        declined = None
        if compress:
            declined = self._pack_scales(
                prepared,
                geometry=ScaleGeometry(
                    experts=num_local_experts,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                ),
                device=w13_weight.device,
                scale_cache=scale_cache,
            )
        if self.scales is None:
            # The incumbent path: write the donor's bytes back into the registered
            # parameters and let the view alias that storage.
            swizzled = {}
            for key, tensor in prepared.items():
                param = w13_weight_scale if key == "w1_scale" else w2_weight_scale
                param.data.view(tensor.shape).copy_(tensor)
                swizzled[key] = param.data.view(tensor.shape)
        else:
            # The packed layer publishes its scale view: either the process's canonical
            # scale scratch, which the modular chain rewrites and reads, or the stand-in a
            # load that needed the scratch only to verify the container gave back.  Either
            # way the monolithic launch decodes from the container and never reads these
            # bytes, and the layer itself holds nothing but the container.
            swizzled = {
                "w1_scale": self.scales.views[True],
                "w2_scale": self.scales.views[False],
            }
        if self._scales:
            resident_g1, resident_g2, resident_a1, resident_a2 = self._scales
        else:
            resident_g1 = torch.empty(
                num_local_experts, dtype=torch.float32, device=w13_weight.device
            )
            resident_g2 = torch.empty_like(resident_g1)
            # One FP32 element each: the runner reads the quantization multiplier
            # (1 / input_scale), which is what SGLang already keeps as
            # *_input_scale_quant, and it requires exactly a one-element tensor.
            resident_a1 = torch.empty(1, dtype=torch.float32, device=w13_weight.device)
            resident_a2 = torch.empty_like(resident_a1)
            self._scales = (resident_g1, resident_g2, resident_a1, resident_a2)
        resident_g1.copy_(w13_weight_global_scale.to(torch.float32).reshape(-1))
        resident_g2.copy_(w2_weight_global_scale.to(torch.float32).reshape(-1))
        resident_a1.copy_(w13_input_scale_quant.to(torch.float32).reshape(1))
        resident_a2.copy_(w2_input_scale_quant.to(torch.float32).reshape(1))

        view = {
            "w1": w13_weight.data,
            "w2": w2_weight.data,
            **swizzled,
            "w1_global_scale": resident_g1,
            "w2_global_scale": resident_g2,
            "w1_input_global_scale": resident_a1,
            "w2_input_global_scale": resident_a2,
        }
        if self.scales is not None:
            # What the packaged runner hands to the monolithic launch, and what the
            # modular chain asks to rebuild the two scale views it was given.
            view["w_scale_csf"] = self.scales
        if self.pack is None:
            self.pack = api["MoEWeightPack"]()
            self.view = view
            self.activation_pack = api["MoEActivationPack"]
        else:
            # Reload: keep one pack object and one view dict, so the runner, its
            # captured workspaces and the pointers any graph recorded all stay.  The
            # scale views are the same scratch regions, and a re-packed layer updates
            # them in place because they are derived from the same singleton.
            self.view.clear()
            self.view.update(view)
        self.pack.prepare_for(BACKEND_KEY, self.view)
        return declined

    def _pack_scales(
        self,
        prepared: dict,
        *,
        geometry: ScaleGeometry,
        device: torch.device,
        scale_cache: Optional[tuple] = None,
    ) -> Optional[str]:
        """Compress this layer's prepared scales, or explain why it is not profitable.

        The bytes are the donor's own swizzled result -- the same ones the incumbent
        path would have copied into the registered parameters -- so the encode happens
        once per layer, after the gate/up reorder, and the layer's prepared tensors can
        be released as soon as it returns.  Nothing here aliases them: the container
        owns its bytes.

        ``scale_cache`` is the opt-in warm start (see :mod:`.sm12x_csf_cache`): a
        ``(cache, tag, identity)`` triple, or None when the launch did not name
        ``SGLANG_SM12X_PACKED_SCALE_CACHE``.  On a hit the encode is skipped and the
        stored container is published; every refusal to use the file -- absent, stale
        identity, corrupt or incomplete bytes -- restores nothing, and the layer packs
        exactly as it would with the cache off, then stores what it packed once the
        same proofs below accept it.  The hit path is *not* trusted: it runs the same
        ``dispatch_check`` and the same byte-exact expansion against this load's
        prepared scales before the boot may say "encode skipped", so the cache
        replaces the encode and never the verification, and a re-packed reload
        (``self.scales`` already set) never consults it.  A store the filesystem
        refuses (permission, full disk, failed fsync or rename) is one warning, not a
        failed boot: the layer already holds the container this load packed and
        proved, and the cache is bytes any later launch can rebuild.  A caller that
        addressed a geometry the container disagrees with, or a device fault during
        the publish's host copy, still raises like the pack's own would.
        """
        if self.scales is not None:
            return None  # a reload keeps the container it already published
        w13_sf = prepared["w1_scale"].view(torch.uint8)
        w2_sf = prepared["w2_scale"].view(torch.uint8)
        scales, timing = None, {}
        if scale_cache is not None:
            cache, tag, identity = scale_cache
            scales = cache.restore(tag, identity, device, timing=timing)
        restored = scales is not None
        if scales is None:
            scales = Sm12xCompressedScales.pack(
                geom=geometry, w13_sf=w13_sf, w2_sf=w2_sf, device=device
            )
        if scales is None:
            return (
                "the container would not be smaller than the prepared scales, so the "
                "layer keeps them registered"
            )
        reason = scales.dispatch_check(CSF_LAUNCH)
        if reason is not None:
            raise ValueError(
                f"flashinfer_sm12x_nvfp4_penny cannot pack this layer: {reason}"
            )
        # Prove the container, while the bytes it was made from are still resident: a
        # packed layer that did not round-trip here would otherwise serve a different
        # model than the one that was loaded, silently.
        scales.expand_into(verify_against=(w13_sf, w2_sf))
        if restored:
            # Said only now: the file's bytes have cleared this load's own proofs.
            logger.info(
                "flashinfer_sm12x_nvfp4_penny restored this layer's packed expert "
                "block scales from the warm cache (%s): encode skipped -- %d B read "
                "in %.3f s (file verify %.3f s, rebuild %.3f s)",
                cache.path_for(tag, identity).name,
                timing.get("bytes", 0),
                timing.get("read_seconds", 0.0),
                timing.get("verify_seconds", 0.0),
                timing.get("rebuild_seconds", 0.0),
            )
        if not _scale_scratch_is_needed(self.runner, geometry):
            # The covered route: the packed decode launch and both modular staging
            # producers read the container, and no dispatch this runner can reach lands on
            # an operator that reads expanded scales, so the byte-exact check above was the
            # scratch's last reader.  Give it up: the layer publishes a 16-byte stand-in as
            # its prepared views and the end of the weight load returns the whole
            # allocation, before the KV pool is sized.  A restored container claimed the
            # same canonical scratch a fresh pack would, so it releases the same way.
            scales.release_scratch()
        self.scales = scales
        if scale_cache is not None and not restored:
            # Prove it to this load first, then let the next one skip the encode: the
            # store publishes atomically, so a crash or a concurrent writer mid-store
            # leaves the previous entry (or none) serving, never these bytes half-written.
            try:
                path = cache.store(tag, identity, scales, timing=timing)
            except OSError as error:
                # The warm start is an optimization over a layer this load has already
                # packed and proved in memory. Atomic replacement keeps any visible
                # entry complete, even if the final directory fsync fails.
                logger.warning(
                    "flashinfer_sm12x_nvfp4_penny could not store this layer's packed "
                    "expert block scales in the warm cache at %s (%s): this launch "
                    "keeps the container it just packed; until the entry appears, every "
                    "boot re-encodes this layer",
                    cache.path_for(tag, identity),
                    error,
                )
            else:
                logger.info(
                    "flashinfer_sm12x_nvfp4_penny stored this layer's packed expert "
                    "block scales for warm start: %s (%d B, %.3f s serialize + "
                    "%.3f s publish)",
                    path.name,
                    timing.get("bytes", 0),
                    timing.get("serialize_seconds", 0.0),
                    timing.get("write_seconds", 0.0),
                )
        if not restored:
            logger.info(
                "flashinfer_sm12x_nvfp4_penny packed this layer's expert block scales: %s",
                scales.report(),
            )
        return None

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        rows = hidden_states.shape[0]
        # A forward wider than the ceiling (an unchunked first prefill can be any
        # length) is sliced rather than widening the ladder: every bucket above
        # the ceiling would otherwise retain a workspace for the layer's life.
        pieces = [
            self._forward_rows(hidden_states[a:b], topk_ids[a:b], topk_weights[a:b])
            for a, b in token_slices(rows, self.max_num_tokens)
        ]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def _bound_scratch(self, rows: int) -> None:
        """Keep one eager scratch bucket per layer, plus every captured one.

        The runner has two scratch caches because it has two operator chains:
        ``_workspaces`` for the monolithic launch, keyed by the token bucket, and
        ``_native_workspaces`` for the modular route/FC1/FC2 chain, keyed by
        ``(token bucket, hidden_size, gate-up tactic)`` -- the tactic an applied
        package may choose for a bucket, carried after the bucket so this bound can
        ignore it. Which one a forward uses is the donor's
        shape heuristic (on 188 SMs it takes the modular chain for most of the
        buckets a long prefill reaches, and its Q1 data plus block scales are the
        bulk of the layer's scratch), so the bound is applied to both maps by
        bucket, which is the granularity both keys carry.

        Dropping an entry cannot change what any launch computes: every byte of
        that scratch is rewritten from the inputs on each call, and allocation is
        legal outside capture, so a width change costs one new request that
        torch's caching allocator serves from the freed block. The bucket this
        forward maps to is kept, and so is every bucket a capture recorded --
        those addresses are inside a graph. Pinning the bucket in both maps is
        deliberately coarse: the heuristic is deterministic per bucket, so the
        map that branch does not use stays empty at that key anyway, and a bucket
        whose two tactics are both in play keeps both of its entries.

        ponytail: per-layer scratch is the donor's rule (its persistent kernels
        keep private completion counters per layer), so the upgrade is a
        capacity-independent scratch pool handed in by the caller -- which is what
        :data:`SHARE_4096_ENV` does for the packed intermediate pair, while the
        counters and route metadata stay layer-private here.  Only the 4096
        pooled key is pinned against this bound; smaller pooled buckets evict
        like any other (both their pooled and their raw entries) and rebuild as
        host-side views of the pool on the next launch, so a wandering bucket
        ladder accumulates no route metadata per pooled bucket.
        """
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket

        # noqa: SLF001 (donor-owned caches; both are plain dicts keyed by bucket)
        monolithic = self.runner._workspaces
        native = self.runner._native_workspaces
        capacity = map_to_hybrid_bucket(rows, self.max_num_tokens)
        if torch.cuda.is_current_stream_capturing():
            # This capture is about to reference the bucket it warms, in
            # whichever branch it takes, including one already warm.
            self._captured_buckets.add(capacity)
            return
        for held in tuple(monolithic):
            if held != capacity and held not in self._captured_buckets:
                del monolithic[held]
        for held in tuple(native):
            bucket = held[0] if isinstance(held, tuple) else held
            pooled_4096 = (
                isinstance(held, tuple)
                and len(held) == 4
                and held[2] in self._shared_4096_scratch
                and bucket == SHARE_4096_ROWS
            )
            if (
                bucket != capacity
                and bucket not in self._captured_buckets
                and not pooled_4096
            ):
                # A pinned pooled entry keeps this layer's route metadata and
                # the shared pointers, and giving it back would only
                # re-allocate both.
                del native[held]

    def _forward_rows(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        api = _flashinfer_moe()
        self._bound_scratch(hidden_states.shape[0])
        act = self.activation_pack(
            hidden_states_q=hidden_states,
            hidden_states_scale=None,
            topk_ids=topk_ids.contiguous(),
            topk_weights=topk_weights.contiguous(),
            routing_input_mode=api["RoutingInputMode"].PackedPrecomputed,
        )
        # pack_inputs allocates the layer's output buffer, so the symmetric
        # memory scope has to be open before it runs, not only around the launch.
        with use_symmetric_memory(
            get_tp_group(), disabled=not is_allocation_symmetric()
        ):
            inputs = self.runner.pack_inputs(act, self.pack)
            return self.runner.forward(inputs, tactic=-1)


def _scale_scratch_is_needed(runner, geometry: ScaleGeometry) -> bool:
    """Whether a launch of ``runner`` could still ask a packed layer to expand its scales.

    The packaged runner answers for its own dispatch policy -- a forced modular chain may
    land on either swap-AB producer, and an FC1 tile the staging refuses may only be fed by
    an expansion -- because the tile pair a forward uses is the runner's arithmetic, not this
    file's.  A package that cannot answer keeps the scratch, which is what the mode did
    before the question was asked: correct, resident, and one log line short of the release.
    """
    always = getattr(runner, "_packed_modular_always", None)
    if always is None:
        logger.debug(
            "the installed FlashInfer cannot answer whether its modular chain always stages "
            "the container, so this layer keeps the canonical scale scratch resident"
        )
        return True
    return not always(geometry.hidden_size)


def _activation_config(api: dict, runner_config: MoeRunnerConfig):
    if runner_config.is_gated:
        if runner_config.activation not in _GATED_ACTIVATIONS:
            raise ValueError(
                f"flashinfer_sm12x_nvfp4 supports only {_GATED_ACTIVATIONS} for a "
                f"gated MoE, got {runner_config.activation!r}"
            )
        limit = runner_config.gemm1_clamp_limit or runner_config.swiglu_limit
        if limit is None:
            return api["SwiGLU"]()
        return api["SwiGLU"](limit=float(limit))
    if runner_config.activation not in _UNGATED_ACTIVATIONS:
        raise ValueError(
            f"flashinfer_sm12x_nvfp4 supports only {_UNGATED_ACTIVATIONS} for an "
            f"ungated MoE, got {runner_config.activation!r}"
        )
    return api["ReLU2"]()


@dataclass
class FlashInferSm12xNvfp4MoeQuantInfo(MoeQuantInfo):
    """Payload for the SM12x NVFP4 fused experts of one layer."""

    experts: Sm12xNvfp4Experts


# One implementation behind both selectors: the pool is keyed on the name the
# launch chose, so the family registers itself twice and dispatches identically.
@register_fused_func("none", "flashinfer_sm12x_nvfp4_penny")
@register_fused_func("none", "flashinfer_sm12x_nvfp4")
def fused_experts_none_to_flashinfer_sm12x_nvfp4(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    assert isinstance(
        quant_info, FlashInferSm12xNvfp4MoeQuantInfo
    ), f"Unexpected quant_info type for flashinfer_sm12x_nvfp4: {type(quant_info)}"
    assert (
        not runner_config.apply_router_weight_on_input
    ), "apply_router_weight_on_input is not supported for FlashInfer SM12x NVFP4 MoE"
    topk_output = dispatch_output.topk_output
    assert TopKOutputChecker.format_is_standard(topk_output), (
        "flashinfer_sm12x_nvfp4 routes on explicit topk ids, so it needs a "
        f"standard TopKOutput, got {topk_output.format}"
    )
    hidden_states = dispatch_output.hidden_states
    assert hidden_states.dtype is torch.bfloat16, (
        "flashinfer_sm12x_nvfp4 quantizes its own activations and takes BF16 "
        f"hidden states, got {hidden_states.dtype}"
    )
    assert (
        hidden_states.is_contiguous()
    ), "flashinfer_sm12x_nvfp4 needs contiguous hidden states"
    assert dispatch_output.hidden_states_scale is None, (
        "flashinfer_sm12x_nvfp4 quantizes BF16 activations itself; a pre-quantized "
        "dispatch (SGLANG_MOE_NVFP4_DISPATCH) is not supported here"
    )
    output = quant_info.experts.forward(
        hidden_states,
        topk_output.topk_ids.to(torch.int32),
        topk_output.topk_weights.to(torch.float32),
    )
    return StandardCombineInput(hidden_states=output)
