"""Compressed SM12x NVFP4 expert block scales for the Flash-Next TP1 target.

The production form of the codec qualified on the RTX PRO 6000 in
``scripts/pennyroyal/flashinfer/sm12x_csf`` (bundle HEAD
``19ec240100aba8b94c27df7e6f0604ceca740cc0``, harness config 28): the 4-bit
range-plus-literal E4M3 expert-scale container whose gate/up streams are in
*consuming-N-tile* order and whose down stream is in physical address order, decoded by the
``csf`` staging of the packaged FlashInfer ``moe_nvfp4_w4a4`` kernel.  One startup selector
picks it, ``--moe-runner-backend flashinfer_sm12x_nvfp4_penny`` (read once, at launch), and
:meth:`Sm12xNvfp4Experts.prepare` compresses a layer once from the bytes its donor
``prepare_weights`` produced and then releases the layer's registered scale parameters -- so
the container is that layer's only resident copy of its block scales.  Packing peaks at one
layer of prepared scales plus one container, and the release happens inside weight
postprocessing, before the KV pool is sized.  ``flashinfer_sm12x_nvfp4`` -- the same kernels,
the same runner and the same weight view -- is the selector that leaves each layer's prepared
scales registered exactly as they were.

Two launch shapes, one container:

* The **monolithic decode launch** hands the container to the kernel, which decodes a 32-byte
  scale group per warp (per lane, for the tile-ordered projections) straight into the swizzled
  shared-memory tile the MMA reads.  No expanded scale copy exists anywhere on that path, and
  it never touches the scratch.
* The **modular prefill chain** (route, FC1/act/Q1, FC2/finalize) keeps the donor's stock
  operators, which take the prepared ``[E, pad128(rows), pad4(K/16)]`` tensors, so
  :meth:`Sm12xCompressedScales.expand_into` rewrites this layer's chosen compressed *or* raw
  entries byte-exactly into one canonical scratch that every layer shares
  (:class:`ScaleScratch`).  Scratch and workspace are allocated during weight postprocessing --
  so before automatic KV sizing, with their whole footprint reported -- and the expansion
  allocates nothing and reads no device value, which makes it legal eagerly, under CUDA stream
  capture, and on graph replay.  Where the packaged staging producers cover every dispatch the
  launch can reach (``SM12xNvfp4Runner._packed_modular_always``), nothing after the load reads
  that scratch, the layer publishes a 16-byte stand-in as its prepared views instead, and the end
  of the weight load returns the whole allocation -- see
  :meth:`Sm12xCompressedScales.release_scratch`.

Container, per ``(expert, matrix)`` (``matrix`` = one projection's prepared swizzled scale
slab, encoded independently; the experiment's README carries the derivations):

* one 15-byte value window ``[base, base + 14]``: widest cover, lowest base on ties, never
  wrapping past ``0xFF``.  Codes 0..14 return ``base + code``; code 15 returns the exact
  original byte from the literal stream, so non-canonical E4M3 patterns (``0x7F``, ``0xFF``)
  survive bit for bit.
* 4-bit codes, two per byte, low nibble first.  The stream is the matrix in its own group
  order: physical address order for the down projection; for gate/up, each 512-byte swizzle
  block rewritten as its two 256-byte parity halves (the 32 aligned 8-byte segments of one
  N-tile parity in address order, then the other parity's), so one group of 32 scales is
  exactly what one consuming CTA keeps.  The permutation stays inside one physical block, both
  parities of every block are stored once, and the container is the same length in either
  order.
* one uint8 literal start per group of 32 scales, one uint16 absolute literal index per 256
  scales with two packed into one uint32, and literals contiguous in stream order.
* A matrix that would not get smaller, whose literal index would leave the uint16 space, or
  whose length is not a multiple of 256 is flagged **raw**, and a raw matrix keeps only its own
  exact prepared bytes -- in physical address order, which is what the donor's cp.async staging
  addresses -- at its descriptor offset.  No path keeps a full raw slab resident.

The blob is region-major with one uniform stride per projection (code streams, then anchors,
then relative starts, then the literal streams, then the raw slabs) so the expander reads every
stream through a strided view instead of materialising index tables.  That holds exactly when a
matrix's stream lengths are themselves multiples of 16, which
:func:`compression_rejection_reason` requires; the descriptor carries the same offsets those
views imply, which :meth:`Sm12xCompressedScales.pack` asserts on the host before uploading.

The expander takes the shortcut this layout allows.  A projection's literal sub-region holds its
matrices' escaping bytes in destination row order and with no gaps, so for a chunk of
contiguous destination rows the absolute literal-index plane is the *inclusive cumsum of the
chunk's flattened escape flags* -- one scan, no per-row bases, no group tables -- and the chunk
base is free because the gather runs on a slice of the blob that starts one byte below it.  A
lane that does not escape gathers the previous literal and the select discards it; a raw matrix
is given a marker no code can reach, so its scan contributes nothing.  One ``[242 x 256]``
uint16 table turns a code byte into its two destination bytes already in address order, which
is what keeps the whole expansion to seven operations per chunk.

ponytail: the expansion re-touches its chunk a few times (the int32 plane is the wide one), so
a modular prefill that falls back to it pays roughly twenty byte-touches per scale byte -- and
only that fallback pays it at all, because decode and every covered prefill dispatch decodes
inside the kernel.  The upgrade is one fused decompress
kernel in the same packaged module; the container, the descriptor and this file's public
surface do not change.

Donor identity belongs to the packaging manifest, not to this file: FlashInfer Python
0.7.5.post1 at upstream ``61f84d72101563f78f51598dc4d9d82c24197055``, whose
``flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_nvfp4_w4a4.py`` (stock digest
``b91b043293176c7cb1e8833c1a86a0197f2d81416071fcbbb34b6b019812127f``) carries the matching
``csf`` staging and whose ``runners.py`` carries the container plumbing that reaches it.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from sglang.srt.layers.moe.utils import MoeRunnerBackend

logger = logging.getLogger(__name__)

# --- container constants: the other copy is the packaged kernel's CSF_* block ---------
GROUP = 32  # scales per encoded group == one warp decode unit
BLOCK = 256  # scales per uint16 literal base index
PHYS = 512  # bytes of one 128 rows x 4 scale columns swizzle block
GROUPS_PER_BLOCK = BLOCK // GROUP  # 8 encoded groups per literal base index
RUNS = PHYS // 16  # 16-byte swizzle runs per physical block
PARITIES = 2  # the two N-tile parities a run's halves belong to
SEG = 8  # scales per aligned segment == one packed lane word
SPAN = 15  # codes 0..14 return base + code
ESC = 15  # the escape code
MAX_BASE = 256 - SPAN  # 241: the window never wraps past 0xFF
MAX_LITERAL = 1 << 16  # uint16 literal-index space, per matrix
NO_ESCAPE = 0xFF  # a raw matrix's marker: its placeholder code expands to 0

FMT_RAW = 0
FMT_CSF = 1  # decoded, groups in physical address order
FMT_CSFT = 2  # decoded, groups in consuming-N-tile order (gate/up only)

KIND_GATE, KIND_UP, KIND_DOWN = 0, 1, 2
DESC_WORDS = 5  # code_off, esc_off, anc_off, rel_off, base | fmt << 8 | n_lit << 16
DESC_BYTES = DESC_WORDS * 4
META_WORDS = 4  # per destination row: LUT row, literal base, marker, raw offset
META_LUT, META_LIT, META_MARK, META_RAW = 0, 1, 2, 3

# The mask this integration packs for: tile-ordered gate and up in k_gemm1 beside a physically
# ordered down in k_gemm2 -- the qualified config 28.  Its physically ordered gate/up bits stay
# clear, so ``dispatch_check`` must catch a projection stored in an order this mask would
# cp.async instead of decode.
CSF_DOWN = 4
CSF_GATE_TILE = 8
CSF_UP_TILE = 16
CSF_LAUNCH = CSF_GATE_TILE | CSF_UP_TILE | CSF_DOWN

ALIGN = (
    16  # every region starts 16B aligned: kernel and expander both read uint32 words
)
TAIL_PAD = 16  # keeps the int32 alias of a short blob legal; nothing reads into it

# Rows per expansion chunk, and the budget the workspace may not exceed.  The chunk is the
# unit of the temporary planes -- four bytes of scan, two of decoded scales, one of gathered
# literals and one of escape markers per scale byte -- so the budget sets the chunk height and
# the chunk height sets how many kernels one expansion enqueues.  Both numbers are reported by
# ScaleScratch.report(): the canonical region the mode exists to share, and this workspace,
# which is retained next to it rather than free.
EXPAND_ROWS = 96
WORKSPACE_BYTES = 64 << 20
WORKSPACE_BYTES_PER_SCALE = 8


def _align(off: int) -> int:
    return -(-off // ALIGN) * ALIGN


# --- the two orderings ----------------------------------------------------------------
def torder_bytes(sf: np.ndarray) -> np.ndarray:
    """Permute a gate/up matrix into consuming-N-tile order (see the module docstring)."""
    b = np.ascontiguousarray(sf)
    if b.dtype != np.uint8 or b.ndim != 1 or b.size % PHYS:
        raise ValueError("tile order needs a flat uint8 matrix of whole 512B blocks")
    return np.ascontiguousarray(
        b.reshape(-1, RUNS, PARITIES, SEG).transpose(0, 2, 1, 3).reshape(-1)
    )


def torder_restore(sf: np.ndarray) -> np.ndarray:
    """Inverse of :func:`torder_bytes`: tile order back to physical address order."""
    b = np.ascontiguousarray(sf)
    if b.dtype != np.uint8 or b.ndim != 1 or b.size % PHYS:
        raise ValueError("tile order needs a flat uint8 matrix of whole 512B blocks")
    return np.ascontiguousarray(
        b.reshape(-1, PARITIES, RUNS, SEG).transpose(0, 2, 1, 3).reshape(-1)
    )


def choose_base(sf: np.ndarray) -> int:
    """The byte value b <= 241 whose window [b, b+14] covers the most bytes."""
    hist = np.bincount(sf.astype(np.uint16).ravel(), minlength=256).astype(np.int64)
    csum = np.zeros(257, dtype=np.int64)
    np.cumsum(hist, out=csum[1:])
    cover = csum[SPAN:] - csum[: 256 - SPAN + 1]  # the windows b = 0..241
    return int(np.flatnonzero(cover == int(cover.max()))[0])


def encode_matrix(sf: np.ndarray) -> Optional[dict]:
    """Encode one prepared scale matrix, or None when it has to stay raw.

    The window search, the nibble packing, the per-group uint8 starts and the per-block uint16
    anchors are the qualified rules; ``sf`` must already be in the order its projection stores
    (see :func:`torder_bytes`).
    """
    sf = np.ascontiguousarray(sf)
    if sf.dtype != np.uint8 or sf.ndim != 1:
        raise TypeError("encode_matrix takes a flat uint8 array")
    n = sf.size
    if n % BLOCK:  # ragged matrices keep the donor's staging: no partial groups
        return None
    base = choose_base(sf)
    d = sf.astype(np.int32) - base
    code = np.where((d >= 0) & (d < SPAN), d, ESC).astype(np.uint8)
    esc = code == ESC
    n_lit = int(esc.sum())
    n_blocks = n // BLOCK
    grp = esc.reshape(n_blocks, GROUPS_PER_BLOCK, GROUP).sum(axis=2)
    in_blk = np.cumsum(grp, axis=1, dtype=np.int64) - grp  # exclusive, per group
    blk_start = np.zeros(n_blocks, dtype=np.int64)
    if n_blocks > 1:
        np.cumsum(grp.sum(axis=1, dtype=np.int64)[:-1], out=blk_start[1:])
    if n_lit > MAX_LITERAL or int(blk_start.max(initial=0)) >= MAX_LITERAL:
        return None
    codes = (code[0::2] | (code[1::2] << 4)).astype(np.uint8)
    if n // 2 + n_lit + 2 * n_blocks + n // GROUP >= n:  # not a win
        return None
    return {
        "base": base,
        "n_lit": n_lit,
        "codes": codes,
        "lits": sf[esc],  # codespell:ignore lits
        "anchors": blk_start.astype(np.uint16),
        "rels": in_blk.astype(np.uint16).astype(np.uint8).ravel(),
    }


# --- geometry -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ScaleGeometry:
    """One layer family's expert-scale geometry and the stream sizes it implies.

    A *matrix* is one projection's prepared scale slab: ``intermediate * (hidden/16)`` bytes
    of gate or up, ``hidden * (intermediate/16)`` of down.  A *destination row* is one matrix
    of one canonical slab -- ``2 * expert + kind`` in the w13 slab, ``expert`` in the w2 slab
    -- which is the order the expander writes and the order its literals are stored in.
    """

    experts: int
    hidden_size: int
    intermediate_size: int

    @classmethod
    def for_layer(
        cls, *, num_experts: int, hidden_size: int, intermediate_size: int
    ) -> ScaleGeometry:
        """The geometry of a gated MoE layer, from the sizes the backend already knows.

        These are the *unpadded* shapes the packed weights and the swizzled scales are built
        from, so the container can be checked against the same numbers the loader used.
        """
        return cls(
            experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )

    @property
    def n13(self) -> int:
        return self.intermediate_size * (self.hidden_size // 16)

    @property
    def n2(self) -> int:
        return self.hidden_size * (self.intermediate_size // 16)

    def slab13(self) -> int:
        return self.experts * 2 * self.n13

    def slab2(self) -> int:
        return self.experts * self.n2

    def prepared_shape13(self) -> tuple:
        """The donor layout: ``[E, 2*I, H/16]``, gate half first."""
        return (self.experts, 2 * self.intermediate_size, self.hidden_size // 16)

    def prepared_shape2(self) -> tuple:
        """The donor layout: ``[E, H, I/16]``."""
        return (self.experts, self.hidden_size, self.intermediate_size // 16)

    def prepared_shape(self, w13: bool) -> tuple:
        return self.prepared_shape13() if w13 else self.prepared_shape2()

    def matrix_bytes(self, w13: bool) -> int:
        return self.n13 if w13 else self.n2

    def destination_rows(self, w13: bool) -> int:
        return self.experts * (2 if w13 else 1)


def compression_rejection_reason(
    geom: ScaleGeometry, *, is_gated: bool, swiglu_default: bool
) -> Optional[str]:
    """Why this geometry cannot carry the container, or None.

    Every clause is a rule the format or the two stagings need, not a preference.  The
    compressed staging replaces the fused SwiGLU gate/up copies and the flat down copies, so
    the swizzled grids must need no padding at all -- which is also what the fused staging's
    ``nrow = n0 + kind * I`` arithmetic and the even gate/up split of ``w13_sf`` require, and
    what the experiment's ``I % 128 == 0`` precondition said.  A matrix that is not a whole
    number of 256-scale blocks cannot be indexed (and not a whole number of 512-byte blocks
    cannot be reordered), and the per-matrix stream lengths must themselves be multiples of 16
    for one stride per projection to need no padding.  The answer depends only on
    startup-resolved configuration, so an unsupported use is refused before a byte is packed.
    """
    if not is_gated or not swiglu_default:
        return (
            "the compressed staging replaces the fused SwiGLU gate/up and flat down copies "
            "only, so an ungated or clamped activation cannot use it"
        )
    if geom.experts < 1:
        return "a compressed expert-scale container needs at least one expert"
    if geom.hidden_size % 128 or geom.intermediate_size % 128:
        return (
            "the prepared scale grid must need no padding and the gate/up halves must start "
            "on a 128-scale row: hidden_size % 128 and intermediate_size % 128, got "
            f"{geom.hidden_size} and {geom.intermediate_size}"
        )
    for name, n in (("w13", geom.n13), ("w2", geom.n2)):
        if n % (GROUP * ALIGN):
            return (
                f"{name} scale matrix is {n} bytes; the container needs a multiple of "
                f"{GROUP * ALIGN} so its {GROUP}-scale groups, its per-group starts and its "
                "code streams are all 16-byte aligned without per-matrix padding"
            )
        if (2 * n) // BLOCK % (2 * ALIGN):
            return (
                f"{name} anchor stream is {(2 * n) // BLOCK} bytes, not a multiple of "
                f"{2 * ALIGN}: one stride per projection would need per-matrix padding"
            )
    return None


# --- the startup gate ---------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CompressionRequest:
    """Everything the gate reads about one layer, resolved by the caller.

    Plain values rather than ``ServerArgs`` or the layer: the answer is startup-
    determined, rank-uniform and testable, and a gate that took the whole argument
    object would hide which rules it actually applies.
    """

    geometry: ScaleGeometry
    is_gated: bool
    swiglu_default: bool
    tp_size: int
    moe_tp_size: int
    moe_ep_size: int
    a2a_backend: str
    concurrent_streams: bool
    batch_overlap: bool
    weight_cache: bool
    cpu_offload: bool
    speculative_algorithm: Optional[str]
    draft_quantization: Optional[str]


def launch_rejection_reason(request: CompressionRequest) -> Optional[str]:
    """Why this launch cannot carry packed expert scales, or None.

    The geometry rules are the container's own; the rest are the concurrency and
    lifetime facts the single shared scratch depends on.  Each one is a startup-time
    refusal rather than a runtime fallback, because the alternative is a launch that
    reads scales nobody wrote -- and because the mode is opt-in, a refusal costs an
    operator nothing that the default does not already do.
    """
    geometry_reason = compression_rejection_reason(
        request.geometry,
        is_gated=request.is_gated,
        swiglu_default=request.swiglu_default,
    )
    if geometry_reason:
        return geometry_reason
    if request.tp_size != 1:
        return (
            f"tp_size={request.tp_size}: the packed scale format is qualified on the "
            "single device, and the scratch that makes the modular prefill path work is "
            "one buffer per process"
        )
    if request.moe_tp_size != 1 or request.moe_ep_size != 1:
        return (
            f"moe_tp_size={request.moe_tp_size}, moe_ep_size={request.moe_ep_size}: a "
            "sharded expert tensor has no packed form here"
        )
    if request.a2a_backend != "none":
        return (
            f"moe_a2a_backend={request.a2a_backend!r}: the packed container serves the "
            "pre-routed standard dispatcher only"
        )
    if request.concurrent_streams:
        return (
            "--enable-pdmux: decode and split prefill may then run concurrently on "
            "separate streams, and both would rewrite the one canonical scale scratch"
        )
    if request.batch_overlap:
        return (
            "two-batch/single-batch overlap: two MoE forwards may then be in flight on "
            "different streams, and each would rewrite the one canonical scale scratch"
        )
    if request.weight_cache:
        return (
            "--weight-cache-mode other than off: the parameters the container replaces "
            "are the daemon's IPC-shared copies, so a per-process packed container would "
            "not be the layer's own and could not be released"
        )
    if request.cpu_offload:
        return (
            "--cpu-offload-gb / --offload-group-size: the generic offloader returns "
            "parameters to the host after postprocessing, while the container and the "
            "scratch are device-side by construction"
        )
    if request.speculative_algorithm and (
        request.draft_quantization or ""
    ).lower() not in (
        "",
        "none",
        "unquant",
        "unquantized",
    ):
        return (
            f"a {request.draft_quantization} draft under --speculative-algorithm "
            f"{request.speculative_algorithm}: the draft would want the one canonical "
            "scale scratch too, and this mode keeps the draft exactly as the unmodified "
            "backend leaves it (the maintained FR-Spec launch drafts unquantized)"
        )
    return None


# --- what the installed FlashInfer must be able to do ---------------------------------
#: The keyword-only additions the packed launch makes to the donor's entry point -- the
#: container, its descriptor, the mask the container's stored orders were verified against
#: (which is what licenses a stand-in prepared-scale binding), the staged-byte dump and the
#: launched parts.
PACKED_LAUNCH_KEYWORDS = ("csf", "blob", "desc", "csf_verified", "capture", "parts")

#: The container additions the modular prefill entries make, so a packed layer can tell
#: at load time whether its prefill expands or stages in the kernel.
PACKED_MODULAR_KEYWORDS = ("csf", "blob", "desc")


def _absent_parameters(function, names) -> list:
    import inspect

    parameters = getattr(function, "__signature__", None)
    if parameters is None:
        parameters = inspect.signature(function).parameters
    return [name for name in names if name not in parameters]


def packaging_rejection_reason() -> Optional[str]:
    """Why the *installed* FlashInfer cannot serve a packed container, or None.

    The stock 0.7.5.post1 runner accepts the same view keys, finds ``w_scale_csf`` in the dict
    and ignores it: it would launch against the shared canonical scratch and read whichever
    layer was expanded last, quietly, with every digest in this packaging still correct.  So
    the mode is tied to the facts that make the packed launch real rather than to a version
    string -- and all of them are read off what is importable right now:

    * ``flashinfer.fused_moe.runners`` resolves the container out of the weight view (the
      helper that raises rather than ignores a malformed one), and the packed launch inputs
      carry it;
    * the monolithic CuTe-DSL entry point takes the container as keyword-only arguments;
    * both modular prefill entry points do too, which is what lets a covered dispatch skip
      the whole-layer expansion; without them the runner would only ever expand, a package
      that answers here says so at load rather than raising on the first packed prefill.

    Anything else -- a wheel reinstalled over the image's, an image built without the mailbox,
    a future FlashInfer that moved the seam -- answers here, at load time, before a layer packs.
    """
    try:
        from flashinfer.fused_moe import runners
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_nvfp4_w4a4
    except (
        Exception
    ) as error:  # not importable at all: the caller already refused the backend
        return f"flashinfer.fused_moe is not importable here ({type(error).__name__}: {error})"
    missing = []
    if getattr(runners, "_sm12x_csf_container", None) is None:
        missing.append("the runner does not read w_scale_csf out of the weight view")
    if getattr(runners._SM12xNvfp4Bf16Inputs, "csf", _NO_ATTRIBUTE) is _NO_ATTRIBUTE:
        missing.append("the packed launch inputs carry no container")
    parameters = getattr(moe_nvfp4_w4a4.run_moe_w4a4, "__signature__", None)
    if parameters is None:
        import inspect

        parameters = inspect.signature(moe_nvfp4_w4a4.run_moe_w4a4).parameters
    absent = [name for name in PACKED_LAUNCH_KEYWORDS if name not in parameters]
    if absent:
        missing.append(
            f"the CuTe-DSL entry point takes no {', '.join(absent)} argument"
        )
    try:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
            moe_fp4_fc1_act_q1,
            moe_fp4_fc2_finalize,
        )

        modular = (
            (
                "FC1/act/Q1",
                moe_fp4_fc1_act_q1.cute_dsl_sm12x_route_fc1_act_q1_nvfp4,
            ),
            ("FC2/finalize", moe_fp4_fc2_finalize.cute_dsl_sm12x_fc2_finalize_nvfp4),
        )
        for arm, function in modular:
            absent = _absent_parameters(function, PACKED_MODULAR_KEYWORDS)
            if absent:
                missing.append(
                    f"the modular {arm} entry point takes no {', '.join(absent)} argument"
                )
    except (ImportError, AttributeError) as error:
        missing.append(f"the modular prefill entries are not there ({error})")
    if missing:
        return (
            "; ".join(missing)
            + ". Rebuild the pinned FlashInfer with scripts/pennyroyal/flashinfer/install.py "
            "(it applies patches/sm12x-csf-source.patch); this is a *source* identity, not a "
            "version -- 0.7.5.post1 answers the same way before the mailbox is applied and "
            "after it, and only the patch makes the difference."
        )
    return None


_NO_ATTRIBUTE = object()


# --- where the serving target is chosen -----------------------------------------------
class TargetRequest:
    """What the target preflight reads about a launch, resolved by the caller.

    The same shape of answer as :class:`CompressionRequest` and deliberately separate: this is
    asked once, of the runner, before a model exists -- so the layer geometry, the activation
    and the MoE shard sizes are not answers it can use, and must not need.
    """

    def __init__(
        self,
        *,
        moe_runner_backend: str,
        quantization: Optional[str],
        is_draft_worker: bool,
        tp_size: int,
        a2a_backend: str,
        concurrent_streams: bool,
        batch_overlap: bool,
        weight_cache: bool,
        cpu_offload: bool,
        speculative_algorithm: Optional[str],
        draft_quantization: Optional[str],
    ):
        self.moe_runner_backend = moe_runner_backend
        self.quantization = quantization
        self.is_draft_worker = is_draft_worker
        self.tp_size = tp_size
        self.a2a_backend = a2a_backend
        self.concurrent_streams = concurrent_streams
        self.batch_overlap = batch_overlap
        self.weight_cache = weight_cache
        self.cpu_offload = cpu_offload
        self.speculative_algorithm = speculative_algorithm
        self.draft_quantization = draft_quantization


#: The private packing flag this selector replaces, named so that retiring it is one string
#: to check rather than a search. Nothing reads it: it is not a field on ``environ``, not a
#: case in the launcher, not forwarded by Compose or the configurator, so an operator who
#: still exports it gets the launch that variable would always have produced on its own,
#: which is nothing. The one migration this release performs is in the message that refuses
#: a packed request an image published before the selector dropped.
RETIRED_PACKED_FLAG = "SGLANG_SM12X_COMPRESSED_EXPERT_SCALES"

#: The quantization the container reads: ModelOpt's NVFP4 checkpoint, whose MoE block scales
#: are what the donor's ``prepare_weights`` swizzles and this mode then packs.
SUPPORTED_TARGET_QUANTIZATIONS = ("modelopt_fp4", "nvfp4")

#: The two public selectors of the SM12x NVFP4 kernel family, one representation each:
#: the donor's prepared block scales, and the packed container.  Both run the same kernels;
#: only the Penny name packs, and it is the whole of what that name asks for.  Derived from
#: the enum so the id an operator types, the id the pool dispatches on and the id these
#: messages name cannot drift apart.
PREPARED_SCALE_SELECTOR = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4.value
PACKED_SCALE_SELECTOR = MoeRunnerBackend.FLASHINFER_SM12X_NVFP4_PENNY.value


def draft_selector_rejection(speculative_moe_runner_backend) -> Optional[str]:
    """Why a *draft* cannot be asked to pack, for CLI and programmatic arguments alike.

    Packed expert block scales are the target model's NVFP4 experts; a draft's MoE is
    quantized by its own checkpoint, and the maintained FR-Spec launch drafts unquantized on
    CUTLASS.  This is the one guard, asked of server-arg resolution, so the CLI and a launch
    assembled from kwargs are refused in the same sentence: both MoE backend arguments share
    one choice list -- the name is a real runner backend, and it is the draft that cannot be
    asked to pack it -- and the draft keeps every runner it could be given before.  A packed
    draft that was not refused would fall through to the Triton runner with a
    packed-looking config.
    """
    value = getattr(
        speculative_moe_runner_backend, "value", speculative_moe_runner_backend
    )
    if value != PACKED_SCALE_SELECTOR:
        return None
    return (
        f"--speculative-moe-runner-backend {PACKED_SCALE_SELECTOR} asks a draft to pack; "
        f"packed expert block scales are the target model's selection alone. Draft on "
        f"{PREPARED_SCALE_SELECTOR}, on cutlass, or leave the draft selector unset and the "
        f"launch will pick the unquantized draft runner"
    )


def selector_packs_scales(moe_runner_backend) -> bool:
    """Whether this selection asks the SM12x kernels to pack a model's expert scales.

    One question in one place: packing is the entire difference between the two names of
    the family, and the sites that have to know it -- the loader, the launch's own
    validation, and the load that must say whether it served what it was given -- ask this
    rather than comparing ids at each of them.
    """
    return (
        getattr(moe_runner_backend, "value", moe_runner_backend)
        == PACKED_SCALE_SELECTOR
    )


def target_rejection_reason(request: TargetRequest) -> Optional[str]:
    """Why this *selected* target cannot serve packed expert scales, or None.

    Asked of the runner that chose the model, before the model exists.  It is here rather than
    only in the quantization method's own seam because that seam is reached when the target is
    already ModelOpt NVFP4: an FP8 or BF16 launch with the flag saved in the environment would
    otherwise be accepted, unused, and the operator would read the memory profile they asked to
    avoid as the mode not working.

    A *draft* is exempt from the target rules -- the maintained FR-Spec launch drafts
    unquantized and its runner must not be refused for that -- but a quantized draft is not,
    because a second packed model would want a second canonical scratch.
    """
    if request.is_draft_worker:
        if request.draft_quantization not in (None, "", "unquant"):
            return (
                f"a {request.draft_quantization} draft would pack its own expert scales and "
                "want its own canonical scratch, which this mode does not keep"
            )
        return None
    if request.moe_runner_backend != PACKED_SCALE_SELECTOR:
        return (
            f"the selected MoE runner backend is {request.moe_runner_backend}; packed expert "
            f"scales are staged by the {PACKED_SCALE_SELECTOR} kernels alone "
            f"({PREPARED_SCALE_SELECTOR} is the same kernel with the prepared scales)"
        )
    if (request.quantization or "").lower() not in SUPPORTED_TARGET_QUANTIZATIONS:
        return (
            f"the selected target quantization is {request.quantization or 'none'}; packed "
            "expert block scales read a ModelOpt NVFP4 checkpoint's MoE block scales"
        )
    if request.tp_size != 1:
        return (
            f"tensor parallelism is {request.tp_size}: every rank would need its own "
            "canonical scale scratch, and one packed TP1 layer's bytes are not the shard this "
            "launch would load"
        )
    if request.a2a_backend not in ("none", ""):
        return (
            f"the {request.a2a_backend} all-to-all dispatch moves expert ids between the "
            "routing and the launch, and the packed staging decodes the matrix each local "
            "expert was given"
        )
    if request.concurrent_streams:
        return "pdmux runs concurrent streams, and the one scratch has no owner across them"
    if request.batch_overlap:
        return (
            "batch overlap schedules the next layer's launch before this one's scale rewrite "
            "is known complete"
        )
    if request.weight_cache:
        return (
            "the CUDA-IPC weight cache registers these parameters in another process, which "
            "cannot follow a container built from this process's checkpoint bytes"
        )
    if request.cpu_offload:
        return (
            "CPU/offloaded weight groups move parameters the packed launch addresses directly "
            "and the canonical scratch does not follow"
        )
    if request.speculative_algorithm and request.draft_quantization not in (
        None,
        "",
        "unquant",
    ):
        return (
            f"a {request.draft_quantization} draft is a second packed model wanting its own "
            "scale scratch too, and this mode keeps the draft exactly as the unmodified "
            "backend leaves it (the maintained FR-Spec launch drafts unquantized)"
        )
    return None


# --- one layer's container ------------------------------------------------------------
@dataclass
class ExpandWorkspace:
    """The expander's preallocated temporaries, carved out of the scratch allocation.

    Eight bytes per scale in the chunk: one int32 plane (the wide one, used twice -- first the
    code byte's table row, then the literal index) and three one-byte planes (the uint16 view
    the table gather writes *is* the scale plane, seen as bytes).  It never grows with the
    batch, the layer count or the model, and it is *retained* next to the canonical region --
    :meth:`ScaleScratch.report` gives both numbers.  ``zero``/``one`` are the scan's inputs,
    device scalars so the flag plane is written without a host-to-device hop per chunk.
    """

    rows: int
    index32: torch.Tensor
    scales_words: torch.Tensor
    scales: torch.Tensor
    gathered: torch.Tensor
    esc: torch.Tensor
    zero: torch.Tensor
    one: torch.Tensor

    @property
    def transient_scan_bytes(self) -> int:
        """What one chunk's CUB scan asks the caching allocator for, beside this workspace.

        The scan's *answer* lives here (``index32``); its temporary does not.  A device scan
        of ``rows * units`` items takes a block of that order for its own double buffer, which
        is returned the moment the scan is enqueued.  Reported with the retained numbers by
        :meth:`ScaleScratch.report` so the launch's real peak is one sentence, not a guess.
        """
        return self.index32.numel() * self.index32.element_size()


class Sm12xCompressedScales:
    """One layer's packed scales: the resident bytes, the layout, and how to expand them.

    ``blob``, ``desc`` and ``meta`` are the device tensors the kernel and the expander read and
    the only resident copy of the layer's block scales.  ``meta`` is in *destination* order --
    one row per matrix of each canonical slab, which is what the expansion slices -- while
    ``desc`` is in the ``(expert * 3 + kind)`` order the kernel indexes.  The host copy of
    ``meta`` is where the chunk bases and the raw fixups come from, so no hot path reads a
    device value.
    """

    def __init__(
        self,
        geom: ScaleGeometry,
        blob: torch.Tensor,
        desc: torch.Tensor,
        meta: dict,
        host_meta: dict,
        regions: dict,
        stats: dict,
        scratch: ScaleScratch,
    ):
        self.geom = geom
        self.blob = blob
        self.desc = desc
        self.meta = meta
        self.host_meta = host_meta
        self.regions = regions
        self.stats = stats
        self.scratch = scratch
        #: The launch mask whose stored-order pairing :meth:`dispatch_check` proved, or 0.
        #: Attached by :meth:`arguments` as the stand-in licence, on the host, per launch.
        self.verified_launch = 0
        #: The canonical views this layer publishes as its ``w1_scale``/``w2_scale``,
        #: keyed by projection (``True`` is w13) rather than by tuple position.
        self.views = dict(zip((True, False), scratch.views(geom)))

    def release_scratch(self) -> None:
        """Give up the expansion scratch, which this load needed only at startup.

        Publishing the canonical regions is what makes the scratch outlive the load, so
        this swaps the two views for :func:`scale_placeholder` -- the 16 bytes a packed
        launch binds and never reads -- and drops this container's reference.  When every
        packed layer of a load has done the same, :func:`scale_scratch_owner` returns the
        whole allocation (canonical region, workspace and table) to the device, before the
        KV pool is sized.  The layer can no longer serve a modular dispatch that the
        packaged staging producers do not cover, so the caller has to have asked the runner
        whether one is reachable (``_packed_modular_always``) and heard no.  The stand-in is
        licensed to a launch by :meth:`arguments`, which attaches the proof for the mask this
        container verified its stored orders against and for no other -- so an
        order-incompatible mask is refused the placeholder rather than reading past it.
        """
        scratch, self.scratch = self.scratch, None
        self.views = dict.fromkeys((True, False), scale_placeholder(self.blob.device))
        if scratch is not None:
            scratch.holders -= 1

    # -- packing ----------------------------------------------------------------------
    @classmethod
    def pack(
        cls,
        *,
        geom: ScaleGeometry,
        w13_sf: torch.Tensor,
        w2_sf: torch.Tensor,
        device: torch.device,
    ) -> Optional[Sm12xCompressedScales]:
        """Compress one layer's prepared swizzled scales into a container, or decline.

        The return is None when the container would not be smaller than the bytes it replaces:
        that is the packer's own raw-fallback rule applied one level up, and the caller then
        leaves the layer exactly as the unmodified backend leaves it, with its prepared scales
        registered and no scratch involved.


        ``w13_sf``/``w2_sf`` are the donor's own prepared tensors as ``uint8`` in the
        ``[E, pad128(rows), pad4(K/16)]`` layout -- the bytes this layer is about to stop
        holding.  The encode is the qualified reference numpy, one window search per matrix,
        on the host: it runs once per layer at load, it keeps every rule of the format
        CPU-checkable, and the device ends up holding only the container.

        Two passes, because the literal region's size is the answer to the first: encode
        every matrix (in destination order, which is the order its projection's literals are
        laid out in), then size the regions and emit them in descriptor order.
        """
        host13 = np.ascontiguousarray(
            w13_sf.reshape(geom.experts, 2 * geom.n13).cpu().numpy()
        )
        host2 = np.ascontiguousarray(w2_sf.reshape(geom.experts, geom.n2).cpu().numpy())
        started = time.perf_counter()
        parts = {
            w13: [
                (
                    (
                        encode_matrix(torder_bytes(matrix))
                        if w13
                        else encode_matrix(matrix)
                    ),
                    matrix,
                )
                for matrix in cls._matrices(geom, host13, host2, w13)
            ]
            for w13 in (True, False)
        }
        regions = cls._region_layout(geom, parts)
        blob = np.zeros(regions["tail"], dtype=np.uint8)
        desc = np.zeros(geom.experts * 3 * DESC_WORDS, dtype=np.uint32)
        meta = {
            True: np.zeros((2 * geom.experts, META_WORDS), dtype=np.int32),
            False: np.zeros((geom.experts, META_WORDS), dtype=np.int32),
        }
        stats = {
            "matrices": geom.experts * 3,
            "prepared_bytes": int(w13_sf.numel() + w2_sf.numel()),
            "code_bytes": regions["codes13_size"] + regions["codes2_size"],
            "anchor_bytes": regions["ancs13_size"] + regions["ancs2_size"],
            "rel_bytes": regions["rels13_size"] + regions["rels2_size"],
            "literal_bytes": 0,
            "raw_entries": 0,
            "raw_matrix_bytes": 0,
        }
        cursor = {True: regions["lits13"] + 1, False: regions["lits2"] + 1}
        raw_at = regions["raw"]
        for w13, entries in parts.items():
            n = geom.matrix_bytes(w13)
            for row, (enc, matrix) in enumerate(entries):
                expert, kind = (row // 2, row % 2) if w13 else (row, KIND_DOWN)
                words = (3 * expert + kind) * DESC_WORDS
                desc[words + 2] = (
                    regions["ancs13"] if w13 else regions["ancs2"]
                ) + row * (2 * n // BLOCK)
                desc[words + 3] = (
                    regions["rels13"] if w13 else regions["rels2"]
                ) + row * (n // GROUP)
                codes_at = (regions["codes13"] if w13 else regions["codes2"]) + row * (
                    n // 2
                )
                entry = meta[w13][row]
                entry[META_LIT] = cursor[w13]
                if enc is None:
                    # Raw: this matrix's own prepared bytes, in physical order, at the offset
                    # the descriptor names -- no codes, no literals, no index.  The kernel
                    # cp.asyncs them with the donor's arithmetic; the expander copies them over
                    # the placeholder its zeroed code region expands to, and the impossible
                    # marker keeps that placeholder out of the literal scan.
                    blob[raw_at : raw_at + n] = matrix
                    desc[words], desc[words + 4] = raw_at, np.uint32(FMT_RAW << 8)
                    entry[META_MARK], entry[META_RAW] = NO_ESCAPE, raw_at
                    raw_at += _align(n)
                    stats["raw_entries"] += 1
                    stats["raw_matrix_bytes"] += n
                    continue
                fmt = FMT_CSFT if w13 else FMT_CSF
                blob[codes_at : codes_at + enc["codes"].size] = enc["codes"]
                anc, rel = (  # codespell:ignore anc
                    int(desc[words + 2]),
                    int(desc[words + 3]),
                )
                blob[anc : anc + enc["anchors"].nbytes] = enc[  # codespell:ignore anc
                    "anchors"
                ].view(np.uint8)
                blob[rel : rel + enc["rels"].size] = enc["rels"]
                at = cursor[w13]
                blob[at : at + enc["n_lit"]] = enc["lits"]  # codespell:ignore lits
                cursor[w13] = at + enc["n_lit"]
                desc[words], desc[words + 1] = codes_at, at
                desc[words + 4] = np.uint32(
                    enc["base"] | (fmt << 8) | (enc["n_lit"] << 16)
                )
                entry[META_LUT] = enc["base"] * 256
                entry[META_MARK] = (enc["base"] + ESC) & 0xFF
                stats["literal_bytes"] += enc["n_lit"]
        packed = time.perf_counter() - started
        if cursor[True] > regions["lits2"]:
            raise RuntimeError("packed gate/up literals ran into the down literals")
        if cursor[False] > regions["raw"]:
            raise RuntimeError("packed down literals ran into the raw slabs")
        if raw_at > regions["tail"] - TAIL_PAD:
            raise RuntimeError("raw scale slabs ran past the container tail")
        _check_uniform_strides(geom, regions, desc)
        reserved = int(
            regions["tail"] + desc.nbytes + sum(m.nbytes for m in meta.values())
        )
        if reserved >= stats["prepared_bytes"]:
            # The container, its descriptor and its metadata would not be smaller than the
            # bytes it exists to release -- usually a layer with too many raw matrices, whose
            # own prepared slabs are what the container then stores.  Keep it stock.
            # A layer with *no* literals at all is the best case rather than a problem: every
            # literal sub-region reserves one byte, so the expander's gather always has an
            # addressable answer and the select below discards it (see _expand_projection).
            logger.info(
                "SM12x compressed expert scales declined for this layer: %s of %s matrices "
                "raw, container %s B against %s B prepared",
                stats["raw_entries"],
                stats["matrices"],
                reserved,
                stats["prepared_bytes"],
            )
            return None
        stats.update(
            pack_seconds=round(packed, 3),
            blob_bytes=int(regions["tail"]),
            desc_bytes=int(desc.nbytes),
            meta_bytes=int(sum(m.nbytes for m in meta.values())),
            align_pad_bytes=int(
                regions["tail"]
                - stats["code_bytes"]
                - stats["anchor_bytes"]
                - stats["rel_bytes"]
                - stats["literal_bytes"]
                - stats["raw_matrix_bytes"]
            ),
        )
        return cls(
            geom=geom,
            blob=torch.frombuffer(blob, dtype=torch.uint8).to(device),
            desc=torch.frombuffer(desc, dtype=torch.int32).to(device),
            meta={
                flag: torch.frombuffer(np.ascontiguousarray(table), dtype=torch.int32)
                .view(table.shape)
                .to(device)
                for flag, table in meta.items()
            },
            host_meta=meta,
            regions=regions,
            stats=stats,
            scratch=scale_scratch(geom, device),
        )

    @staticmethod
    def _matrices(
        geom: ScaleGeometry, host13: np.ndarray, host2: np.ndarray, w13: bool
    ):
        """One projection's prepared matrices, in destination (expert-major) order."""
        n = geom.matrix_bytes(w13)
        if not w13:
            return [host2[expert] for expert in range(geom.experts)]
        return [
            host13[expert, kind * n : (kind + 1) * n]
            for expert in range(geom.experts)
            for kind in (KIND_GATE, KIND_UP)
        ]

    @classmethod
    def _region_layout(cls, geom: ScaleGeometry, parts: dict) -> dict:
        """Region bases and exact sizes: one uniform stride per projection, unpadded inside.

        For a matrix the geometry check accepted, ``n/2``, ``2n/256`` and ``n/32`` are all
        multiples of 16, so consecutive code, anchor and start streams need no gap and the
        expander can view a whole projection as one strided tensor.  The literal streams are
        the one variable-length region: they are sized to what the encoder actually produced
        (never more than a raw copy of their projection), packed tight, and laid out in
        destination row order so a chunk's rows are contiguous there too -- the one reserved
        byte in front of each sub-region is the byte a first-lane non-escape reads.  The raw
        region holds exactly the matrices that fell back, each padded to the alignment.
        """
        e, n13, n2 = geom.experts, geom.n13, geom.n2
        lits = {  # codespell:ignore lits
            w13: 1
            + sum(
                enc["lits"].size  # codespell:ignore lits
                for enc, _ in parts[w13]
                if enc is not None
            )
            for w13 in (True, False)
        }
        raw = sum(
            _align(geom.matrix_bytes(w13))
            for w13 in (True, False)
            for enc, _ in parts[w13]
            if enc is None
        )
        sizes = (
            ("codes13", e * 2 * (n13 // 2)),
            ("codes2", e * (n2 // 2)),
            ("ancs13", e * 2 * (2 * n13 // BLOCK)),
            ("ancs2", e * (2 * n2 // BLOCK)),
            ("rels13", e * 2 * (n13 // GROUP)),
            ("rels2", e * (n2 // GROUP)),
            ("lits13", lits[True]),  # codespell:ignore lits
            ("lits2", lits[False]),  # codespell:ignore lits
            ("raw", raw),
        )
        out, at = {}, 0
        for name, size in sizes:
            at = _align(at)
            out[name], out[name + "_size"] = at, size
            at += size
        out["tail"] = _align(at) + TAIL_PAD
        return out

    # -- accounting -------------------------------------------------------------------
    def resident_bytes(self) -> int:
        """What this container keeps resident: it does not include the shared scratch."""
        return (
            self.blob.numel()
            + self.desc.numel()
            + sum(t.numel() * t.element_size() for t in self.meta.values())
        )

    def report(self) -> str:
        s = self.stats
        saved = s["prepared_bytes"] - self.resident_bytes()
        return (
            f"{s['matrices']} matrices -> blob {s['blob_bytes']} B + descriptor "
            f"{s['desc_bytes']} B + meta {s['meta_bytes']} B = {self.resident_bytes()} B "
            f"resident (codes {s['code_bytes']}, anchors+starts "
            f"{s['anchor_bytes'] + s['rel_bytes']}, literals {s['literal_bytes']}, "
            f"{s['raw_entries']} raw entries holding {s['raw_matrix_bytes']} B, alignment "
            f"{s['align_pad_bytes']} B); prepared {s['prepared_bytes']} B, saved {saved} B "
            f"({100.0 * saved / s['prepared_bytes']:.1f}%) in {s['pack_seconds']} s"
        )

    # -- dispatch contract ------------------------------------------------------------
    def dispatch_check(self, launch: int = CSF_LAUNCH) -> Optional[str]:
        """Why this container cannot be decoded with ``launch``, or None.

        The kernel decodes a matrix only when the bit for the order it was *actually stored in*
        is set and cp.asyncs it otherwise, which for a compressed matrix would stage its code
        bytes as if they were scales.  Config 28 stores gate and up in tile order and the down
        projection physically, so every projection this mask enables matches what the packer
        wrote; that pairing is the kernel's own correctness precondition, so it is asserted here,
        on the host, before any launch -- and a passed check is *remembered* as the mask this
        container may be launched descriptor-only against (see :meth:`arguments`), because the
        launch itself cannot look at the descriptor without a device read.
        """
        flags = self.desc.view(self.geom.experts, 3, DESC_WORDS)[:, :, 4].cpu().numpy()
        want = {
            KIND_GATE: FMT_CSFT if launch & CSF_GATE_TILE else FMT_CSF,
            KIND_UP: FMT_CSFT if launch & CSF_UP_TILE else FMT_CSF,
            KIND_DOWN: FMT_CSF if launch & CSF_DOWN else FMT_CSFT,
        }
        for kind, expected in want.items():
            seen = sorted({int(f) for f in np.unique((flags[:, kind] >> 8) & 0xF)})
            if not set(seen) <= {FMT_RAW, expected}:
                return (
                    f"mask {launch} decodes projection {kind} as format {expected} or raw, but "
                    f"the container stores {seen}"
                )
        self.verified_launch = launch
        return None

    # -- kernel arguments -------------------------------------------------------------
    def arguments(self, launch: int = CSF_LAUNCH) -> tuple:
        """The ``(mask, blob, descriptor)`` tail of the packaged launch call.

        Three items -- the protocol the packaged runner has always consumed -- for every
        caller that still holds its prepared scales: the stock launch, a full-slab modular
        fallback and a partial mask all keep the donor's rule and are handed the real bytes,
        and any carrier that predates the licence keeps working untouched.

        A layer that released its canonical scale scratch attaches a fourth item, the mask
        whose stored-order pairing :meth:`dispatch_check` proved, because that is the only
        route where the prepared entries are a placeholder. The packaged launch takes it as
        ``csf_verified`` and refuses the placeholder without it, so a mask whose bits happen
        to cover every projection but decode the order this container did not store -- mask 7
        against the tile-ordered bytes -- cannot read past 16 bytes it was never allowed to
        be given.
        """
        if self.scratch is not None or self.verified_launch != launch:
            return (launch, self.blob, self.desc)
        return (launch, self.blob, self.desc, launch)

    # -- prefill expansion ------------------------------------------------------------
    def expand(self, w1_scale: torch.Tensor, w2_scale: torch.Tensor) -> None:
        """Rewrite this layer into the prepared views a modular launch was handed.

        This is the seam the packaged runner calls when its own shape heuristic picks
        the modular chain: the operators it then enqueues read ``w1_scale``/``w2_scale``,
        which for a packed layer are the canonical regions of the shared scratch, so
        filling them here is what makes the stock FC1/act/Q1 and FC2/finalize kernels
        read this layer's scales.  The caller's enqueue order is the synchronisation:
        both modular kernels begin with ``griddepcontrol_wait``, which resolves against
        the expansion that precedes them on the same stream, and the next layer's
        expansion is an ordinary launch, so it cannot start before this one's reads.

        Nothing is allocated and no device value is read, so the same enqueue is legal
        eagerly, under CUDA stream capture, and on graph replay.
        """
        if self.scratch is None:
            raise ValueError(
                "this layer gave its canonical scale scratch back at load, so it cannot "
                "expand: the modular dispatch asking for scales is one the packaged "
                "staging producers do not cover, which the load that released the scratch "
                "promised would never be reached"
            )
        for w13, given in ((True, w1_scale), (False, w2_scale)):
            want = self.views[w13]
            if given.data_ptr() != want.data_ptr() or tuple(given.shape) != tuple(
                want.shape
            ):
                raise ValueError(
                    "a packed layer must be launched against the canonical scale scratch "
                    f"it published for {'w13' if w13 else 'w2'} scales, not "
                    f"{tuple(given.shape)} at 0x{given.data_ptr():x}"
                )
        self._expand_projection(w1_scale.view(torch.uint8), self.scratch, w13=True)
        self._expand_projection(w2_scale.view(torch.uint8), self.scratch, w13=False)

    def expand_into(self, verify_against: tuple = ()) -> None:
        """Rewrite this layer's entries into the scratch, and check them byte-for-byte.

        ``verify_against`` is ``(prepared_w13, prepared_w2)`` -- the tensors this layer
        was packed from, still resident.  Giving it turns "this container expands
        byte-exactly" into a device check per layer, which the loader runs before it
        releases those bytes; it synchronises, so it belongs at load time, not in a
        captured launch.

        Every byte of both canonical regions is written -- an encoded matrix by the
        window/literal path, a raw one by a copy of its own stored bytes over the placeholder
        its empty code region expands to -- so the scratch never carries a stale byte into a
        launch.
        """
        self.expand(self.views[True], self.views[False])
        for w13, prepared in zip((True, False), verify_against):
            if prepared is None:
                continue
            canonical = self.scratch.canonical_view(w13=w13)
            if not torch.equal(canonical, prepared.view(canonical.shape)):
                raise RuntimeError(
                    "the compressed expert-scale container did not expand byte-exactly into the "
                    f"canonical scratch for the {'w13' if w13 else 'w2'} scales: the packed bytes "
                    "would serve a different model than the one that was loaded"
                )

    def _expand_projection(
        self, dst_view: torch.Tensor, scratch: ScaleScratch, *, w13: bool
    ) -> None:
        """One projection, chunked over destination rows: codes, scales, literals, place."""
        geom, work, regions = self.geom, scratch.workspace, self.regions
        n = geom.matrix_bytes(w13)
        rows = geom.destination_rows(w13)
        dst = dst_view.view(rows, n)
        codes = self.blob.narrow(
            0, regions["codes13" if w13 else "codes2"], (n // 2) * rows
        ).view(rows, n // 2)
        meta, host = self.meta[w13], self.host_meta[w13]
        for lo in range(0, rows, work.rows):
            hi = min(lo + work.rows, rows)
            count, width = hi - lo, (hi - lo) * n
            words, scales = width // 2, work.scales[:width].view(hi - lo, n)
            esc = work.esc[:width].view(hi - lo, n)
            # One table lookup answers both scales of a code byte, already in destination
            # order: the row is this matrix's window base, the entry its code byte.
            half = work.index32[:words].view(hi - lo, n // 2)
            torch.add(meta[lo:hi, META_LUT].reshape(hi - lo, 1), codes[lo:hi], out=half)
            torch.index_select(
                scratch.lut, 0, half.reshape(-1), out=work.scales_words[:words]
            )
            # The escape marker is window base + 15, a value no in-window code reaches; a raw
            # matrix's marker is one its placeholder cannot reach, so it adds nothing below.
            torch.eq(scales, meta[lo:hi, META_MARK].reshape(hi - lo, 1), out=esc)
            # A projection's literals are its escaping bytes in destination row order with no
            # gaps, so one scan of the chunk's flattened flags *is* the absolute index relative
            # to the chunk's own base -- which the blob slice below absorbs.  The flags go into
            # the scan's own storage as int32 first: cumsum of a bool tensor converts the input
            # even when told where to write, and a conversion allocates on every chunk of every
            # layer's expansion.
            flags = work.index32[:width].view(hi - lo, n)
            torch.where(esc, work.one, work.zero, out=flags)
            # The scan runs over the chunk *flattened*: a projection's literals are ordered
            # across row boundaries, so a per-row scan would restart the count.  ``out=``
            # says where the answer goes; it does not say the scan needs no memory.  A
            # flattened CUDA scan of this shape goes through CUB (aten's ScanUtils routes it
            # to cub::DeviceScan, whose CUB_WRAPPER allocates temporary device storage of its
            # own through the caching allocator), so one chunk-sized transient block -- bounded
            # by ``ScaleScratch.report`` printing it, the same order as the int32 plane -- is
            # asked for and returned on every chunk of every expansion.  Two consequences are
            # worth stating rather than assuming: the pack-time verification below runs the
            # same path, so the block has already been round-tripped by the time the KV pool is
            # profiled, and a *captured* modular prefill takes it from the graph's private pool,
            # which then holds it for the graph's life.  Both are device facts; the numbers are
            # for the serving-window measurement, and if capture will not tolerate them the
            # answer is the container's own per-block literal anchors instead of the scan (see
            # the module docstring), which is a design change to bring back first.
            scan = flags.view(1, width)
            torch.cumsum(scan, 1, dtype=torch.int32, out=scan)
            base = int(host[lo, META_LIT]) - 1
            torch.index_select(
                self.blob.narrow(0, base, self.blob.numel() - base),
                0,
                scan.reshape(-1),
                out=work.gathered[:width],
            )
            torch.where(esc, work.gathered[:width].view(hi - lo, n), scales, out=scales)
            self._place(dst[lo:hi], scales, count, n, w13)
        for row in np.flatnonzero(host[:, META_RAW]):
            dst[row].copy_(self.blob.narrow(0, int(host[row, META_RAW]), n))

    @staticmethod
    def _place(
        dst: torch.Tensor, stream: torch.Tensor, rows: int, n: int, w13: bool
    ) -> None:
        """Copy one chunk's stream-order scales into the canonical swizzled layout."""
        if not w13:
            dst.copy_(stream)
            return
        blocks = n // PHYS
        dst.view(rows, blocks, RUNS, PARITIES, SEG).copy_(
            stream.view(rows, blocks, PARITIES, RUNS, SEG).transpose(2, 3)
        )


def _check_uniform_strides(
    geom: ScaleGeometry, regions: dict, desc: np.ndarray
) -> None:
    """Assert the descriptor's code offsets are the arithmetic ones the views assume.

    The kernel reaches a matrix's streams through the descriptor and the expander reaches them
    through one strided view per projection; those are the same bytes only if the encoded
    matrices' offsets march at one stride.  (A raw matrix legitimately names its own slab
    instead, so it is not in the comparison.)  A packer that started padding between streams
    would otherwise be caught by a staged-byte diff on a device, not here.
    """
    table = desc.reshape(geom.experts, 3, DESC_WORDS)
    offsets, flags = table[:, :, 0].astype(np.int64), table[:, :, 4]
    for kind, w13 in ((KIND_GATE, True), (KIND_UP, True), (KIND_DOWN, False)):
        n = geom.matrix_bytes(w13)
        rows = 2 * np.arange(geom.experts) + kind if w13 else np.arange(geom.experts)
        want = (regions["codes13" if w13 else "codes2"]) + (n // 2) * rows
        got, encoded = offsets[:, kind], ((flags[:, kind] >> 8) & 0xF) != FMT_RAW
        if not np.array_equal(got[encoded], want[encoded]):
            raise RuntimeError(
                f"projection {kind} code offsets are not one uniform stride: the descriptor "
                f"says {got[encoded][:4]}, the container layout says {want[encoded][:4]}"
            )


# --- the shared scratch ----------------------------------------------------------------
class ScaleScratch:
    """The one canonical expert-scale scratch of a device, shared by every compressed layer.

    The modular prefill operators read prepared ``[E, pad128(rows), pad4(K/16)]`` scale tensors,
    so a layer whose scales are packed has to hand them something in that layout.  One per layer
    would keep resident exactly the bytes this mode exists to release, so the process keeps one,
    sized for the geometry every compressed layer shares, and each layer rewrites it immediately
    before the launch that reads it.  The canonical slabs and the expander's workspace are one
    allocation, so the footprint is a single number the memory profile cannot miss.

    This is weight-side storage, not kernel workspace: the monolithic path never reads it, and a
    layer's write of it is followed -- on the same stream, and ahead of the reads by the
    ``griddepcontrol_wait`` the packaged modular kernels begin with -- by that layer's own scale
    reads.  See ``Sm12xNvfp4Experts._expand_scales_for_native`` for the chain.

    What it retains, in one allocation, is *three* numbers and not one.  The canonical region is
    the prepared scales of one expert geometry (the maintained Flash-Next TP1 shape: 512 experts,
    hidden 2560, intermediate 640, 150 MiB).  Beside it sits the expansion workspace, sized by
    fitting a row count to :data:`WORKSPACE_BYTES` at :data:`WORKSPACE_BYTES_PER_SCALE` bytes per
    scale byte (the same shape: 40 rows, 62.5 MiB), because a taller chunk costs launches and a
    shorter one costs kernels -- 39 launches per layer per modular prefill at that height.  The
    tail is the code-byte table, 121 KiB, derived once.  :meth:`report` prints all three, and the
    peak of an expansion is that workspace rather than a copy of the scales, which is the point of
    chunking it.

    ``holders`` counts the packed layers that still publish this region as their scale view.  A
    load in which every layer proved that no reachable launch reads an expanded scale gets the
    whole allocation back when its weight load ends (see :func:`scale_scratch_owner`), which is
    what makes the footprint startup-only; one layer that kept it keeps all of it.
    """

    def __init__(self, geom: ScaleGeometry, device: torch.device):
        reason = compression_rejection_reason(geom, is_gated=True, swiglu_default=True)
        if reason:
            raise ValueError(f"cannot build a canonical scale scratch: {reason}")
        self.geom = geom
        self.device = torch.device(device)
        self.canonical_bytes = geom.slab13() + geom.slab2()
        units = max(2 * geom.n13, geom.n2)
        rows = max(
            1,
            min(
                EXPAND_ROWS, geom.destination_rows(True), WORKSPACE_BYTES // 8 // units
            ),
        )
        cap = rows * units
        self.lut_bytes = (MAX_BASE + 1) * 256 * 2
        #: Packed layers publishing this region as their scale view; see ``release_scratch``.
        self.holders = 0
        self.retained_bytes = (
            self.canonical_bytes + WORKSPACE_BYTES_PER_SCALE * cap + self.lut_bytes
        )
        # One allocation, so the memory profile sees one number and a release is one drop.
        self.storage = torch.empty(
            self.retained_bytes, dtype=torch.uint8, device=self.device
        )
        at = self.canonical_bytes
        index32 = self.storage.narrow(0, at, 4 * cap).view(torch.int32)
        at += 4 * cap
        # The table gather's uint16 answers *are* the scale bytes, in destination order, so the
        # scale plane is that region seen as bytes rather than a region of its own.
        scales_words = self.storage.narrow(0, at, 2 * cap).view(torch.int16)
        scales = scales_words.view(torch.uint8)
        at += 2 * cap
        gathered = self.storage.narrow(0, at, cap)
        at += cap
        esc = self.storage.narrow(0, at, cap).view(torch.bool)
        self.workspace = ExpandWorkspace(
            rows=rows,
            index32=index32,
            scales_words=scales_words,
            scales=scales,
            gathered=gathered,
            esc=esc,
            zero=torch.zeros((), dtype=torch.int32, device=self.device),
            one=torch.ones((), dtype=torch.int32, device=self.device),
        )
        # The table lives in the same allocation, as the last region: 8 KiB, but it is
        # retained and it is not part of the canonical region the mode exists to share.
        self.lut = _build_scale_lut(self.storage[-self.lut_bytes :].view(torch.int16))

    def canonical_view(self, *, w13: bool) -> torch.Tensor:
        """One projection's canonical prepared bytes, as the modular operators want them."""
        g = self.geom
        at, size = (0, g.slab13()) if w13 else (g.slab13(), g.slab2())
        return self.storage.narrow(0, at, size).view(g.prepared_shape(w13))

    def views(self, geom: ScaleGeometry) -> tuple:
        """The two canonical views to publish for a layer's launches, or a loud refusal."""
        if geom != self.geom:
            raise ValueError(
                f"the {self.retained_bytes} B canonical scale scratch was built for {self.geom} "
                f"and cannot carry {geom}; a second expert shape needs a second allocation"
            )
        return (
            self.canonical_view(w13=True).view(torch.float8_e4m3fn),
            self.canonical_view(w13=False).view(torch.float8_e4m3fn),
        )

    def report(self) -> str:
        w = self.workspace
        return (
            f"canonical scale scratch {self.canonical_bytes} B (w13 {self.geom.slab13()} + w2 "
            f"{self.geom.slab2()}), expansion workspace "
            f"{self.retained_bytes - self.canonical_bytes - self.lut_bytes} B at {w.rows} rows "
            f"per chunk ({WORKSPACE_BYTES_PER_SCALE} B per scale byte: one int32 scan plane, one "
            "uint16 table-output plane, one gathered-literal plane, one escape plane), scale "
            f"table {self.lut_bytes} B: {self.retained_bytes} B in one allocation, retained "
            "while a packed layer of the load that claimed it still publishes it (see "
            "``Sm12xCompressedScales.release_scratch``), shared by every compressed layer; "
            f"each chunk's scan additionally borrows ~{w.transient_scan_bytes} B of transient "
            "CUB storage from the caching allocator (out= names the destination, not the "
            "whole footprint)"
        )


def _build_scale_lut(into: torch.Tensor) -> torch.Tensor:
    """Fill the scratch's own tail with ``[(MAX_BASE + 1) * 256]`` uint16 answers.

    Row ``base * 256`` answers a whole matrix; the uint16 answer is the low nibble's scale then
    the high nibble's, in the order the swizzled destination wants them (little-endian, like
    every device this path runs on).
    """
    base = np.arange(MAX_BASE + 1, dtype=np.uint16)[:, None]
    code = np.arange(256, dtype=np.uint16)[None, :]
    lut = (
        ((base + (code & 0xF)) & 0xFF) | (((base + (code >> 4)) & 0xFF) << 8)
    ).reshape(-1)
    # Little-endian, so the int16 answer's two bytes are the low nibble's scale and then the
    # high nibble's -- which is the order the swizzled destination wants them in.
    into.copy_(torch.from_numpy(lut.astype("<u2").view(np.int16)).to(into.device))
    # Flat: the expander indexes it with base*256+code and takes one int16 answer, which *is*
    # the pair of destination bytes.
    return into


#: Attribute the owner of a canonical scale scratch carries it on.  The owner is the model
#: runner that loaded the model whose layers packed their scales -- see ``scale_scratch_owner``.
SCALE_SCRATCH_ATTR = "_sm12x_scale_scratch"

#: Whose load is claiming scales right now. A contextvar rather than an argument because the
#: claim happens deep inside a layer's weight postprocessing, which every quantization route
#: (loader, checkpoint engine, reload) reaches with its own stack.
_CLAIMING_OWNER: contextvars.ContextVar = contextvars.ContextVar(
    "sm12x_csf_claiming_owner", default=None
)


@contextlib.contextmanager
def scale_scratch_owner(owner, required: bool = False):
    """Scope canonical-scale claims to ``owner`` for the duration of its weight load.

    ``required`` is the packed selector's question to this load, put by the runner that
    selected it: a load that claimed no scale scratch packed no layer, so the selection was
    not served, and that belongs in the same breath as the load rather than in a memory
    profile the operator reads as the mode not working.  It is answered from the scratch
    this load already carries -- an allocation released during the load proves one was
    claimed -- and it is asked only after the body returned, so an error the load raised
    first is what propagates.

    ``ModelRunner.load_model`` enters this with itself, so the allocation is *owned* by the
    runner that will launch against it: every compressed layer of that model gets a view of the
    one allocation, the runner's own teardown releases it, and a second runner on the same
    device and geometry -- a draft, a second model, the next load of a reloaded engine -- cannot
    quietly acquire the first one's scratch.  It would get its own, or none.

    The load also ends by asking whether the scratch has to stay.  A layer that proved no launch
    it can reach reads an expanded scale gave its reference back (see
    :meth:`Sm12xCompressedScales.release_scratch`), so when the last reference is gone the
    allocation is returned here -- inside the weight load, before the caller sizes the KV pool --
    and the mode's whole footprint is startup-only.
    """
    token = _CLAIMING_OWNER.set(owner)
    try:
        yield owner
    finally:
        _CLAIMING_OWNER.reset(token)
        released = release_scale_scratch(owner)
    # Past the `finally` only when the body gave no error of its own, and the cleanup
    # above ran whatever happened: the scratch is back either way, and a load that failed
    # for another reason is answered by the reason it failed for.
    if required and not (released or hasattr(owner, SCALE_SCRATCH_ATTR)):
        raise ValueError(
            f"--moe-runner-backend {PACKED_SCALE_SELECTOR} packed no layer of this model: "
            "no ModelOpt NVFP4 expert block reached these kernels, so the selection was "
            f"not served. Select {PREPARED_SCALE_SELECTOR}, or launch a model whose "
            "experts are NVFP4"
        )


def release_scale_scratch(owner) -> bool:
    """Return this load's canonical scale scratch, if no packed layer of it still holds it."""
    held = getattr(owner, SCALE_SCRATCH_ATTR, None)
    if held is None or held.holders:
        return False
    delattr(owner, SCALE_SCRATCH_ATTR)
    logger.info(
        "SM12x compressed expert scales: released the startup-only canonical scale scratch "
        "(%d B in one allocation); every packed layer of this load was verified against it and "
        "no reachable dispatch reads an expanded scale",
        held.retained_bytes,
    )
    return True


#: The prepared-scale stand-in a released packed layer publishes, one per device.  It has to
#: survive ``view(torch.uint8).reshape(-1).view(torch.int32)`` and the 16-byte alignment the
#: launch bindings promise, and no launch reads a value out of it.
_SCALE_STAND_IN: dict = {}


def scale_placeholder(device: torch.device) -> torch.Tensor:
    """The 16 E4M3 bytes a packed layer publishes in place of its prepared scale slab."""
    key = torch.device(device)
    held = _SCALE_STAND_IN.get(key)
    if held is None:
        _SCALE_STAND_IN[key] = held = torch.zeros(
            16, dtype=torch.uint8, device=key
        ).view(torch.float8_e4m3fn)
    return held


def scale_scratch(geom: ScaleGeometry, device: torch.device) -> ScaleScratch:
    """This load's one canonical scale scratch, created on the owner that claimed it first.

    One owner, one allocation, one geometry: a second expert shape inside the same model would
    want a second canonical region, and the mode's point is not to hold one per model.  That is
    a startup error rather than a silent second allocation.
    """
    owner = _CLAIMING_OWNER.get()
    if owner is None:
        raise RuntimeError(
            f"--moe-runner-backend {PACKED_SCALE_SELECTOR} packs a layer outside any model "
            "runner's weight load: the canonical scale scratch has no owner to keep it "
            "alive. Load the model through ModelRunner.load_model (which claims it) or "
            "select the prepared scales."
        )
    key = torch.device(device)
    held = getattr(owner, SCALE_SCRATCH_ATTR, None)
    if held is None:
        setattr(owner, SCALE_SCRATCH_ATTR, held := ScaleScratch(geom, key))
        logger.info("SM12x compressed expert scales: %s", held.report())
    elif held.geom != geom:
        raise ValueError(
            f"--moe-runner-backend {PACKED_SCALE_SELECTOR} keeps one canonical scale scratch "
            f"per model, built for {held.geom}; this layer needs {geom}. Only the first "
            "compressed geometry of a model may claim it: run the other with the prepared "
            f"scales ({PREPARED_SCALE_SELECTOR})."
        )
    elif torch.device(held.device) != key:
        raise ValueError(
            f"the canonical scale scratch is on {held.device} and cannot serve {key}"
        )
    held.holders += 1
    return held
