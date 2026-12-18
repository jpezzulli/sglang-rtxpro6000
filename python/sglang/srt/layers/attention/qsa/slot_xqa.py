"""Direct selected-slot FP8 XQA for private QSA target verification.

SPDX-FileCopyrightText: Copyright (c) 2026 Pennyroyal contributors.
SPDX-License-Identifier: Apache-2.0

The CUDA source this module emits is a narrowly edited copy of the pinned
FlashInfer 0.7.5.post1 ``data/csrc/xqa/mha.cu`` of the *installed* FlashInfer
(``flashinfer.jit.env.FLASHINFER_CSRC_DIR``). That file is
``SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION &
AFFILIATES`` / Apache-2.0 and the emitted copy keeps its header. The installed
tree is read only: the derived source and every build artifact go to a private
subdirectory of ``flashinfer.jit.env.FLASHINFER_GEN_SRC_DIR``.

The M16 sparse-decode path gathered the selected FP8 K/V rows of the pool into a
dense ``[batch, 33 * 64, 2, 256]`` temporary and fed that to a static arange page
table. Here the gathered temporary is replaced by an int32 table of physical slot
ids -- one row per query, front-loaded valid slots, ``-1`` padding -- and the XQA
K/V loaders read the original pool through it. Nothing else moves: same math,
same scales, same query layout, same split policy, same pipeline, same output and
workspace ABI, same wrapper and TVM binding.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import pathlib
from typing import Any, Callable, Optional, Sequence

import torch

__all__ = [
    "PAGE_SIZE",
    "MAX_SEQ_LEN",
    "HEAD_DIM",
    "NUM_KV_HEADS",
    "GROUP_SIZE",
    "NUM_Q_HEADS",
    "WORKSPACE_BYTES",
    "build",
    "derive_source",
    "is_built",
    "resolve",
    "run",
]

# The one shape this path serves: 24 Q heads = 2 KV heads x group 12, head dim
# 256, FP8 e4m3fn cache without block scaling, page size 64, one query per
# row. Slot rows (and XQA maxSeqLen) are 2112 = 33 pages * 64 entries, which
# covers the widest index row (2055 for the shared draft) with -1 padding.
PAGE_SIZE = 64
MAX_SEQ_LEN = 2112
HEAD_DIM = 256
NUM_KV_HEADS = 2
GROUP_SIZE = 12
NUM_Q_HEADS = NUM_KV_HEADS * GROUP_SIZE
WORKSPACE_BYTES = 128 << 20
_SEMAPHORE_BYTES = 8 << 20  # XQA takes the semaphores off the front of the workspace
_BLOCK = 4096  # round up of MAX_SEQ_LEN, so one program covers a whole slot row

# Private subdirectory of FlashInfer's generated-source tree holding the derived
# mha.cu copy; the stock data/csrc/xqa/mha.cu is never written.
_BUILD_SUBDIR = "qsa_slot_xqa"
_STAGED_NAME = "mha_direct_slots.cu"
_PINNED_SHA256 = "fac9c9a116be125b800257c455ee3abe2a2a620b2816a3c254792d3a5033ace4"

# Inserted once, before the kernel, beside the tile definitions it mirrors.
_PTR_TYPE = """
// --- direct selected-slot K/V addressing (private QSA screen) --------------
// Derives from HeadPtr in mhaUtils.cuh (Apache-2.0, NVIDIA CORPORATION &
// AFFILIATES). Same job -- turn a tile-local token index into a pool address
// for copyPartialHeadsAsync/copyHeadsAsync -- but the lookup goes through
// physical slot ids instead of a page index, so one warp tile may straddle
// arbitrary, repeated or non-contiguous pool rows.
//
// The argument that used to be the page list points at int32 slot rows of
// maxSeqLen entries each: the row stride is taken from the table once, here,
// and slot ids are then multiplied only by the per-token stride (in units of
// Head), never by the page size again. Only the first seqLen[idxReq] entries of
// a row are valid and a position is bounds-checked before the table is read, so
// the -1 padding is never touched, including by the speculative pipeline
// preloads. Out-of-range positions and negative slots both yield nullptr, which
// is the same "no data" signal kBAD_PAGE_INDEX gives HeadPtr: the copy helpers
// then hand cp.async a zero size and zero-fill the shared-memory grain instead
// of loading from the pool.
template <typename Head>
struct SlotPtr {
  Head* pool;
  KVCachePageIndex const* row;  // this request's slot row, already stride-offset
  uint32_t seqOffset;     // absolute position of tile-local token 0
  uint32_t nbValid;       // entries left in this row's valid prefix
  uint32_t headIdx;       // K/V head index within a pool row
  uint32_t stride_token;  // pool row stride, in units of Head
  uint32_t stride_head;   // head stride, in units of Head
  uint32_t offset;  // seqOffset, read only by the copyPartialHeadsAsync asserts

  __device__ inline Head& operator[](uint32_t i) const { return *(*this + i); }

  __device__ inline Head* operator+(uint32_t i) const {
    if (i >= nbValid) {
      return nullptr;  // checked before the table read, padding is never read
    }
    int32_t const slot = __ldg(row + seqOffset + i);
    if (slot < 0) {
      return nullptr;  // masked entry: do not load from the pool
    }
    // ponytail: the 4 lanes that share a head re-read this entry (L1 hit). Give
    // each head one reader and shuffle if the table load ever shows up.
    return pool + static_cast<size_t>(slot) * stride_token + headIdx * stride_head;
  }
};
"""

# maxNbPagesPerSeq * tokensPerPage is exactly maxSeqLen, the element stride the
# kernel still knows after the wrapper's exactDiv. One multiply, no page math.
_SLOT_ROW = """          cacheList.kvCachePageList +
              static_cast<size_t>(tokensPerPage * cacheList.maxNbPagesPerSeq) * idxReq,"""

_LOADER = """          seqOffset,
          seqOffset < cacheSeqLen ? cacheSeqLen - seqOffset : 0U,
          idxHeadGrp,
          kv_stride_token,
          kv_stride_head,
          seqOffset};"""

# (anchor, replacement); every anchor must appear exactly once in the pinned file.
_EDITS: Sequence[tuple[str, str]] = (
    (
        "static_assert(inputElemSize >= cacheElemSize);",
        _PTR_TYPE.strip("\n") + "\n\nstatic_assert(inputElemSize >= cacheElemSize);",
    ),
    (
        """      HeadPtr<GMemCacheHead const, tokensPerPage, nbPagesPerWarpTile> const src{
          cacheList.kCacheVLLM, pageIdx,         tokenOffset,   idxHeadGrp,
          kv_stride_page,       kv_stride_token, kv_stride_head};""",
        """      SlotPtr<GMemCacheHead const> const src{
          cacheList.kCacheVLLM,
""" + _SLOT_ROW + "\n" + _LOADER,
    ),
    (
        """      uint32_t const idxBeam = 0;
      pageIdx =
          getPage<KCachePageIndices::size>(cacheList, true, idxReq, idxBeam, idxPage, nbPages);""",
        """      // Page indices are legacy here: SlotPtr below does every lookup, and the
      // preload for the next tile must not read the slot table as page ids.
      pageIdx = KCachePageIndices::filled(kBAD_PAGE_INDEX);
      unused(idxPage);""",
    ),
    (
        """      HeadPtr<GMemCacheHead const, tokensPerPage, nbPagesPerVTile> const src{
          cacheList.vCacheVLLM, pageIdx,         tokenOffset,   idxHeadGrp,
          kv_stride_page,       kv_stride_token, kv_stride_head};""",
        """      SlotPtr<GMemCacheHead const> const src{
          cacheList.vCacheVLLM,
""" + _SLOT_ROW + "\n" + _LOADER,
    ),
    (
        """      uint32_t const idxBeam = 0;
      pageIdx =
          getPage<VCachePageIndices::size>(cacheList, false, idxReq, idxBeam, idxPageBeg, nbPages);""",
        """      // Page indices are legacy here, see the K loader above.
      pageIdx = VCachePageIndices::filled(kBAD_PAGE_INDEX);
      unused(idxPageBeg);""",
    ),
)


def _jit_env() -> Any:
    from flashinfer.jit import env as jit_env

    return jit_env


def pinned_source() -> pathlib.Path:
    """The installed FlashInfer's own ``mha.cu``: read, hashed, never edited."""
    return _jit_env().FLASHINFER_CSRC_DIR / "xqa" / "mha.cu"


def default_build_dir() -> pathlib.Path:
    """This module's private subdirectory of FlashInfer's generated sources."""
    return _jit_env().FLASHINFER_GEN_SRC_DIR / _BUILD_SUBDIR


def derive_source() -> tuple[str, str]:
    """Return (edited mha.cu text, sha256 of that text).

    Fails loudly if the pinned file moves or an anchor is missing or ambiguous:
    a silently skipped edit would leave the paged loader in place, reading the
    slot table as page indices and returning wrong numbers.
    """

    raw = pinned_source().read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _PINNED_SHA256:
        raise RuntimeError(
            f"{pinned_source()} is sha256 {digest}, expected {_PINNED_SHA256}"
        )
    text = raw.decode("utf-8")
    for anchor, replacement in _EDITS:
        hits = text.count(anchor)
        if hits != 1:
            raise RuntimeError(
                f"expected the anchor {anchor!r} exactly once, found {hits}"
            )
        text = text.replace(anchor, replacement)
    loaders = text.count("SlotPtr<GMemCacheHead const> const src{")
    if loaders != 2:
        raise RuntimeError(f"derived {loaders} direct slot loaders, expected K and V")
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


# One build per process: the derived source is fixed by the pin, and the forward
# path may only ever memo-look this up (never re-hash 137 KiB of CUDA) because a
# load has to precede the first CUDA-graph capture that bakes its kernels.
_MODULE: Any = None


def is_built() -> bool:
    """Whether the module is loaded: ``build`` is never called at import, and the
    caller decides when (the first eligible warmup, outside a capture)."""
    return _MODULE is not None


def build(build_dir: Optional[pathlib.Path] = None) -> Any:
    """Emit the direct-slot XQA build under ``build_dir`` and load it.

    Call before CUDA graph capture. Returns the loaded module whose
    ``xqa_wrapper`` ``run`` invokes. Everything except the derived ``mha.cu``
    copy -- the wrapper, the binding, the flags, the include of the shipped
    ``data/csrc/xqa`` headers -- comes from the installed FlashInfer.
    """

    global _MODULE
    if _MODULE is not None:
        return _MODULE

    out = pathlib.Path(build_dir if build_dir is not None else default_build_dir())
    out.mkdir(parents=True, exist_ok=True)
    staged = out / _STAGED_NAME
    text, digest = derive_source()
    encoded = text.encode("utf-8")
    if not staged.is_file() or staged.read_bytes() != encoded:
        staged.write_bytes(encoded)

    from flashinfer.jit.core import JitSpecNvcc
    from flashinfer.jit.xqa import gen_xqa_module

    spec = gen_xqa_module(
        torch.bfloat16,
        torch.float8_e4m3fn,
        PAGE_SIZE,
        HEAD_DIM,
        GROUP_SIZE,
        False,
        torch.bfloat16,
        1,
    )
    if not isinstance(spec, JitSpecNvcc):
        raise RuntimeError(
            f"gen_xqa_module returned {type(spec).__name__}, not JitSpecNvcc"
        )
    paged = next(i for i, p in enumerate(spec.sources) if p.name == "mha.cu")
    xqa_dir = spec.sources[
        paged
    ].parent  # installed data/csrc/xqa, for mha.cu's headers
    includes = [xqa_dir] + [p for p in spec.extra_include_dirs or [] if p != xqa_dir]
    # The content-hashed name keeps this build away from the stock module's JIT
    # directory and AOT artifact, and rebuilds when the emitted source moves.
    private = dataclasses.replace(
        spec,
        name=f"{spec.name}_direct_slots_{digest[:12]}",
        sources=[staged] + [p for i, p in enumerate(spec.sources) if i != paged],
        extra_include_dirs=includes,
    )
    _MODULE = private.build_and_load()
    _device_caps(torch.device("cuda"))  # host queries, ahead of any capture
    return _MODULE


_CAPS: dict[int, tuple[int, bool]] = {}


def _device_caps(device: torch.device) -> tuple[int, bool]:
    """(SM count, PDL support) for the unchanged split policy, memoized so that
    run() never queries the device while a graph is being captured."""

    index = device.index if device.index is not None else torch.cuda.current_device()
    caps = _CAPS.get(index)
    if caps is None:
        from flashinfer.utils import device_support_pdl, get_device_sm_count

        caps = (int(get_device_sm_count(device)), bool(device_support_pdl(device)))
        _CAPS[index] = caps
    return caps


@functools.lru_cache(maxsize=None)
def _slot_kernel() -> Callable[..., Any]:
    """The counts + slot resolve pass, fused into one small Triton kernel.

    Defined lazily so this module imports, and ``derive_source`` runs, without
    triton or a GPU. One program per row: stable compaction of the valid
    positions into a slot prefix, the row's valid count, and -1 padding over the
    rest of the row so a shorter prefix cannot leave a stale slot behind.
    """

    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        req_to_token,
        req_rows,
        indices,
        seq_lens,
        slots,
        counts,
        table_stride,
        table_width,
        idx_stride,
        pool_rows,
        width,
        SLOT_COLS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        # Logical positions, valid ones first then -1. Rows may repeat requests
        # and two rows may share a draft tail, so nothing is deduplicated here.
        pos = tl.load(
            indices + row.to(tl.int64) * idx_stride + cols, mask=cols < width, other=-1
        )
        visible = tl.load(seq_lens + row)
        keep = (pos >= 0) & (pos < visible) & (pos < table_width)
        request = tl.load(req_rows + row).to(tl.int64)
        # Masked lanes are steered to column 0 and never read the table.
        slot = tl.load(
            req_to_token + request * table_stride + tl.where(keep, pos, 0),
            mask=keep,
            other=-1,
        )
        ok = keep & (slot >= 0) & (slot < pool_rows)
        dest = tl.cumsum(ok.to(tl.int32), 0) - 1
        tl.store(
            slots + row.to(tl.int64) * SLOT_COLS + tl.where(ok, dest, 0), slot, mask=ok
        )
        total = tl.sum(ok.to(tl.int32), 0)
        tl.store(counts + row, total)
        # Disjoint from the prefix just written: total entries landed below it.
        tl.store(
            slots + row.to(tl.int64) * SLOT_COLS + cols,
            tl.full([BLOCK], -1, tl.int32),
            mask=(cols >= total) & (cols < SLOT_COLS),
        )

    return kernel


def resolve(
    req_to_token: torch.Tensor,
    req_rows: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    pool_rows: int,
) -> None:
    """Fill ``slots`` (int32 [B, MAX_SEQ_LEN]) and ``counts`` (int32 [B]) in place.

    ``indices`` are int32 [B, T] logical positions per query row, valid entries
    first then -1; ``seq_lens`` are the per-row visible lengths; ``req_rows`` [B]
    are already-expanded request ids (int32 or int64, repeats allowed) indexing
    ``req_to_token``, whose rows may be strided. Every slot that survives is a
    pool row in ``[0, pool_rows)``, in index order. An all-invalid (padding) row
    comes back with count 0 and a fully masked slot row.
    """

    if (
        indices.ndim != 2
        or indices.dtype is not torch.int32
        or not indices.is_contiguous()
    ):
        raise ValueError("indices must be a contiguous int32 [B, T] tensor")
    batch, width = indices.shape
    if width > MAX_SEQ_LEN:
        raise ValueError(f"index rows are {width} wide, expected at most {MAX_SEQ_LEN}")
    if slots.shape != (batch, MAX_SEQ_LEN) or slots.dtype is not torch.int32:
        raise ValueError(f"slots must be int32 [{batch}, {MAX_SEQ_LEN}]")
    if not (slots.is_contiguous() and counts.is_contiguous()):
        raise ValueError("slots and counts must be contiguous")
    if counts.shape != (batch,) or counts.dtype is not torch.int32:
        raise ValueError(f"counts must be int32 [{batch}]")
    if req_to_token.ndim != 2 or req_to_token.dtype is not torch.int32:
        raise ValueError("req_to_token must be an int32 rank-2 table")
    if req_to_token.stride(1) != 1:
        raise ValueError("req_to_token rows must be contiguous")
    if seq_lens.shape != (batch,) or req_rows.shape != (batch,):
        raise ValueError("seq_lens and req_rows must have one entry per index row")
    if not (seq_lens.is_contiguous() and req_rows.is_contiguous()):
        raise ValueError("seq_lens and req_rows must be contiguous")
    if batch == 0:
        return
    _slot_kernel()[(batch,)](
        req_to_token,
        req_rows,
        indices,
        seq_lens,
        slots,
        counts,
        req_to_token.stride(0),
        req_to_token.shape[1],
        indices.stride(0),
        pool_rows,
        width,
        SLOT_COLS=MAX_SEQ_LEN,
        BLOCK=_BLOCK,
        num_warps=8,
    )


def run(
    module: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
) -> None:
    """One direct selected-slot XQA launch, arguments in wrapper order.

    ``counts`` doubles as the sequence-length input, so a row attends exactly its
    valid slot prefix and the padding is never in range. ``scale`` is the softmax
    scale (1/16 for this head dim) and is folded into the query scale the way
    decode.py does, with the KV cache scale left at 1. A row whose count is 0
    attends nothing and XQA leaves its output undefined, so only compare rows
    with at least one slot. Launches only: safe under CUDA graph capture once
    ``build`` and a warmup ``resolve`` have run.
    """

    if workspace.dtype is not torch.uint8 or not workspace.is_contiguous():
        raise ValueError("workspace must be a contiguous uint8 buffer")
    if k.dtype is not torch.float8_e4m3fn or v.shape != k.shape or k.ndim != 3:
        raise ValueError("k and v must be matching rank-3 fp8 e4m3fn tensors")
    if not (k.is_contiguous() and v.is_contiguous() and q.is_contiguous()):
        raise ValueError("k, v and q must be contiguous")
    if k.shape[1:] != (NUM_KV_HEADS, HEAD_DIM):
        raise ValueError(
            f"expected a [pool_rows, {NUM_KV_HEADS}, {HEAD_DIM}] NHD cache"
        )
    if q.shape[-2:] != (NUM_Q_HEADS, HEAD_DIM) or out.shape != q.shape:
        raise ValueError(f"q and out must be [{q.shape[0]}, {NUM_Q_HEADS}, {HEAD_DIM}]")
    if slots.shape != (q.shape[0], MAX_SEQ_LEN) or slots.dtype is not torch.int32:
        raise ValueError(f"slots must be int32 [{q.shape[0]}, {MAX_SEQ_LEN}]")
    if not (slots.is_contiguous() and counts.is_contiguous()):
        raise ValueError("slots and counts must be contiguous")
    if counts.shape != (q.shape[0],) or counts.dtype is not torch.int32:
        raise ValueError(f"counts must be int32 [{q.shape[0]}]")
    if workspace.numel() < WORKSPACE_BYTES:
        raise ValueError(f"workspace must be at least {WORKSPACE_BYTES} bytes of uint8")
    sm_count, pdl = _device_caps(q.device)
    # XQA splits the workspace: semaphores off the front, scratch for the split
    # reductions after them. Views only, nothing is allocated here.
    semaphores = workspace[:_SEMAPHORE_BYTES]
    scratch = workspace[_SEMAPHORE_BYTES:]
    module.xqa_wrapper(
        False,  # the SM90 fp8 kernel is not this path
        sm_count,
        NUM_KV_HEADS,
        0,  # no sliding window
        scale * (HEAD_DIM**0.5),  # the kernel multiplies by rsqrt(head_dim)
        None,  # scalar query scale
        out,
        1.0,  # rcp_out_scale, unused with LOW_PREC_OUTPUT off
        q,
        None,  # no attention sinks
        k,
        v,
        None,  # no K scaling-factor cache
        None,  # no V scaling-factor cache
        slots,  # the page list argument now carries slot rows
        MAX_SEQ_LEN,
        counts,
        q.shape[0],
        1.0,  # KV cache scale
        None,
        1,  # one query per row
        None,  # no ragged Q
        None,  # no draft mask
        semaphores,
        scratch,
        pdl,
    )
