"""GPU builders for QSA CUDA-graph replay metadata.

Compressed addressing is pure arithmetic over the page-aligned full-KV
cache (the DSV4 scheme): a group's compressed slot is any of its raw slots
floor-divided by the compress ratio, so the kernels rebuild the per-row
graph buffers from request lengths plus ``req_to_token`` alone — no
allocation, no ownership state, and accept-dependent speculative lengths
never need the host.

* ``_qsa_graph_layout_kernel`` (one program per request + a tail program) —
  request row layout: decode rows or speculative verify/draft-extend rows
  plus static dummy-tail rows.
* ``_qsa_graph_row_metadata_kernel`` (one program per row; per row x page block
  when ``SGLANG_QSA_META_PAGE_PARALLEL`` is set) — compressed
  lengths, the boundary write slot (last raw slot // ratio; non-boundary
  rows keep the inert reserved slot 0), the row's page table of full-KV
  page ids, and the layer-independent indexer inputs (logical position,
  pending-ring state slot, trailing-group member ring slots).  Scalar fields
  are row-wide state, written by the row's first page program only.

Both are launched once eagerly at capture warmup (JIT compile + dummy
layout) and then recorded into the main CUDA graph through
``init_forward_metadata_in_graph``. All inputs are stable-address runner
buffers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.metadata import pending_ring_groups

# Page-table entries one program handles: the serial path's loop trip width,
# and the slice width the page-parallel path gives each program.
_PAGE_BLOCK = 128


def page_parallel_enabled() -> bool:
    """``SGLANG_QSA_META_PAGE_PARALLEL``: spread the page build over CTAs.

    Default off. The serial form walks all ``max_pages`` entries (8192 at the
    served 524288 context / page 64) in ``max_pages / _PAGE_BLOCK`` strided trips
    issued by ONE warp, in a kernel launched one program per row with
    ``num_warps=1`` and run once per draft step plus twice per decode step. One
    program per page slice gives each gather its own CTA to hide, at the price of
    more CTAs and a second grid dimension — so it is not automatically faster at
    every page count or row count, and only a profile at the served graph shapes
    decides whether a recipe turns it on.
    """
    return envs.SGLANG_QSA_META_PAGE_PARALLEL.get()


def qsa_row_metadata_grid(
    num_rows: int, max_pages: int, page_block: int, page_parallel: bool
):
    """Launch grid for ``_qsa_graph_row_metadata_kernel`` (pure python, testable).

    The serial form keeps the historical 1-D ``(num_rows,)`` grid; the parallel
    form adds one program per ``page_block`` slice of the page table, rounding
    up so an arbitrary (ragged) ``max_pages`` is still fully covered and no
    program starts past the end of the table.
    """
    if num_rows <= 0:
        raise ValueError(f"num_rows must be positive, got {num_rows}")
    if max_pages <= 0:
        raise ValueError(f"max_pages must be positive, got {max_pages}")
    if page_block <= 0:
        raise ValueError(f"page_block must be positive, got {page_block}")
    if not page_parallel:
        return (num_rows,)
    return (num_rows, triton.cdiv(max_pages, page_block))


@triton.jit
def _qsa_graph_layout_kernel(
    # Request-level inputs.
    seq_lens_ptr,  # [bs] base lengths
    req_pool_ptr,  # [bs] request pool slots
    extend_lens_ptr,  # [bs] per-request extend lengths (draft extend)
    # Row layout buffers (graph persistent state).
    row_seq_lens_ptr,
    row_prefix_lens_ptr,
    row_req_pool_ptr,
    bs,
    num_tokens,
    num_padding,
    extend_len,  # uniform extend length (target verify); 0 -> extend_lens_ptr
    MODE: tl.constexpr,  # 0 = decode, 1 = target verify, 2 = draft extend
):
    pid = tl.program_id(0)

    if MODE == 0:
        if pid < bs:
            real = pid < bs - num_padding
            seq_len = tl.load(seq_lens_ptr + pid).to(tl.int32)
            req = tl.load(req_pool_ptr + pid).to(tl.int64)
            # Padding rows alias request slot 0: it is never allocated, so
            # its pending-ring rows are the inert dump for their state
            # stores, and its req_to_token row reads stay in-bounds.
            req = tl.where(real, req, 0)
            seq_len = tl.where(real, seq_len, 1)
            prefix = tl.maximum(seq_len - 1, 0)
            tl.store(row_seq_lens_ptr + pid, seq_len)
            tl.store(row_req_pool_ptr + pid, req.to(tl.int32))
            tl.store(row_prefix_lens_ptr + pid, prefix)
        return

    real_reqs = bs - num_padding
    if pid == bs:
        # Tail program: dummy-fill the static-capacity rows past the real
        # layout (length 1, prefix 0, aliased to request slot 0, matching
        # the legacy padding contract).
        if MODE == 1:
            row_start = real_reqs * extend_len
        else:
            row_start = 0
            for j in range(real_reqs):
                row_start += tl.load(extend_lens_ptr + j)
        for row in range(row_start, num_tokens):
            tl.store(row_seq_lens_ptr + row, 1)
            tl.store(row_prefix_lens_ptr + row, 0)
            # Request slot 0 is never allocated: inert for ring stores and
            # in-bounds for every row read.
            tl.store(row_req_pool_ptr + row, 0)
        return

    if MODE == 1:
        eff = tl.where(pid < real_reqs, extend_len, 0)
        offset = tl.minimum(pid, real_reqs) * extend_len
    else:
        eff = 0
        offset = 0
        for j in range(bs):
            e_j = tl.where(j < real_reqs, tl.load(extend_lens_ptr + j), 0)
            offset += tl.where(j < pid, e_j, 0)
            eff = tl.where(j == pid, e_j, eff)
    base = tl.load(seq_lens_ptr + pid).to(tl.int32)
    req = tl.load(req_pool_ptr + pid).to(tl.int64)
    if MODE == 1:
        prefix = base
        limit = base + eff
    else:
        prefix = tl.maximum(base - eff, 0)
        limit = base
    for j in range(eff):
        row = offset + j
        seq_len = tl.minimum(prefix + 1 + j, limit)
        tl.store(row_seq_lens_ptr + row, seq_len)
        tl.store(row_prefix_lens_ptr + row, prefix)
        tl.store(row_req_pool_ptr + row, req.to(tl.int32))


@triton.jit
def _qsa_graph_row_metadata_kernel(
    # Row layout buffers (filled by the layout kernel).
    row_seq_lens_ptr,
    row_req_pool_ptr,
    # Graph output buffers.
    compressed_lens_ptr,
    write_locs_ptr,
    page_table_ptr,
    logical_positions_ptr,
    state_slots_ptr,
    ring_locs_ptr,
    # Pool state.
    req_to_token_ptr,
    req_to_token_row_stride,
    max_pages,
    RATIO: tl.constexpr,
    NUM_GROUPS: tl.constexpr,  # ring groups per request; see QSATokenToKVPool
    FULL_PAGE: tl.constexpr,  # full-KV tokens per page
    PAGE_BLOCK: tl.constexpr,
    PAGE_PARALLEL: tl.constexpr = False,  # page dimension on program_id(1)
):
    row = tl.program_id(0)
    # Serial launches keep a 1-D grid, so PAGE_PARALLEL=False folds the page id
    # and the scalar guard away at trace time (flag off costs nothing). The
    # scalar stores below are row-wide state: only the row's first page program
    # writes them, keeping exactly one writer per row and field as in the serial
    # launch.
    if PAGE_PARALLEL:
        page_pid = tl.program_id(1)
        write_scalars = page_pid == 0
    else:
        page_pid = 0
        write_scalars = True
    seq_len = tl.load(row_seq_lens_ptr + row).to(tl.int32)
    req = tl.load(row_req_pool_ptr + row).to(tl.int64)
    token_row = req * req_to_token_row_stride
    current = tl.maximum(seq_len - 1, 0)
    last_loc = tl.load(req_to_token_ptr + token_row + current).to(tl.int32)

    compressed = seq_len // RATIO
    if write_scalars:
        tl.store(compressed_lens_ptr + row, compressed)

    # DSV4-style compressed addressing: the page-aligned full-KV allocator
    # keeps every compression group contiguous inside one page, so the
    # group's compressed slot is any of its raw slots floor-divided by the
    # ratio. Non-boundary rows keep the inert reserved slot 0 (full slot 0
    # is the pools' padding slot).
    boundary = (seq_len > 0) & (seq_len % RATIO == 0)
    write_loc = tl.where(boundary, last_loc // RATIO, 0)
    if write_scalars:
        tl.store(write_locs_ptr + row, write_loc)
        tl.store(logical_positions_ptr + row, current)
        # One compression group is one ring group, so every member of this row's
        # group shares the group index of the row's own position (mirrors
        # qsa.metadata.pending_ring_slot; both must move together with the
        # pool's ring capacity).
        ring_span = RATIO * NUM_GROUPS
        group = ((current // RATIO) % NUM_GROUPS).to(tl.int64)
        tl.store(
            state_slots_ptr + row,
            req * ring_span + group * RATIO + (current % RATIO).to(tl.int64),
        )
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * ring_span + group * RATIO + (member % RATIO).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))

    # Page-table entries are the request's FULL-KV page ids, read from the
    # page-aligned req_to_token row; the scoring kernels turn them into
    # compressed slots as page_id * (FULL_PAGE // RATIO) + block_in_page.
    table_row = page_table_ptr + row.to(tl.int64) * max_pages
    offs = tl.arange(0, PAGE_BLOCK)
    # Page starts are the row columns at offsets 0, FULL_PAGE, 2*FULL_PAGE, ...
    # that fall inside the allocated row. A row whose width is not a full-page
    # multiple still has one real start in its trailing partial page (the last
    # in-row column), so count them with a ceiling, not a floor: (stride-1)//FP
    # is the highest in-row page index, i.e. ceil(stride/FP) starts. The largest
    # load offset stays (page_limit-1)*FULL_PAGE < stride, so the tail past the
    # row width is still masked out (both launches leave it sentinel).
    row_width_pages = (req_to_token_row_stride + FULL_PAGE - 1) // FULL_PAGE
    # Entries at or past the row's own width are masked out in both launches.
    page_limit = tl.minimum(max_pages, row_width_pages)
    if PAGE_PARALLEL:
        # Each program owns exactly the slice the serial loop visited on trip
        # page_pid, so every store writes the serial launch's value at the same
        # address.
        idx = page_pid * PAGE_BLOCK + offs
        valid = idx < page_limit
        loc = tl.load(
            req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0
        )
        tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)
    else:
        for p0 in range(0, max_pages, PAGE_BLOCK):
            idx = p0 + offs
            valid = idx < page_limit
            loc = tl.load(
                req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0
            )
            tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)


def supports_graph_metadata_kernels(pool, device) -> bool:
    """Whether the CUDA fast path can serve this pool/device pair."""

    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    return torch.device(device).type == "cuda" and isinstance(pool, QSATokenToKVPool)


def launch_graph_metadata(
    *,
    mode,
    bs,
    num_rows,
    seq_lens,
    req_pool_indices,
    extend_lens,
    extend_len,
    num_padding,
    metadata,
    req_to_token,
    pool,
) -> None:
    """Launch the two metadata kernels for one graph bucket.

    Used both for the eager capture-warmup launch and for recording the
    kernels into the main CUDA graph (``init_forward_metadata_in_graph``).
    """

    indexer = metadata.indexer_metadata
    max_pages = indexer.graph_compressed_page_table.shape[1]
    page_parallel = page_parallel_enabled()
    row_seq_lens = metadata.sequence_lengths
    row_req_pool = metadata.row_req_pool_indices
    row_prefix_lens = indexer.graph_prefix_lengths

    _qsa_graph_layout_kernel[(bs + 1,)](
        seq_lens,
        req_pool_indices,
        (
            extend_lens
            if extend_lens is not None
            else row_seq_lens  # unused dummy pointer
        ),
        row_seq_lens,
        row_prefix_lens,
        row_req_pool,
        bs,
        num_rows,
        num_padding,
        extend_len,
        MODE=mode,
        num_warps=1,
    )
    _qsa_graph_row_metadata_kernel[
        qsa_row_metadata_grid(num_rows, max_pages, _PAGE_BLOCK, page_parallel)
    ](
        row_seq_lens,
        row_req_pool,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.graph_compressed_page_table,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
        req_to_token,
        req_to_token.stride(0),
        max_pages,
        RATIO=indexer.compress_ratio,
        NUM_GROUPS=pending_ring_groups(pool),
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
        PAGE_BLOCK=_PAGE_BLOCK,
        PAGE_PARALLEL=page_parallel,
        num_warps=1,
    )
