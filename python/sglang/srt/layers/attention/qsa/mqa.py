"""Weight-free TileLang MQA operators for the simple QSA indexer.

The CUDA kernels are reduced versions of the previously validated Qwen MQA
kernels: the per-head weight input and all unrelated feature branches are
removed. Torch implementations are kept as the only fallback and reference.
"""

import logging
import math
import os
from typing import Optional

import torch

from sglang.srt.utils.common import get_device_core_count

logger = logging.getLogger(__name__)

# Verify rows one grouped MQA launch scores against one shared compressed-key
# tile: the four contiguous rows of a single target-verify window.
QSA_MQA_GROUP_ROWS = 4

try:
    import flashinfer.comm  # noqa: F401
except ImportError:
    pass

try:
    import tilelang
    from tilelang import language as T

    HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    HAS_TILELANG = False


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[-1]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


if HAS_TILELANG:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
    ):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                T.copy(Q[row_base * heads, 0], q_shared)
                for ni in T.Pipelined(
                    T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
                ):
                    T.copy(K[start_min + ni * block_n, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                            n, qi
                        ]

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_relative_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        key_splits: int = 1,
    ):
        """The packed prefill kernel with request-relative columns: row r's score
        for key ``Starts[r] + j`` lands in ``Logits[r, j]``, so the workspace is
        [rows, longest request] instead of [rows, all keys of the batch]. A
        second grid dimension splits each row block's key range, which keeps the
        grid full when few rows are scored.
        """
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")
        width = T.dynamic("width")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, width], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), key_splits, threads=threads) as (
                bx,
                by,
            ):
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))
                num_tiles = T.ceildiv(end_max - start_min, block_n)
                tiles_per_split = T.ceildiv(num_tiles, key_splits)
                tile_begin = by * tiles_per_split
                tile_count = T.max(T.min(num_tiles - tile_begin, tiles_per_split), 0)

                T.copy(Q[row_base * heads, 0], q_shared)
                for ti in T.Pipelined(tile_count, num_stages=num_stages):
                    key_base = start_min + (tile_begin + ti) * block_n
                    T.copy(K[key_base, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        column = key_base + n - Starts[row_base + qi]
                        # A row block can straddle requests; keep each row to
                        # its own window.
                        if column >= 0:
                            if column < width:
                                Logits[row_base + qi, column] = reduced[n, qi]

        return kernel

    @tilelang.jit
    def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(rows, threads=threads) as bx:
                tx = T.thread_binding(0, threads, thread="threadIdx.x")
                for block in T.Pipelined(T.ceildiv(keys, block_k)):
                    for item in T.serial(block_k // threads):
                        column = block * block_k + item * threads + tx
                        if column < Starts[bx] or column >= Ends[bx]:
                            Logits[bx, column] = -T.infinity(T.float32)

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
    ):
        # The validated MMA layout wants 64 GEMM rows; pages narrower than
        # that (full_page // ratio compressed views) are packed in sub-page
        # quadrants of one 64-row tile.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                batch,
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
                threads=threads,
            ) as (bx, group_block):
                q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                T.copy(Q[bx, 0, :, :], q_shared)
                context_len = ContextLens[bx]

                for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                    group = group_block * groups_per_cta + gi
                    if group * GROUP < context_len:
                        # Python-level unroll: sub_pages is a compile-time
                        # constant and TileLang's pipeliner rejects dynamic
                        # inner loops around shared-memory copies.
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < context_len:
                                T.copy(
                                    KCache[
                                        PageTable[bx, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[sp * page_size : (sp + 1) * page_size, :],
                                )
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, head in T.Parallel(GROUP, heads):
                            scores[token, head] = T.max(scores[token, head], 0.0)
                        T.reduce_sum(scores, reduced, dim=1, clear=True)
                        for token in T.Parallel(GROUP):
                            position = group * GROUP + token
                            if position < context_len:
                                Logits[bx, position] = reduced[token] / Scale

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        }
    )
    def _tilelang_qsa_mqa_decode_grouped_kernel(
        heads_in: int = 8,
        score_heads: int = 4,
        group_rows: int = 4,
        head_dim: int = 128,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
    ):
        # Grouped decode MQA: `group_rows` verify rows of ONE request share one
        # 64-key compressed-key tile, so the tile is read from HBM once per
        # window instead of once per row (4x less compressed-KV traffic on the
        # W4 verify shape).
        #
        # Ported from the Lesilva qwen38-flashnext-nvfp4-kv donor commit
        # a6ff917cb6f17001920a925e04e9214d8ab28abd (lever A0), which adapts
        # sgl-project/sglang#46631 to SM120's compressed page geometry (16 keys
        # at 4:1 on a 64-token full page). #46631's 64-total-row floor is NOT
        # inherited: the screened shape is 6 requests x 4 verify rows = 24 rows.
        #
        # Page mapping is the per-row kernel's, unchanged: key n of a group is
        # PageTable[row, n // page_size] * page_size + n % page_size, and a group
        # of GROUP keys walks table columns [group * sub_pages,
        # group * sub_pages + sub_pages). At a group boundary that is the NEXT
        # sub_pages columns of the same row, i.e. the request's next pages, so a
        # window that crosses into a new compressed page reads the page that row
        # would have read anyway. Every row of a request carries the same page
        # ids -- both metadata builders derive the table from the request's
        # page-aligned token-slot row, never from the row's own length -- so
        # reading them off the group's LAST row is safe, and that row also has
        # the group's longest context (verify rows grow with the window), so its
        # table is valid at every column any sibling row can reach.
        #
        # Padding stays inert: a sub-page is only copied when its first key is
        # below the group's max length, and a key is only stored when it is below
        # that row's own length, so graph-padded rows (compressed length 0) write
        # nothing and every column the kernel skips keeps the caller's -inf.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        assert (group_rows * score_heads) % 8 == 0, group_rows * score_heads
        sub_pages = GROUP // page_size
        total_q_cols = group_rows * score_heads

        num_groups = T.dynamic("num_groups")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([num_groups * group_rows, heads_in, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([num_groups * group_rows, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([num_groups * group_rows], T.int32),  # type: ignore
            Logits: T.Tensor([num_groups * group_rows, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                num_groups,
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
                threads=threads,
            ) as (bx, group_block):
                q_shared = T.alloc_shared([total_q_cols, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, total_q_cols], T.float32)
                scores_3d = T.reshape(scores, (GROUP, group_rows, score_heads))
                reduced = T.alloc_fragment([GROUP, group_rows], T.float32)

                row_base = bx * group_rows
                # Read Q in place: the decode prep already padded the head axis
                # to a multiple of 8, and the zero heads would only add exact
                # zeros to the weight-free sum, so score the real heads alone.
                for r in T.serial(group_rows):
                    T.copy(
                        Q[row_base + r, 0:score_heads, :],
                        q_shared[r * score_heads : (r + 1) * score_heads, :],
                    )

                max_ctx = T.alloc_var(T.int32)
                max_ctx = 0
                for r in T.serial(group_rows):
                    max_ctx = T.max(max_ctx, ContextLens[row_base + r])

                pt_row = row_base + group_rows - 1
                for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                    group = group_block * groups_per_cta + gi
                    if group * GROUP < max_ctx:
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < max_ctx:
                                T.copy(
                                    KCache[
                                        PageTable[pt_row, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[sp * page_size : (sp + 1) * page_size, :],
                                )
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, r, h in T.Parallel(GROUP, group_rows, score_heads):
                            scores_3d[token, r, h] = T.max(scores_3d[token, r, h], 0.0)
                        T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                        for token, r in T.Parallel(GROUP, group_rows):
                            position = group * GROUP + token
                            if position < ContextLens[row_base + r]:
                                Logits[row_base + r, position] = (
                                    reduced[token, r] / Scale
                                )

        return kernel


def _mqa_decode_grouped_enabled() -> bool:
    """Donor lever A0 gate (``QWEN_A_MQA_DEC_GRP=1``); off keeps today's path.

    A private screening lever rather than a supported setting: the grouped
    scorer stays a candidate until the W4 verify parity and serving screens land
    on it, and the everyday service must not change by accident.
    """
    return os.environ.get("QWEN_A_MQA_DEC_GRP", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def grouped_decode_rows(
    rows: int, heads_in: int, score_heads: int, group_rows: int
) -> int:
    """The verify-group width the grouped scorer can serve, or 1 for per-row.

    Pure host arithmetic on shapes (no tensor, no device read), so the dispatch
    and every refusal branch are checkable without a GPU. The shared Q width is
    the MMA's N dimension and must stay a multiple of 8, the batch must be a
    whole number of groups since one group is one request's verify window, and
    only the real (pre-padding) index heads are scored. The served FP8-KV
    profile -- four index heads, zero-padded to 8 by the decode prep, W4 --
    qualifies; any other shape takes the per-row kernel unchanged.
    """
    if not _mqa_decode_grouped_enabled():
        return 1
    if group_rows != QSA_MQA_GROUP_ROWS or score_heads != QSA_MQA_GROUP_ROWS:
        return 1
    if heads_in < score_heads or rows == 0 or rows % group_rows:
        return 1
    return group_rows


_MQA_DECODE_GROUPED_LOGGED = False


def tilelang_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Validated TileLang packed prefill kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    # Allocate the padded output once. Appending even a few padding rows with
    # torch.cat would allocate and copy the entire [rows, keys] FP32 matrix,
    # temporarily doubling the dominant prefill buffer for long contexts.
    logits = torch.zeros((padded_rows, keys), dtype=torch.float32, device=q.device)
    q_padded = q.to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_kernel(heads=heads, head_dim=head_dim, block_q=block_q)(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(torch.bfloat16).contiguous(),
        logits,
        starts,
        ends,
    )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits


# Key-split levels for the relative prefill kernel; few levels bound the
# TileLang specializations.
_PREFILL_KEY_SPLIT_LEVELS = (1, 2, 4, 8, 16, 32, 64)


def _prefill_key_splits(row_blocks: int, width: int, block_n: int, device) -> int:
    """Enough key splits for about two CTAs per SM, never more than the tiles."""
    wanted = -(-2 * get_device_core_count(device.index or 0) // max(row_blocks, 1))
    max_useful = max(1, -(-width // block_n))
    for level in _PREFILL_KEY_SPLIT_LEVELS:
        if level >= wanted or level >= max_useful:
            return level
    return _PREFILL_KEY_SPLIT_LEVELS[-1]


def torch_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Reference for the request-relative layout: ``out[r, j]`` is row r's
    score for key ``row_starts[r] + j`` for ``j < row_ends[r] - row_starts[r]``,
    and -inf elsewhere.
    """
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    # The absolute reference validates the operands (shape, head dimension,
    # empty ranges), so an empty key set is checked exactly like a full one.
    full = torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    if not keys:
        # It has no column to gather here: every width column is outside every
        # row's window, matching the TileLang layout helper's shape and dtype.
        # (The indexer short-circuits empty compressed keys, so this only
        # guards direct callers of the reference.)
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    columns = row_starts.to(q.device).long().reshape(-1, 1) + torch.arange(
        width, device=q.device
    )
    valid = columns < row_ends.to(q.device).long().reshape(-1, 1)
    gathered = full.gather(1, columns.clamp(max=max(k.shape[0] - 1, 0)))
    return gathered.masked_fill(~valid, -float("inf"))


def tilelang_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed prefill scoring into request-relative columns.

    Returns fp32 [rows, width] where ``[r, :row_ends[r] - row_starts[r]]`` holds
    the same values ``tilelang_qsa_mqa_prefill`` puts at
    ``[r, row_starts[r]:row_ends[r]]``. Columns past a row's length are left
    undefined: callers must read only each row's own section (the fast top-k
    reads ``[start, start + length)``). ``width`` must cover the longest row
    and comes from host lengths, so no device sync is needed to size it.
    """

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    if not rows or not keys:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    block_n = 64
    padding = (-rows) % block_q
    padded_rows = rows + padding
    logits = torch.empty((padded_rows, width), dtype=torch.float32, device=q.device)
    q_padded = q.to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_relative_kernel(
        heads=heads,
        head_dim=head_dim,
        block_n=block_n,
        block_q=block_q,
        key_splits=_prefill_key_splits(
            padded_rows // block_q, width, block_n, q.device
        ),
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(torch.bfloat16).contiguous(),
        logits,
        starts,
        ends,
    )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    return logits


def qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Request-relative prefill scoring; see ``tilelang_qsa_mqa_prefill_relative``."""
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill_relative(
            q, k, row_starts, row_ends, width, score_scale
        )
    return torch_qsa_mqa_prefill_relative(
        q, k, row_starts, row_ends, width, score_scale
    )


def tilelang_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    group_rows: int = 1,
    score_heads: Optional[int] = None,
) -> torch.Tensor:
    """Validated TileLang paged decode kernel with weights removed.

    ``group_rows``/``score_heads`` opt into the grouped scorer: ``group_rows``
    contiguous rows of ONE request share one compressed-key tile, and
    ``score_heads`` is how many leading query heads are real (the decode prep
    zero-pads the head axis to a multiple of 8). Both default to the per-row
    path, and any geometry the grouped kernel cannot prove eligible falls back
    to it, so an unfamiliar shape costs no correctness -- only the old traffic.
    """

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    real_heads = int(q.shape[1]) if score_heads is None else int(score_heads)
    group_rows = grouped_decode_rows(
        q.shape[0], int(q.shape[1]), real_heads, group_rows
    )
    logits = torch.full(
        (q.shape[0], max_model_len),
        -float("inf"),
        dtype=torch.float32,
        device=q.device,
    )
    if not q.shape[0] or not max_model_len:
        return logits
    if group_rows > 1:
        # Zero-copy: the grouped tile scores the real heads straight out of the
        # prep's padded Q, so no zero-head concat and no unsqueeze here. The
        # -inf fill above is the whole masking contract -- the kernel writes only
        # each row's own live keys, so every skipped column stays masked.
        global _MQA_DECODE_GROUPED_LOGGED
        if not _MQA_DECODE_GROUPED_LOGGED:
            _MQA_DECODE_GROUPED_LOGGED = True
            logger.info(
                "QSA grouped decode MQA active: rows=%d heads_in=%d score_heads=%d "
                "page_size=%d groups=%d",
                q.shape[0],
                q.shape[1],
                real_heads,
                page_size,
                q.shape[0] // group_rows,
            )
        head_dim = int(q.shape[2])
        _tilelang_qsa_mqa_decode_grouped_kernel(
            heads_in=int(q.shape[1]),
            score_heads=real_heads,
            group_rows=group_rows,
            head_dim=head_dim,
            page_size=page_size,
        )(
            q.to(torch.bfloat16).contiguous(),
            k_cache.to(torch.bfloat16).contiguous(),
            page_table.to(device=q.device, dtype=torch.int32).contiguous(),
            context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
            logits,
            float(score_scale or math.sqrt(head_dim)),
        )
        return logits
    # The validated MMA layout requires N (the Q-head dimension) to be a
    # multiple of eight. Zero-padding preserves the weight-free head sum.
    query_heads, head_dim = q.shape[1:]
    kernel_heads = max(8, ((query_heads + 7) // 8) * 8)
    q_kernel = q.to(torch.bfloat16)
    if kernel_heads != query_heads:
        q_kernel = torch.cat(
            [
                q_kernel,
                q_kernel.new_zeros(q.shape[0], kernel_heads - query_heads, head_dim),
            ],
            dim=1,
        )
    _tilelang_qsa_mqa_decode_kernel(
        heads=kernel_heads, head_dim=head_dim, page_size=page_size
    )(
        q_kernel.unsqueeze(1).contiguous(),
        k_cache.to(torch.bfloat16).contiguous(),
        page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
        logits,
        float(score_scale or math.sqrt(head_dim)),
    )
    return logits


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    group_rows: int = 1,
    score_heads: Optional[int] = None,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_decode(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            score_scale,
            group_rows=group_rows,
            score_heads=score_heads,
        )
    # The torch reference scores one row at a time and ignores the grouping hint.
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


__all__ = [
    "HAS_TILELANG",
    "QSA_MQA_GROUP_ROWS",
    "grouped_decode_rows",
    "qsa_mqa_decode",
    "qsa_mqa_prefill",
    "qsa_mqa_prefill_relative",
    "tilelang_qsa_mqa_decode",
    "tilelang_qsa_mqa_prefill",
    "tilelang_qsa_mqa_prefill_relative",
    "torch_qsa_mqa_decode",
    "torch_qsa_mqa_prefill",
    "torch_qsa_mqa_prefill_relative",
]
