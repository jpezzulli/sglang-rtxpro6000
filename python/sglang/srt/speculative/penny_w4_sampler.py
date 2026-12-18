# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Private W4 verify sampler: the screened AIR top-p + chain verify kernels.

Opt-in only. ``SGLANG_PENNY_W4_SAMPLER_DIR`` names the directory holding
``compact_air.so`` and ``compact_chain.so``; the literal ``package`` resolves to
the ``csrc`` beside this file, where the packaging step installs the pair into
the selected SGLang package. Unset, nothing here is even loaded and verify keeps
using sgl_kernel's ``tree_speculative_sampling_target_only``.

Both libraries are the compiled builds of the ``csrc/compact_air.cu`` and
``csrc/compact_chain.cu`` sources beside this file, and ``verify`` below
reproduces their C signatures verbatim. It is call-compatible with the tree kernel, so eagle_utils' call site
is the same on both arms: ``pr_air_w4`` stands in for ``top_p_renorm_prob`` (its
dense output is the same renormalized distribution, except that a request's rows
with both top-p and top-k disabled keep the original pre-top-k softmax bits in
place) and ``pr_chain`` stands in for the tree kernel, dropping that kernel's
``zeros_like`` draft-probs scratch by drawing from pr_air_w4's page map instead.
The distinct ``pr_air_w4`` symbol is deliberate: a stale build that only exports
the old ``pr_air`` ABI fails the load loudly instead of being called with the
new argument list.

Everything is launched asynchronously on the caller's stream: no library work
outside the caller's graph-pool borrow, no synchronization, no value readback.
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Optional

import torch

from sglang.srt.utils.async_probe import maybe_detect_nan

logger = logging.getLogger(__name__)

ENV_DIR = "SGLANG_PENNY_W4_SAMPLER_DIR"

VOCAB = 248320  # kV / VOCAB, fixed in both builds
W = 4  # draft slots per request == draft_token_num == max_tree_depth
MAX_BATCH = 7  # the screened problem size
MASK_GROUPS = 8  # kGroups == PAGE_WORDS
MASK_WORDS = 1024  # kIdsPerPage
WS_BYTES_PER_ROW = 131072  # the workspace pr_air bounds-checks against

_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float

# filename -> symbol -> (argtypes, restype), in the C parameter order.
_SIGNATURES = (
    (
        "compact_air.so",
        {
            # 8 pointers (probs, top_p, out, workspace, masks, pages,
            # ref_or_null, top_ks), rows, blocks, stream
            "pr_air_w4": ([_P] * 8 + [_I, _I, _P], _I),
            "pr_air_blocks": ([_I], _I),
        },
    ),
    (
        "compact_chain.so",
        {
            # 11 pointers, batch, threshold_single, threshold_acc, stream
            "pr_chain": ([_P] * 11 + [_I, _F, _F, _P], _I),
        },
    ),
)

# (directory, device index) -> sampler, so each build is dlopened once. Only
# function pointers and pr_air's positive grid width are cached; no tensors.
_samplers: dict[tuple[str, int], PennyW4Sampler] = {}
_logged_batches: set[int] = set()


def _load(directory: str) -> tuple[list[ctypes.CDLL], dict[str, Any]]:
    libs, funcs = [], {}
    for filename, symbols in _SIGNATURES:
        path = os.path.join(directory, filename)
        if not os.path.isfile(path):
            raise RuntimeError(f"PENNY_W4_SAMPLER: missing library {path}")
        lib = ctypes.CDLL(path)
        libs.append(lib)  # the function pointers below dangle if this is dropped
        for symbol, (argtypes, restype) in symbols.items():
            fn = getattr(lib, symbol)  # AttributeError if the build lacks the symbol
            fn.argtypes = argtypes
            fn.restype = restype
            funcs[symbol] = fn
    return libs, funcs


class PennyW4Sampler:
    """The screened kernels, bound to one CUDA device."""

    def __init__(self, directory: str, device: torch.device) -> None:
        self._libs, funcs = _load(directory)
        self._air = funcs["pr_air_w4"]
        self._air_blocks = funcs["pr_air_blocks"]
        self._chain = funcs["pr_chain"]
        self._device = device
        self._index = device.index
        # rows -> pr_air_blocks(rows), positive results only: the grid width
        # depends on the device, the row count is 4 * batch.
        self._blocks: dict[int, int] = {}

    def _check(
        self, tensor: torch.Tensor, dtype: Any, shape: tuple[int, ...], name: str
    ) -> None:
        """Guard what the C ABI cannot: raw pointers carry no shape or dtype."""
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or tensor.device != self._device
            or not tensor.is_contiguous()
        ):
            raise RuntimeError(
                f"PENNY_W4_SAMPLER: bad {name}: shape={tuple(tensor.shape)} "
                f"dtype={tensor.dtype} device={tensor.device}; wanted {shape} "
                f"{dtype} on {self._device}, contiguous"
            )

    def verify(
        self,
        *,
        predicts: torch.Tensor,
        accept_index: torch.Tensor,
        accept_token_num: torch.Tensor,
        candidates: torch.Tensor,
        retrive_index: torch.Tensor,
        retrive_next_token: torch.Tensor,
        retrive_next_sibling: torch.Tensor,
        uniform_samples: torch.Tensor,
        uniform_samples_for_final_sampling: torch.Tensor,
        target_probs: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
        pre_k_probs: torch.Tensor,
        draft_probs: Optional[torch.Tensor] = None,
        threshold_single: float,
        threshold_acc: float,
        deterministic: bool = True,
    ) -> None:
        """Launch pr_air_w4 then pr_chain, both on the caller's current stream; raise on any failure.

        The repeat/scratch allocations above, both kernels and the NaN probe
        below are all enqueued on that one stream, so their order is the code
        order; an explicit stream could launch ahead of them and reorder the
        pair.

        ``target_probs`` is the (bs, W, V) FP32 top-k renormalized distribution
        ``top_p_renorm_prob`` would otherwise consume (pr_air_w4's read-only
        probs), ``top_ps`` the batch's per-request top_p and ``top_ks`` the
        ORIGINAL per-request top_k ints (bs,) — not the draft-slot repeat the
        top-k kernel takes. pr_air_w4 writes a dense output and the page map
        pr_chain skips empty chunks with; the AIR workspace and the mask / page
        map are borrowed scratch and are dropped before this returns.

        ``pre_k_probs`` is the caller's OWNED (bs, W, V) buffer that still holds
        the original pre-top-k softmax and doubles as pr_air_w4's dense output,
        the way the top-p step reuses its own probability matrix instead of a
        fresh ``torch.empty``: rows of a request with top_p == 1.0 and top_k
        disabled keep those original bits in place, untouched. It must be a
        buffer distinct from ``target_probs`` and outlive the asynchronous
        launch: the caller holds it and drops every reference before leaving
        its borrow scope.
        """
        # pr_chain hardcodes the chain links and one candidate per row, and needs
        # no draft distribution at all: the tree kernel's contract, not a real
        # tree's, and not rejection sampling's.
        if deterministic is not True or draft_probs is not None:
            raise RuntimeError(
                "PENNY_W4_SAMPLER: requires deterministic=True and draft_probs=None"
            )
        bs = accept_token_num.shape[0]
        rows = W * bs
        self._check(target_probs, torch.float32, (bs, W, VOCAB), "target_probs")
        self._check(pre_k_probs, torch.float32, (bs, W, VOCAB), "pre_k_probs")
        self._check(top_ps, torch.float32, (bs,), "top_ps")
        self._check(top_ks, torch.int32, (bs,), "top_ks")
        if pre_k_probs.data_ptr() == target_probs.data_ptr():
            raise RuntimeError(
                "PENNY_W4_SAMPLER: pre_k_probs must be a buffer separate "
                "from target_probs"
            )
        top_p = torch.repeat_interleave(top_ps, W, dim=0)  # the native top_ps repeat

        # Borrowed scratch, all of it fully written or rewritten by pr_air_w4 on
        # every call — the dense output is not: pre_k_probs, the caller's buffer,
        # is that output and already holds the original pre-top-k softmax, which
        # unrestricted rows must keep. The caller is responsible for keeping it
        # alive until the stream catches up.
        # pr_air asks for a >=128B aligned workspace; the graph-pool bump arena
        # aligns every block to 512B and the caching allocator is stricter.
        workspace = torch.empty(
            rows * WS_BYTES_PER_ROW, dtype=torch.uint8, device=self._device
        )
        masks = torch.empty(
            (rows, MASK_GROUPS, MASK_WORDS), dtype=torch.uint32, device=self._device
        )
        pages = torch.empty(
            (rows, MASK_GROUPS), dtype=torch.uint32, device=self._device
        )

        stream = torch.cuda.current_stream(self._index).cuda_stream
        if rows not in self._blocks:
            blocks = self._air_blocks(rows)
            if blocks <= 0:  # negative: a failed device or occupancy query
                raise RuntimeError(
                    f"PENNY_W4_SAMPLER: pr_air_blocks({rows}) -> {blocks}"
                )
            self._blocks[rows] = blocks
        blocks = self._blocks[rows]

        # Validate every pr_chain pointer too: nothing may be launched and then
        # abandoned halfway through the pair on a shape mistake.
        for tensor, dtype, shape, name in (
            (predicts, torch.int32, (rows,), "predicts"),
            (accept_index, torch.int32, (bs, W), "accept_index"),
            (candidates, torch.int64, (bs, W), "candidates"),
            (retrive_index, torch.int64, (bs, W), "retrive_index"),
            (retrive_next_token, torch.int64, (bs, W), "retrive_next_token"),
            (retrive_next_sibling, torch.int64, (bs, W), "retrive_next_sibling"),
            (uniform_samples, torch.float32, (bs, W), "uniform_samples"),
            (
                uniform_samples_for_final_sampling,
                torch.float32,
                (bs,),
                "uniform_samples_for_final_sampling",
            ),
        ):
            self._check(tensor, dtype, shape, name)

        rc = self._air(
            target_probs.data_ptr(),  # read-only post-top-k probs
            top_p.data_ptr(),
            pre_k_probs.data_ptr(),  # out: the caller's pre-top-k matrix, reused
            workspace.data_ptr(),
            masks.data_ptr(),
            pages.data_ptr(),
            None,  # ref_or_null: the live path wants no comparison buffer
            top_ks.data_ptr(),  # one int32 per request, bs = rows / 4
            rows,
            blocks,
            stream,
        )
        if rc != 0:  # cudaError_t of the AIR launch sequence
            raise RuntimeError(f"PENNY_W4_SAMPLER: pr_air_w4 -> {rc}")

        maybe_detect_nan(pre_k_probs, "v2 verify: target_probs after top_p_renorm")

        rc = self._chain(
            predicts.data_ptr(),
            accept_index.data_ptr(),
            accept_token_num.data_ptr(),
            candidates.data_ptr(),
            retrive_index.data_ptr(),
            retrive_next_token.data_ptr(),
            retrive_next_sibling.data_ptr(),
            uniform_samples.data_ptr(),
            uniform_samples_for_final_sampling.data_ptr(),
            pre_k_probs.data_ptr(),  # pr_air_w4's dense output, read-only for the draw
            pages.data_ptr(),  # pr_air_w4's own page map of that output
            bs,
            float(threshold_single),
            float(threshold_acc),
            stream,
        )
        if rc != 0:  # cudaError_t of the verify draw
            raise RuntimeError(f"PENNY_W4_SAMPLER: pr_chain -> {rc}")

        if bs not in _logged_batches:
            _logged_batches.add(bs)
            logger.info(
                "PENNY_W4_SAMPLER batch=%d rows=%d blocks=%d pr_air_w4+pr_chain",
                bs,
                rows,
                blocks,
            )
        # Drop the scratch while the caller's borrow scope is still open; the
        # dense output (pre_k_probs) belongs to the caller now.
        del workspace, masks, pages, top_p


def _directory() -> Optional[str]:
    """The sampler directory the environment names, or None when it names nothing.

    The literal ``package`` resolves beside this file, so an image selects the
    pair its own packaging step installed into that package with no host path
    in the environment; any other value names an explicit directory, which is
    how a dev-tested build outside the package stays selectable.
    """
    value = os.environ.get(ENV_DIR)
    if value == "package":
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
    return value


def plan(
    *,
    verify_input: Any,
    sampling_info: Any,
    batch_size: int,
    vocab_size: int,
    device: Any,
    use_rejection_sampling: bool,
) -> Optional[PennyW4Sampler]:
    """The sampler for this step, or None when the arm does not apply.

    None whenever anything the two builds assume fails: they are target-only,
    W=4, V=248320, nonbranching (top-k=1 chain), one rank, CUDA, batch 1..7, and
    the batch must actually sample with both top-k and top-p and without min_p.
    """
    directory = _directory()
    if directory is None:
        return None
    device = torch.device(device)
    if device.type != "cuda":
        return None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if (
        use_rejection_sampling
        or not 1 <= batch_size <= MAX_BATCH
        or vocab_size != VOCAB
        or verify_input.tree_topk != 1
        or verify_input.draft_token_num != W
        or verify_input.max_tree_depth != W
        or not sampling_info.need_top_k_sampling
        or not sampling_info.need_top_p_sampling
        or sampling_info.need_min_p_sampling
    ):
        return None
    from sglang.srt.distributed import get_tp_group

    if get_tp_group().world_size != 1:
        return None
    key = (directory, device.index)
    sampler = _samplers.get(key)
    if sampler is None:
        sampler = _samplers[key] = PennyW4Sampler(directory, device)
    return sampler
