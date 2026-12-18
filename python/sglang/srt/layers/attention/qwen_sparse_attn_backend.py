"""Sparse-attention backend for Qwen4-Exp models with an indexer.

The backend is installed as the full-attention side of Qwen4-Exp's hybrid backend;
linear-attention layers continue to use GDN.
"""

from __future__ import annotations

import logging
import math
import os
from copy import copy
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.qsa.config import (
    QSA_VARIANT_COMPRESSED,
    is_qwen_qsa,
    parse_qsa_profile,
)
from sglang.srt.layers.attention.qsa.kernel import (
    QSA_PREFILL_ALL_VISIBLE_MAX_BATCH,
    qsa_sparse_attention,
)
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_qsa_row_ranges,
    build_rope_position_matrix,
    compressed_decode_view,
    pending_ring_groups,
    pending_ring_groups_required,
)
from sglang.srt.layers.attention.qsa.nvfp4_kv import (
    nvfp4_gather_dequant,
    qwen_sparse_kv_extraction_compact_nvfp4_triton,
)
from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
    qwen_sparse_valid_counts_triton,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
    sparse_gqa_paged_prefill_triton,
)
from sglang.srt.layers.attention.qsa.stall_diagnostics import QSAStallDiagnostics
from sglang.srt.model_executor.forward_batch_info import ForwardMode

logger = logging.getLogger(__name__)


_TRTLLM_SPARSE_PAGE_SIZE = 64

# FlashInfer's trtllm-gen / XQA paged decode takes one workspace per call whose
# first 8 MiB are the split-K semaphores and the rest is the reduction scratch
# (flashinfer 0.7.0.post1 decode.py -> xqa_wrapper.cu / mha.cu). The API only
# requires the buffer to be zeroed before its FIRST use: a completed launch
# returns the counters to zero and every launch overwrites the scratch rows it
# addresses. So the buffer is exclusive per *launch*, not per backend object --
# and every consumer of a width can share one allocation instead of reserving
# one 128 MiB workspace each. At the shipped recipe the consumers are the
# target-verify backend, the draft-extend backend and the draft-step children,
# one per draft step after the first (QwenSparseMultiStepDraftBackend builds
# speculative_num_steps - 1 of them, and a width's draft-token count is its
# steps + 1): W4 = 3 steps -> 2 children, so 4 workspaces; the adaptive W4+W8
# pair doubles the target/draft-extend pair and adds W8's 6 children, so 12.
# That is a structural 384 MiB (fixed) / 1408 MiB (adaptive) per rank.
_TRTLLM_WORKSPACE_BYTES = 128 * 1024 * 1024

# Process-scoped owners of the shareable workspaces, keyed by the device they
# serve (see _trtllm_scratch_is_shareable for the eligibility proof). The
# registry -- not the backend that happened to allocate first -- owns the
# storage, so a width transition can free the retired state's backends without
# freeing what that state's captured graphs still address.
_TRTLLM_SHARED_WORKSPACES: Dict[Tuple[str, int], torch.Tensor] = {}


def _trtllm_workspace_slot(device) -> Tuple[str, int]:
    """Registry key for ``device``; an index-less CUDA device resolves to the
    process's current device so the graph-state hook and the forward path --
    which sees ``q.device`` -- cannot land on two different slots."""
    device = torch.device(device)
    index = device.index
    if index is None and device.type == "cuda":
        index = torch.cuda.current_device()
    return (device.type, -1 if index is None else int(index))


def _trtllm_scratch_is_shareable(runner) -> bool:
    """Whether every QSA trtllm launch behind ``runner`` is stream-ordered.

    The proof is the compute stream, not the process and not the CPU graph pool:
    instances may share a workspace exactly when no two launches that address it
    can be in flight at once. Spec-v2 gives that ordering for free -- the whole
    draft -> target-verify -> draft-extend round is enqueued on the one compute
    stream, the plan stream only prepares metadata and is joined with an
    explicit ``wait_stream`` before any forward, and CUDA-graph capture records
    an address without executing while every replay rides that same compute
    stream. A shared graph memory pool / shared graph registry proves nothing
    about GPU ordering, so it is not what is keyed here.

    Two launch modes instead put attention work on real concurrent streams and
    keep the pre-sharing private workspace per backend: PD-multiplexing (prefill
    and decode on separate green-context streams, one backend per stream group)
    and two-batch overlap (TboAttnBackend children on sub-batch streams). A
    record that cannot answer -- no runner, no launch record, or a mode field
    this tree does not carry -- is not a proof either, which keeps such a backend
    on the pre-change behaviour.
    """
    server_args = getattr(runner, "server_args", None)
    if server_args is None:
        return False
    pdmux = getattr(server_args, "enable_pdmux", None)
    tbo = getattr(server_args, "enable_two_batch_overlap", None)
    if pdmux is None or tbo is None:
        return False
    # ponytail: the domain is the launch mode plus the device, not an observed
    # stream identity. A future mode that runs two QSA consumers concurrently on
    # one device without one of these flags has to join this gate (or the stream
    # becomes part of the key); until then pdmux/TBO are the only launches this
    # repo splits attention across streams.
    return not (pdmux or tbo)


def _trtllm_scratch_is_capturing(device) -> bool:
    """True when a CUDA-graph capture is running on this thread's stream.

    An allocation made inside a capture comes from the capture's memory pool, so
    the pool -- not this process-scoped registry -- would decide how long the
    shared scratch lives and which other capture is handed the same bytes.
    """
    return torch.device(device).type == "cuda" and bool(
        torch.cuda.is_current_stream_capturing()
    )


def _new_trtllm_workspace(device) -> torch.Tensor:
    # Zeroed here and once: the trtllm/XQA contract is zeroed semaphores before
    # the first launch on a buffer, and a completed launch returns them to zero.
    return torch.zeros(_TRTLLM_WORKSPACE_BYTES, dtype=torch.uint8, device=device)


def _acquire_trtllm_workspace(shareable: bool, device) -> torch.Tensor:
    """The workspace one launch may use: the device's shared scratch when its
    execution domain is provably serialized, else a private zeroed buffer."""
    if not shareable or _trtllm_scratch_is_capturing(device):
        return _new_trtllm_workspace(device)
    slot = _trtllm_workspace_slot(device)
    workspace = _TRTLLM_SHARED_WORKSPACES.get(slot)
    if workspace is None:
        workspace = _new_trtllm_workspace(device)
        _TRTLLM_SHARED_WORKSPACES[slot] = workspace
    return workspace


def _extend_token_to_batch_idx(
    extend_seq_lens: torch.Tensor,
    extend_seq_lens_cpu: Optional[List[int]],
    batch_size: int,
    device,
) -> torch.Tensor:
    """repeat_interleave(arange(batch_size), extend_seq_lens), sized from the host lens
    when they line up; without them it reads the size back (a stream sync)."""
    output_size = None
    if (
        extend_seq_lens_cpu is not None
        # A non-host device tensor would sync once per element when summed;
        # only host-resident lengths may size the expansion.
        and not (
            isinstance(extend_seq_lens_cpu, torch.Tensor)
            and extend_seq_lens_cpu.device.type != "cpu"
        )
        and len(extend_seq_lens_cpu) == batch_size
        and extend_seq_lens.dim() == 1
        and extend_seq_lens.shape[0] == batch_size
    ):
        output_size = sum(int(x) for x in extend_seq_lens_cpu)
    return torch.repeat_interleave(
        torch.arange(batch_size, device=device, dtype=torch.int32),
        extend_seq_lens.to(torch.long),
        output_size=output_size,
    )


@lru_cache(maxsize=1)
def _resolve_trtllm_sparse_decode():
    """FlashInfer paged decode for the post-gather sparse attention.

    On Blackwell the FA4 cute varlen fallback runs a prefill-shaped kernel
    at decode row counts. FlashInfer's paged decode API avoids that fallback
    while keeping the gathered scratch page-aligned.
    """
    from sglang.srt.utils import is_sm100_supported, is_sm120

    # This path is numerically validated on SM100 and SM120. Do not widen it
    # to every SM12x device: it silently corrupts long-context decode on
    # SM121/GB10.
    if not (is_sm100_supported() or is_sm120()):
        return None
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    except ImportError:
        return None
    return trtllm_batch_decode_with_kv_cache


# The private direct-slot XQA serves one window: the fixed-W4 target verify, at 4
# query rows per request.
_PENNY_DIRECT_SLOT_ROWS = 4


@lru_cache(maxsize=1)
def _load_penny_direct_slot_xqa():
    """The direct-slot module, imported but NOT built.

    ``None`` off the screened device (the path is the SM120 FP8 XQA build). The
    import is the only work done here: an unrelated run that merely has the
    switch set -- draft-only, TP2, a C1/C2 concurrency -- hashes no pinned CUDA
    source and builds no kernel. The build belongs to the first qualified
    forward, where it can be checked against capture state.
    """
    from sglang.srt.utils import is_sm120

    if not is_sm120():
        return None
    from sglang.srt.layers.attention.qsa import slot_xqa

    return slot_xqa


def _penny_direct_slot_xqa():
    """The direct-slot module when the private switch is on, else ``None``.

    Read per forward, so a run that never turns the switch on never even imports
    the module.
    """
    if not envs.SGLANG_PENNY_QSA_DIRECT.get():
        return None
    return _load_penny_direct_slot_xqa()


def _penny_direct_slot_module(slot_xqa, device):
    """The loaded module, built on the first qualified forward.

    Building is nvcc plus a dlopen, so it may not happen while this thread is
    capturing. The guard is the stream's own capture state, not
    ``metadata.is_cuda_graph``: the capture path runs this forward eagerly (twice,
    in ``capture_one``) before it captures, with that flag already set, so the
    first build lands there. A first build that does find itself capturing is that
    ordering broken, and it raises rather than recording a half-built launch into
    the graph.
    """
    if not slot_xqa.is_built() and _trtllm_scratch_is_capturing(device):
        raise RuntimeError(
            "QSA direct-slot XQA reached its first qualified launch inside a "
            "CUDA-graph capture; the build (nvcc + dlopen) needs an eager warmup "
            "forward first"
        )
    return slot_xqa.build()


def _penny_direct_slot_qualified(
    slot_xqa, forward_batch, metadata, q, k_buffer, v_buffer, topk_indices
) -> bool:
    """Whether this call is the recipe the direct-slot path was screened on.

    Host-side mode and shape arithmetic only -- no device read, so it costs no
    synchronisation per forward. Qualified is:

    * a real TARGET_VERIFY batch (not draft-extend, not ordinary decode, not a DP
      pseudo-extend rewrite of either) at the fixed-W4 launch width:
      ``speculative_eagle_topk=1``, 4 draft tokens, exactly 4 query rows per
      request. An adaptive selection running W8 has 8 rows per request and stays
      on the stock launch, and nothing here looks at ``speculative_adaptive``
      itself -- fixed-W4 runs through that machinery and is told apart by width;
    * more than 2 requests, with no upper bound, so C3 through C16 and beyond all
      go direct while C1/C2 keep the paged-decode launch they are qualified on;
    * the TP1 Flash-Next geometry the pinned kernel was built for: 24 Q heads = 2
      KV heads x 12, head dim 256, FP8 E4M3 pool, BF16 query. TP2 splits that to
      1 KV head and 12 Q heads and stays stock, and a pool that stores no FP8 K/V
      buffer at all (packed NVFP4) has nothing here to read directly;
    * resolve-consumable per-row metadata: an expanded request id and a visible
      length for every query row, and an index row that fits a slot row.
    """
    if k_buffer is None or v_buffer is None:
        # Nothing to read directly: an NVFP4 pool answers with no FP8 K/V buffer,
        # and this FP8-only selector must decline it rather than inspect it.
        return False
    batch_size = int(getattr(forward_batch, "batch_size", 0) or 0)
    rows, width = topk_indices.shape
    if batch_size <= 2 or int(rows) != _PENNY_DIRECT_SLOT_ROWS * batch_size:
        return False
    forward_mode = getattr(forward_batch, "forward_mode", None)
    spec_info = getattr(forward_batch, "spec_info", None)
    if (
        forward_mode is None
        or not forward_mode.is_target_verify()
        or spec_info is None
        or int(getattr(spec_info, "topk", 1) or 1) != 1
        or int(getattr(spec_info, "draft_token_num", 0) or 0) != _PENNY_DIRECT_SLOT_ROWS
    ):
        return False
    req_rows = metadata.row_req_pool_indices
    if (
        req_rows is None
        or int(req_rows.shape[0]) != rows
        or int(metadata.sequence_lengths.shape[0]) != rows
        or int(width) > slot_xqa.MAX_SEQ_LEN
    ):
        return False
    return bool(
        q.dtype is torch.bfloat16
        and k_buffer.dtype is torch.float8_e4m3fn
        and v_buffer.dtype is k_buffer.dtype
        and q.shape[1:] == (slot_xqa.NUM_Q_HEADS, slot_xqa.HEAD_DIM)
        and k_buffer.shape[1:] == (slot_xqa.NUM_KV_HEADS, slot_xqa.HEAD_DIM)
        and v_buffer.shape == k_buffer.shape
        and q.is_contiguous()
        and k_buffer.is_contiguous()
        and v_buffer.is_contiguous()
    )


@lru_cache(maxsize=1)
def _resolve_flash_attn_varlen_func():
    """The dense varlen kernel behind the packed sparse-decode fallback.

    SM120 uses SGLang's architecture-owned FA4 dispatcher. Other platforms
    prefer classic flash_attn (FA2) before flash-attn-4's cute interface.
    """
    from sglang.srt.utils import is_sm120_supported

    if is_sm120_supported():
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            flash_attn_varlen_func,
        )

        return flash_attn_varlen_func
    try:
        from flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func
    except ImportError:
        pass
    try:
        from flash_attn.cute.interface import flash_attn_varlen_func as cute_varlen_func

        def flash_attn_varlen_func(*args, **kwargs):
            output = cute_varlen_func(*args, **kwargs)
            # The cute interface returns (out, lse); lse is None here.
            return output[0] if isinstance(output, tuple) else output

        return flash_attn_varlen_func
    except ImportError as exc:
        raise ImportError(
            "QSA decode requires flash_attn (FA2) or flash-attn-4 "
            "(FA4 cute) for its packed varlen fallback."
        ) from exc


class QwenSparseAttnMetadata(msgspec.Struct, frozen=True):
    """Per-forward metadata consumed by core sparse attention."""

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    token_slot_table: torch.Tensor
    indexer_metadata: QSAIndexerMetadata
    row_req_pool_indices: Optional[torch.Tensor] = None
    is_cuda_graph: bool = False
    fa2_valid_counts: Optional[torch.Tensor] = None
    fa2_cu_seqlens_k: Optional[torch.Tensor] = None
    fa2_cu_seqlens_q: Optional[torch.Tensor] = None


class QSAMTPSharedSparseIndices:
    """Target-aligned sparse selection shared across one MTP iteration.

    The draft-extend pass runs the QSA indexer on target-aligned hidden
    states; its final row per request is the freshest selection the draft
    will see this iteration.  The following speculative decode steps reuse
    that selection instead of running the indexer at all -- the draft's
    positions advance by at most speculative_num_steps tokens, so the
    captured indices stay causally valid (logical indices below a row length
    that only grows) while the indexer's QK projection, MQA logits and top-k
    disappear from the decode graph.

    Buffers are persistent and written/read via static request indices, so
    both the capture (inside the draft-extend graph) and the lookup (inside
    the decode graphs) record and replay cleanly.  Row ``num_requests`` is
    the trash row: captures for padded or degenerate requests are routed
    there (live request rows are always below ``num_requests``).  Adaptive
    speculative decoding keeps one instance per candidate width -- the tail
    geometries differ and each width's graphs bake these addresses -- which makes
    ``handoff_from`` part of a width transition.
    """

    def __init__(
        self, *, layer_ids, num_requests, token_topk, tail_width, device
    ) -> None:
        self.layer_slots = {int(l): i for i, l in enumerate(sorted(layer_ids))}
        self.tail_width = tail_width
        self.trash_row = num_requests
        # Logical index 0 keeps never-captured rows (graph warmup dummies)
        # attending exactly the first token instead of an empty/invalid set.
        self.indices = torch.zeros(
            (len(self.layer_slots), num_requests + 1, token_topk + tail_width),
            dtype=torch.int32,
            device=device,
        )
        self.captured_len = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self._tail_offsets = torch.arange(tail_width, device=device)

    def handoff_from(self, other) -> None:
        """Seed this width's cache from the width being retired, in place.

        The frozen selection and the length it was captured at belong to the
        request; only the tail columns are per-width, and those ``lookup``
        recomputes from ``captured_len``.  Adaptive decoding therefore has to
        move the shared part when the active width changes: the controller
        activates a width at the next actual forward, so that draft would
        otherwise read a cache its own draft-extend never wrote -- zeros after a
        prefill at another width, a previous request's rows on a return.

        Device-to-device into the existing storage, so the incoming graphs keep
        the addresses they baked; ordered on the current stream behind the
        outgoing width's draft-extend, with no host/device synchronisation and
        no copy of the differently sized tail columns.
        """
        if other.layer_slots != self.layer_slots:
            raise ValueError(
                f"QSA MTP index handoff between different layer sets: "
                f"{sorted(other.layer_slots)} -> {sorted(self.layer_slots)}"
            )
        if other.indices.shape[0] != self.indices.shape[0]:
            raise ValueError(
                "QSA MTP index handoff between caches of different request counts"
            )
        frozen = self.indices.shape[-1] - self.tail_width
        if other.indices.shape[-1] - other.tail_width != frozen:
            raise ValueError(
                f"QSA MTP index handoff with different frozen widths: "
                f"{other.indices.shape[-1] - other.tail_width} != {frozen}"
            )
        self.indices[..., :frozen].copy_(other.indices[..., :frozen], non_blocking=True)
        self.captured_len.copy_(other.captured_len, non_blocking=True)

    def capture(
        self,
        topk_indices: torch.Tensor,
        req_pool_indices: torch.Tensor,
        captured_lens: torch.Tensor,
        layer_id: int,
    ) -> None:
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        self.indices[slot, :, : topk_indices.shape[1]].index_copy_(
            0, rows, topk_indices.to(self.indices.dtype)
        )
        self.captured_len[slot].index_copy_(0, rows, captured_lens.to(torch.int32))

    def lookup(
        self,
        req_pool_indices: torch.Tensor,
        current_positions: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Frozen selection plus the positions drafted since the capture.

        The drafted positions are exactly ``[captured_len, current_position]``
        -- disjoint from the frozen set by construction -- and follow the
        frozen selection's valid entries; the rest of the row is -1 (dropped
        downstream).
        """
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        out = self.indices[slot, rows]
        frozen_width = out.shape[1] - self.tail_width
        base = self.captured_len[slot, rows].to(torch.int64)
        tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
        # The packed K/V gather (qwen_sparse_kv_extraction_compact_triton) keeps
        # only each row's first valid_count columns, so the drafted positions go
        # right after the frozen selection's valid entries (contiguous at the
        # front) instead of after its -1 padding, where they were dropped
        # whenever the context was shorter than the frozen top-k.
        frozen_count = (out[:, :frozen_width] >= 0).sum(dim=1, keepdim=True)
        out[:, frozen_width:] = -1
        out.scatter_(
            1,
            frozen_count + self._tail_offsets.unsqueeze(0),
            torch.where(valid, tail, -1).to(out.dtype),
        )
        return out


class QwenSparseAttnBackend(AttentionBackend):
    """QSA backend using trtllm-gen decode with a packed FA2/FA4 fallback."""

    # GPU-only serving: compressed addressing is arithmetic and the graph
    # replay refresh runs on device, so graphed decode iterations never need
    # the FutureMap's resolved CPU lengths.  Eager spec paths (bs above the
    # graph range, or graphs disabled) pay one explicit readback per forward
    # instead of the resolved mirror -- an accepted trade for dropping the
    # per-iteration scheduler sync on the graphed serving path.
    needs_cpu_seq_lens: bool = False

    def __init__(self, runner=None) -> None:
        self.runner = runner
        self.token_to_kv_pool = getattr(runner, "token_to_kv_pool", None)
        self.device = getattr(runner, "device", None)
        model_config = getattr(runner, "model_config", None)
        config = getattr(model_config, "hf_text_config", None)
        if config is None:
            config = getattr(model_config, "hf_config", None)
        # Normalized view of the config's QSA schema.  Compressed (Qwen4-Exp)
        # and tokenwise (Qwen3Next-DSA) variants share this backend; the
        # field reads below keep the existing Qwen4-Exp behavior unchanged.
        self.qsa_profile = parse_qsa_profile(config)
        self.max_context_len = int(getattr(model_config, "context_len", 0))
        self.compress_ratio = (
            self.qsa_profile.compress_ratio
            if self.qsa_profile is not None
            else int(getattr(config, "indexer_compress_ratio", 4))
        )
        req_pool = getattr(runner, "req_to_token_pool", None)
        self.req_to_token = getattr(req_pool, "req_to_token", None)
        self.req_to_token_pool = req_pool
        self.forward_metadata: Optional[QwenSparseAttnMetadata] = None
        self._cuda_graph_metadata: Dict[
            Tuple[ForwardMode, int], QwenSparseAttnMetadata
        ] = {}
        self._cuda_graph_max_tokens = 0
        self._fa2_scratch: Dict[
            Tuple[int, int, torch.dtype, torch.device],
            Tuple[torch.Tensor, torch.Tensor],
        ] = {}
        # Scratch handed to CUDA graph capture, keyed by packed-K data_ptr: the
        # graphs keep raw pointers to it after a larger eager batch replaces the
        # live pair in _fa2_scratch, so the backend must hold it alive.
        self._fa2_graph_scratch: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        # Direct-slot (SGLANG_PENNY_QSA_DIRECT) slot tables + valid counts, and
        # the same capture-retention rule as the packed-K pair above: a graph
        # keeps the raw address of the tables it baked, so the pair a capture was
        # handed outlives the live pair a later, larger eager call replaces it
        # with. Only the direct path ever touches either dict.
        self._direct_slot_scratch: Dict[
            Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._direct_slot_graph_scratch: Dict[
            int, Tuple[torch.Tensor, torch.Tensor]
        ] = {}
        # Shapes the direct path has already reported dispatching for.
        self._direct_slot_logged: set = set()
        self._qsa_prefill_compressed_scratch: Dict[
            Tuple[int, int, torch.dtype, torch.device], torch.Tensor
        ] = {}
        self._qsa_prefill_indices_scratch: Dict[
            Tuple[int, torch.device], torch.Tensor
        ] = {}
        self._graph_seq_lens = None
        self._graph_token_to_batch = None
        self._graph_cu_seqlens_q = None
        self._graph_fa2_valid_counts = None
        self._graph_fa2_cu_seqlens_k = None
        self._graph_write_locs = None
        self._graph_compressed_page_table = None
        self._graph_compressed_lengths = None
        self._graph_prefix_lengths = None
        self._graph_dummy_token_slot_table = None
        self._graph_dummy_out_cache_loc = None
        self._graph_row_req_pool_indices = None
        self._trtllm_sparse_tables = {}
        self._mtp_shared_sparse_indices = None
        # This backend's view of the trtllm-gen/XQA scratch: the process-owned
        # workspace shared by its execution domain, or a private one when the
        # launch is not provably stream-serialised. Only ever assigned through
        # _ensure_trtllm_workspace, which materialises it once so the address
        # every CUDA graph bakes lives as long as the graphs that reference it.
        self._trtllm_workspace = None
        self._trtllm_scratch_shareable = _trtllm_scratch_is_shareable(runner)
        # NVFP4 KV (local): gathers dequantize into a scratch of this dtype, so the
        # downstream decode/prefill kernels see the same layout as an FP8 cache.
        self._nvfp4_scratch_dtype = (
            torch.bfloat16
            if os.environ.get("SGLANG_QSA_NVFP4_SCRATCH", "fp8") == "bf16"
            else torch.float8_e4m3fn
        )
        self._kv_quant_method = False  # resolved lazily; False = not looked up yet
        self._native_fp4 = os.environ.get("SGLANG_QSA_NATIVE_FP4", "")
        self._graph_extend_lens = None
        self._graph_extend_lens_pin = None
        self.qsa_stall_diagnostics = (
            QSAStallDiagnostics() if envs.SGLANG_QSA_STALL_DIAGNOSTICS.get() else None
        )
        if self.qsa_stall_diagnostics is not None:
            logger.info(
                "QSA stall diagnostics enabled (30s stall threshold, cross-layer prefill markers)"
            )

    def _kv_cache_quant_method(self):
        """The pool's KV quant method (``None`` for a plain FP8 pool), looked up once.

        A backend built without __init__ (a lightweight test fixture) simply has
        no cached answer yet; the lookup below answers for it once.
        """
        qm = getattr(self, "_kv_quant_method", False)
        if qm is False:
            getter = getattr(self.token_to_kv_pool, "get_kv_cache_quant_method", None)
            qm = getter() if getter is not None else None
            self._kv_quant_method = qm
        return qm

    def _nvfp4_write_scales(self, layer):
        """(k_scale, v_scale) device slices to write a packed pool with, else None.

        Only the quant method's own scale tensors, never a KV buffer: asking the
        pool for its raw KV here would take a cache reload that the write itself
        does not need, and no stall marker is watching before the first
        ``mark_before_kv_getters``. Device slices, not Python floats: CUDA graphs
        must read them at replay.
        """
        qm = self._kv_cache_quant_method()
        if getattr(qm, "name", None) != "nvfp4":
            return None
        lid = layer.layer_id
        return qm.k_scales_gpu[lid : lid + 1], qm.v_scales_gpu[lid : lid + 1]

    def _nvfp4_view(self, layer):
        """(k_fp4, v_fp4, k_sf, v_sf, k_global, v_global) when the pool stores NVFP4, else None.

        Reads the packed buffers, so it waits on a cache reload: call it only
        after ``mark_before_kv_getters`` has put that wait under the stall
        monitor.
        """
        scales = self._nvfp4_write_scales(layer)
        if scales is None:
            return None
        k, v, k_sf, v_sf = self.token_to_kv_pool.get_raw_kv_buffer(layer.layer_id)
        return (k, v, k_sf, v_sf, scales[0], scales[1])

    def _set_kv_buffer(self, layer, loc, k, v):
        scales = self._nvfp4_write_scales(layer)
        if scales is None:
            self.token_to_kv_pool.set_kv_buffer(layer, loc, k, v)
            return
        # HybridLinearKVPool.set_kv_buffer defaults k_scale/v_scale to the float 1.0,
        # which makes the NVFP4 quantizer build a CUDA tensor from a Python float --
        # a CPU->GPU copy that CUDA graph capture rejects. Pass the device scales.
        self.token_to_kv_pool.set_kv_buffer(
            layer, loc, k, v, k_scale=scales[0], v_scale=scales[1]
        )

    @staticmethod
    def _is_speculative_paged_mode(forward_mode) -> bool:
        if forward_mode is None:
            return False
        return forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()

    @property
    def _pending_ring_groups(self) -> int:
        """Groups the pending index-K ring holds; the pool fixes this at construction.

        Read defensively: a backend built before its pool resolves (and every
        ``__new__``-style harness) has no pool to ask, and unknown capacity is
        not proven capacity -- the guard then refuses every multi-row verify
        window rather than raising AttributeError. Graph capture resolves the
        real pool first (``_capture_cuda_graph_metadata``), and a tokenwise-QSA
        pool genuinely has no ring: it compresses at ratio 1, so the same
        answer already refused its windows wider than one token before this
        correction and still does.
        """
        return pending_ring_groups(getattr(self, "token_to_kv_pool", None))

    @staticmethod
    def _can_use_qsa_prefill_all_visible(
        max_length: int,
        num_sequences: int,
        token_topk: int,
    ) -> bool:
        return (
            max_length <= token_topk
            and num_sequences <= QSA_PREFILL_ALL_VISIBLE_MAX_BATCH
        )

    def _require_chain_speculation(self, forward_mode, spec_info) -> None:
        if forward_mode is None or not forward_mode.is_target_verify():
            return
        if int(getattr(spec_info, "topk", 1) or 1) != 1:
            raise NotImplementedError(
                "Qwen QSA target verification supports only " "speculative_eagle_topk=1"
            )
        draft_tokens = int(getattr(spec_info, "draft_token_num", 0) or 0)
        # One span model for both sides of the ring: the pool sized its group
        # count off the resolved LAUNCH-MAXIMUM draft-token window (with
        # headroom for the retained prefix a partial group may still read), so
        # a verify window is legal exactly when the groups it needs are among
        # the groups the allocation holds. At ratio 4: W2-W4 -> 2 groups,
        # W8 -> 3, W16 -> 5 (#46125 -- there is no small-width exemption).
        # Asking for a window wider than the launch capacity -- an active width
        # the ring was never sized for, an unresolved pool, or a pool built
        # before the ring existed -- is the only thing that raises here.
        required = pending_ring_groups_required(
            draft_tokens=draft_tokens, compress_ratio=self.compress_ratio
        )
        groups = self._pending_ring_groups
        if required > groups:
            raise NotImplementedError(
                "Qwen QSA requires a verify window the pending index-key ring "
                f"can hold: {draft_tokens} draft tokens need {required} ring "
                f"groups at compress ratio {self.compress_ratio}, the QSA pool "
                f"holds {groups}; raise the launch maximum draft-token count "
                "(speculative_num_draft_tokens / the adaptive candidate table) "
                "so the ring is sized for every width the run can select"
            )

    @staticmethod
    def _speculative_max_row_length(forward_batch, sequence_lengths) -> int:
        """Column bound for the token-slot gather on speculative paged rows.

        Row lengths live only on device there (they come from the batch's
        positions, which depend on the accepted-token count), so bound them
        with the host-resident request lengths plus the draft window instead
        of syncing every forward. A few extra columns are harmless; a missing
        CPU mirror falls back to one small readback.
        """
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            logger.warning_once(
                "QSA speculative metadata without CPU request lengths: the "
                "token-slot bound reads them back once per forward"
            )
            return max(1, int(sequence_lengths.max()))
        spec_info = forward_batch.spec_info
        draft_window = int(spec_info.draft_token_num) if spec_info is not None else 0
        return max(1, int(seq_lens_cpu.max()) + draft_window)

    @staticmethod
    def _speculative_row_to_request(forward_batch, num_rows: int) -> torch.Tensor:
        batch_size = int(forward_batch.req_pool_indices.numel())
        if batch_size == 0:
            if num_rows == 0:
                return torch.zeros(
                    0,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                )
            raise ValueError(
                "QSA speculative query rows cannot be mapped to an empty batch: "
                f"rows={num_rows}"
            )
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is not None:
            # Draft-extend carries the accepted length per request.  DP batch
            # padding appends zero-length request rows, and DP token padding
            # appends trailing token rows that belong to no request; alias
            # those tail rows to request row 0, mirroring the CUDA-graph
            # speculative layout padding, so gathers stay in bounds.
            repeats = extend_seq_lens[:batch_size].to(dtype=torch.long)
            real_rows = int(repeats.sum().item())
            if real_rows > num_rows:
                raise ValueError(
                    "QSA speculative query rows are fewer than the extend "
                    f"mapping: rows={num_rows}, mapped={real_rows}"
                )
            row_to_request = torch.repeat_interleave(
                torch.arange(
                    batch_size,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                ),
                repeats,
            )
            padding = num_rows - real_rows
            if padding:
                row_to_request = torch.cat(
                    [
                        row_to_request,
                        row_to_request.new_zeros(padding),
                    ]
                )
            return row_to_request
        if num_rows % batch_size != 0:
            raise ValueError(
                "QSA speculative query rows cannot be mapped to requests: "
                f"rows={num_rows}, batch={batch_size}"
            )
        return torch.arange(
            batch_size,
            dtype=torch.long,
            device=forward_batch.req_pool_indices.device,
        ).repeat_interleave(num_rows // batch_size)

    @staticmethod
    def _as_cpu_int_tensor(values, size: int) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values[:size].detach().cpu().to(torch.int32)
        return torch.tensor(values[:size], dtype=torch.int32)

    @classmethod
    def _graph_speculative_layout(
        cls,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu,
        forward_mode,
        spec_info,
        num_padding: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_lengths = cls._as_cpu_int_tensor(seq_lens_cpu, bs)
        if forward_mode.is_target_verify():
            extend_len = int(spec_info.draft_token_num)
            extend_lengths = torch.full((bs,), extend_len, dtype=torch.int32)
        else:
            extend_lengths_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_lengths_cpu is not None:
                extend_lengths = cls._as_cpu_int_tensor(extend_lengths_cpu, bs)
                if extend_lengths.numel() < bs:
                    extend_lengths = torch.cat(
                        [
                            extend_lengths,
                            torch.zeros(bs - extend_lengths.numel(), dtype=torch.int32),
                        ]
                    )
            else:
                extend_lengths = torch.full(
                    (bs,), num_tokens // max(bs, 1), dtype=torch.int32
                )
        num_padding = max(0, min(int(num_padding), bs))
        if num_padding:
            extend_lengths = extend_lengths.clone()
            extend_lengths[bs - num_padding :] = 0
        effective_lengths = (
            base_lengths + extend_lengths
            if forward_mode.is_target_verify()
            else base_lengths
        )

        row_lengths = []
        row_prefix_lengths = []
        for seq_len, extend_len in zip(
            effective_lengths.tolist(), extend_lengths.tolist()
        ):
            prefix_len = max(int(seq_len) - int(extend_len), 0)
            row_lengths.append(
                torch.arange(
                    prefix_len + 1,
                    prefix_len + int(extend_len) + 1,
                    dtype=torch.int32,
                ).clamp_max(int(seq_len))
            )
            row_prefix_lengths.append(
                torch.full((int(extend_len),), prefix_len, dtype=torch.int32)
            )
        row_lengths = (
            torch.cat(row_lengths) if row_lengths else torch.empty(0, dtype=torch.int32)
        )
        row_prefix_lengths = (
            torch.cat(row_prefix_lengths)
            if row_prefix_lengths
            else torch.empty(0, dtype=torch.int32)
        )
        actual_rows = row_lengths.numel()
        if actual_rows > num_tokens:
            raise ValueError(
                "QSA CUDA graph speculative layout has inconsistent token count: "
                f"capacity={num_tokens}, actual={actual_rows}"
            )
        repeats = extend_lengths.to(device=req_pool_indices.device, dtype=torch.long)
        row_req_pool_indices = torch.repeat_interleave(req_pool_indices[:bs], repeats)
        # Draft-extend graphs always execute the captured static token shape,
        # while a replay can contain fewer accepted tokens.  The runner packs
        # real rows first and zero-fills the tail, so give those tail rows safe
        # length/request metadata instead of requiring the dynamic row count
        # to equal the graph capacity.
        padding = num_tokens - actual_rows
        if padding:
            row_lengths = torch.cat(
                [row_lengths, torch.ones(padding, dtype=torch.int32)]
            )
            row_prefix_lengths = torch.cat(
                [row_prefix_lengths, torch.zeros(padding, dtype=torch.int32)]
            )
            dummy_req = (
                req_pool_indices[0]
                if req_pool_indices.numel()
                else torch.zeros((), dtype=torch.int32, device=req_pool_indices.device)
            )
            row_req_pool_indices = torch.cat(
                [
                    row_req_pool_indices,
                    dummy_req.to(row_req_pool_indices.dtype).expand(padding),
                ]
            )
        return row_lengths, row_req_pool_indices, row_prefix_lengths

    def _empty_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        """Well-formed zero-row metadata for IDLE/zero-request forwards."""

        device = forward_batch.seq_lens.device
        sequence_lengths = torch.zeros(0, dtype=torch.int32, device=device)
        token_to_batch_idx = torch.zeros(0, dtype=torch.int32, device=device)
        token_slot_table = torch.zeros((0, 1), dtype=torch.int32, device=device)
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if out_cache_loc is None:
            out_cache_loc = torch.zeros(0, dtype=torch.int64, device=device)
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=torch.zeros(0, dtype=torch.int32, device=device),
        )

    @staticmethod
    def _qsa_write_plan(
        *,
        token_slot_table,
        start_blocks,
        end_blocks,
        capacity,
        compress_ratio,
        row_token_starts=None,
        prefix_lens=None,
    ):
        """Compressed-write plan for one forward, computed entirely on device.

        Every mode reduces to "row r writes blocks [start_blocks[r],
        end_blocks[r])": decode / verify / draft-extend rows contribute the
        one block a ratio-multiple length completes, extend rows contribute
        their chunk's blocks. The rows are compacted into ``capacity``
        entries (a shape-derived worst case, so no device-to-host sync) and
        the tail is padded with row 0 / block 0 writing the reserved slot 0,
        matching the CUDA-graph path's inert-write convention.

        A group's compressed slot is its first raw slot // ratio (DSV4-style
        addressing over the page-aligned full-KV cache).
        """
        device = token_slot_table.device
        # The gathered token-slot table must cover every planned group. Its
        # width comes from a host-side length bound, so check the invariant
        # on device (async assert: no sync, still loud) rather than reading
        # past the row.
        torch._assert_async(
            (end_blocks * compress_ratio <= token_slot_table.shape[1]).all()
        )
        counts = (end_blocks - start_blocks).clamp_min(0)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts
        entries = torch.arange(capacity, dtype=torch.long, device=device)
        # Which row owns each compacted entry, and its ordinal within the row.
        rows = torch.searchsorted(ends, entries, right=True)
        valid = entries < ends[-1] if counts.numel() else entries < 0
        rows = torch.where(valid, rows.clamp_max(max(counts.numel() - 1, 0)), 0)
        blocks = torch.where(valid, start_blocks[rows] + entries - starts[rows], 0)
        write_locs = torch.where(
            valid,
            token_slot_table[rows, blocks * compress_ratio].long() // compress_ratio,
            torch.zeros_like(blocks),
        ).to(torch.int32)
        group_end_positions = blocks * compress_ratio + (compress_ratio - 1)
        member_rows = None
        prefix_members = None
        if row_token_starts is not None:
            # member_rows may precede this forward's packed rows when a
            # private chunk-cache tail ends mid-group. prefix_members records
            # exactly how many leading keys must come from the request ring.
            group_starts = blocks * compress_ratio
            member_rows = torch.where(
                valid,
                row_token_starts[rows] + group_starts - prefix_lens[rows],
                torch.zeros_like(blocks),
            )
            prefix_members = torch.where(
                valid,
                (prefix_lens[rows] - group_starts).clamp(min=0, max=compress_ratio - 1),
                torch.zeros_like(blocks),
            )
        return (
            write_locs,
            group_end_positions,
            rows,
            member_rows,
            valid,
            prefix_members,
        )

    def _qsa_build_write_plan(
        self,
        *,
        forward_batch,
        speculative_paged: bool,
        token_slot_table,
        sequence_lengths,
    ):
        """Plan the compressed writes for this forward, device-side only.

        Returns (write_locs, group_end_positions, sequence_ids, member_rows,
        plan_valid, prefix_members). The only per-mode part is the block range
        each row owns, which is device arithmetic over lengths the batch
        already carries.
        """
        ratio = self.token_to_kv_pool.qsa_compress_ratio
        lengths = sequence_lengths.long()
        end_blocks = lengths // ratio
        if forward_batch.forward_mode.is_decode() or speculative_paged:
            # A paged row compresses exactly the block its length completes;
            # its members come from the per-request pending ring.
            start_blocks = end_blocks - (lengths % ratio == 0).long()
            return self._qsa_write_plan(
                token_slot_table=token_slot_table,
                start_blocks=start_blocks,
                end_blocks=end_blocks,
                capacity=int(lengths.numel()),
                compress_ratio=ratio,
            )
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is None:
            raise ValueError("QSA extend write plan requires extend_seq_lens")
        extend_lens = extend_lens.long()[: lengths.numel()]
        prefix_lens = (lengths - extend_lens).clamp_min(0)
        # Each row spans at most ceil(extend_len / ratio) blocks, so the
        # token count and row count bound the plan without a sync.
        capacity = int(forward_batch.input_ids.numel()) // ratio + int(lengths.numel())
        row_token_starts = torch.cumsum(extend_lens, 0) - extend_lens
        return self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=prefix_lens // ratio,
            end_blocks=end_blocks,
            capacity=capacity,
            compress_ratio=ratio,
            row_token_starts=row_token_starts,
            prefix_lens=prefix_lens,
        )

    def _metadata_from_forward_batch(self, forward_batch) -> QwenSparseAttnMetadata:
        self._require_chain_speculation(
            forward_batch.forward_mode,
            getattr(forward_batch, "spec_info", None),
        )
        if self.device is None:
            self.device = forward_batch.seq_lens.device
        if not self.max_context_len:
            self.max_context_len = self.req_to_token.shape[1]
        if forward_batch.forward_mode.is_idle() or forward_batch.seq_lens.numel() == 0:
            # DP attention runs IDLE dummy forwards on ranks without work, and
            # the MTP multi-step wrapper forwards them as zero-row DECODE
            # steps.  Model layers skip attention for these batches, but
            # metadata init is still invoked — return zero-row metadata instead
            # of falling into the extend/decode paths on empty tensors.
            return self._empty_metadata(forward_batch)
        original_mode = getattr(forward_batch, "_original_forward_mode", None)
        if original_mode is not None and self._is_speculative_paged_mode(original_mode):
            # DP MAX_LEN pseudo-extend rewrites the mode to EXTEND with
            # extend_seq_lens == 1 per request, which loses the per-request
            # draft fan-out of target_verify/draft_extend.  Refuse to guess
            # the row mapping instead of silently mis-mapping padded rows.
            raise ValueError(
                "QSA cannot build metadata for DP MAX_LEN pseudo-extend of "
                f"speculative mode {original_mode}: token rows would be "
                "mis-mapped to requests"
            )
        speculative_paged = self._is_speculative_paged_mode(forward_batch.forward_mode)
        if speculative_paged:
            logical_positions = forward_batch.positions
            if logical_positions.ndim == 2:
                logical_positions = logical_positions[0]
            logical_positions = logical_positions.flatten()
            sequence_lengths = (logical_positions + 1).to(torch.int32)
            row_to_request = self._speculative_row_to_request(
                forward_batch, logical_positions.numel()
            )
            row_req_pool_indices = forward_batch.req_pool_indices.index_select(
                0, row_to_request
            )
            max_length = self._speculative_max_row_length(
                forward_batch, sequence_lengths
            )
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            token_to_batch_idx = torch.arange(
                sequence_lengths.numel(),
                device=sequence_lengths.device,
                dtype=torch.int32,
            )
        else:
            sequence_lengths = forward_batch.seq_lens.to(torch.int32)
            batch_size = sequence_lengths.numel()
            seq_lens_cpu = forward_batch.seq_lens_cpu
            if seq_lens_cpu is None and not forward_batch.forward_mode.is_decode():
                prefix_lens_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                extend_lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
                if (
                    prefix_lens_cpu is not None
                    and extend_lens_cpu is not None
                    and not (
                        isinstance(prefix_lens_cpu, torch.Tensor)
                        and prefix_lens_cpu.device.type != "cpu"
                    )
                    and not (
                        isinstance(extend_lens_cpu, torch.Tensor)
                        and extend_lens_cpu.device.type != "cpu"
                    )
                    and len(prefix_lens_cpu) >= batch_size
                    and len(extend_lens_cpu) >= batch_size
                ):
                    seq_lens_cpu = tuple(
                        int(prefix_lens_cpu[i]) + int(extend_lens_cpu[i])
                        for i in range(batch_size)
                    )
            if seq_lens_cpu is None and not forward_batch.forward_mode.is_decode():
                raise ValueError(
                    "QSA prefill metadata requires scheduler-maintained CPU "
                    "sequence or extend lengths"
                )
            if (
                isinstance(seq_lens_cpu, torch.Tensor)
                and seq_lens_cpu.device.type != "cpu"
            ):
                raise ValueError("QSA seq_lens_cpu must be host-resident")
            max_length = (
                int(sequence_lengths.max())
                if seq_lens_cpu is None
                else max(int(seq_lens_cpu[i]) for i in range(batch_size))
            )
            row_req_pool_indices = forward_batch.req_pool_indices[:batch_size]
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            positions = forward_batch.positions
            num_position_tokens = (
                positions.shape[-1] if positions.ndim == 2 else positions.numel()
            )
            if forward_batch.forward_mode.is_decode():
                # Decode owns exactly one query row per request row.  Paged
                # QSA metadata is per query row, so a different count means a
                # padded/mixed layout whose rows cannot be mapped safely.
                if num_position_tokens != batch_size:
                    raise ValueError(
                        "QSA decode requires exactly one query row per request: "
                        f"rows={num_position_tokens}, batch={batch_size}"
                    )
                token_to_batch_idx = torch.arange(
                    batch_size,
                    device=sequence_lengths.device,
                    dtype=torch.int32,
                )
            else:
                extend_seq_lens = forward_batch.extend_seq_lens
                if extend_seq_lens is None:
                    raise ValueError("QSA extend metadata requires extend_seq_lens")
                token_to_batch_idx = _extend_token_to_batch_idx(
                    extend_seq_lens=extend_seq_lens,
                    extend_seq_lens_cpu=getattr(
                        forward_batch, "extend_seq_lens_cpu", None
                    ),
                    batch_size=batch_size,
                    device=sequence_lengths.device,
                )
                # DP MAX_LEN pseudo-extend pads token rows after the real
                # extend rows; the extra rows are trimmed downstream, but the
                # request mapping must never exceed the physical rows.
                if token_to_batch_idx.numel() > num_position_tokens:
                    raise ValueError(
                        "QSA extend request mapping exceeds token rows: "
                        f"mapping={token_to_batch_idx.numel()}, "
                        f"positions={num_position_tokens}"
                    )
        write_locs = None
        group_positions = None
        group_sequence_ids = None
        group_member_rows = None
        group_plan_valid = None
        group_prefix_members = None
        has_cross_prefix_group = False
        decode_page_table = None
        decode_lengths = None
        decode_logical_positions = None
        pending_ring_slots = None
        compress_group_ring_locs = None
        cross_prefix_rope_positions = None
        extend_rope_matrix = None
        if (
            self.qsa_profile is None
            or self.qsa_profile.variant == QSA_VARIANT_COMPRESSED
        ):
            (
                write_locs,
                group_positions,
                group_sequence_ids,
                group_member_rows,
                group_plan_valid,
                group_prefix_members,
            ) = self._qsa_build_write_plan(
                forward_batch=forward_batch,
                speculative_paged=speculative_paged,
                token_slot_table=token_slot_table,
                sequence_lengths=sequence_lengths,
            )
            if group_member_rows is not None:
                prefix_lens_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                # Ordinary extend batches carry this scheduler-maintained host
                # list. If a custom caller omits it, preserve correctness by
                # taking the rare cross-prefix path conservatively; do not
                # inspect the device plan with .item() and serialize prefill.
                has_cross_prefix_group = prefix_lens_cpu is None
                if prefix_lens_cpu is not None:
                    if (
                        isinstance(prefix_lens_cpu, torch.Tensor)
                        and prefix_lens_cpu.device.type != "cpu"
                    ):
                        has_cross_prefix_group = True
                    else:
                        has_cross_prefix_group = any(
                            int(length) % self.compress_ratio
                            for length in prefix_lens_cpu
                        )
            decode_like = speculative_paged or forward_batch.forward_mode.is_decode()
            if decode_like:
                decode_logical_positions = (
                    logical_positions.to(torch.int32)
                    if speculative_paged
                    else sequence_lengths - 1
                )
                ring_logical_positions = decode_logical_positions
            else:
                extend_positions = forward_batch.positions
                if extend_positions.ndim == 2:
                    extend_positions = extend_positions[0]
                ring_logical_positions = extend_positions.flatten()[
                    : token_to_batch_idx.numel()
                ]
            if not self.should_reuse_mtp_sparse_indices(forward_batch):
                if decode_like:
                    pool = self.token_to_kv_pool
                    decode_page_table, decode_lengths = compressed_decode_view(
                        compressed_page_size=pool.qsa_compressed_page_size,
                        compress_ratio=pool.qsa_compress_ratio,
                        sequence_lengths=sequence_lengths,
                        token_slot_table=token_slot_table,
                    )
                pending_ring_slots = build_pending_ring_slots(
                    token_to_batch_idx=token_to_batch_idx,
                    req_pool_indices=row_req_pool_indices,
                    sequence_lengths=sequence_lengths,
                    logical_positions=ring_logical_positions,
                    compress_ratio=self.compress_ratio,
                    is_extend=group_member_rows is not None,
                    num_groups=self._pending_ring_groups,
                )
                if write_locs.numel():
                    if group_member_rows is not None:
                        if has_cross_prefix_group:
                            compress_group_ring_locs = build_group_ring_slots(
                                req_pool_indices=row_req_pool_indices,
                                group_end_positions=group_positions.long(),
                                sequence_ids=group_sequence_ids.long(),
                                compress_ratio=self.compress_ratio,
                                num_groups=self._pending_ring_groups,
                            )
                            # RoPE coordinates are shared across QSA layers,
                            # while pending keys are per layer. Snapshot the
                            # old group-start coordinates before layer 0 can
                            # publish this chunk's tail into the shared ring.
                            cross_prefix_rope_positions = self.token_to_kv_pool.qsa_rope_position_buffer.index_select(
                                0, compress_group_ring_locs[:, 0].long()
                            )
                        rope_source = (
                            forward_batch.mrope_positions
                            if forward_batch.mrope_positions is not None
                            else forward_batch.positions
                        )
                        extend_rope_matrix = build_rope_position_matrix(
                            rope_source, token_to_batch_idx.numel()
                        )
                    else:
                        compress_group_ring_locs = build_group_ring_slots(
                            req_pool_indices=row_req_pool_indices,
                            group_end_positions=group_positions.long(),
                            sequence_ids=group_sequence_ids.long(),
                            compress_ratio=self.compress_ratio,
                            num_groups=self._pending_ring_groups,
                        )
        prefill_compressed_cu_seqlens = None
        prefill_row_starts = None
        prefill_row_ends = None
        prefill_compressed_scratch = None
        prefill_all_visible = False
        prefill_all_visible_scratch = None
        if (
            (
                self.qsa_profile is None
                or self.qsa_profile.variant == QSA_VARIANT_COMPRESSED
            )
            and not speculative_paged
            and not forward_batch.forward_mode.is_decode()
        ):
            num_sequences = int(sequence_lengths.numel())
            if seq_lens_cpu is None or len(seq_lens_cpu) < num_sequences:
                raise ValueError(
                    "QSA prefill pack requires the scheduler's CPU sequence lengths"
                )
            pool = self.token_to_kv_pool
            prefill_all_visible = self._can_use_qsa_prefill_all_visible(
                max_length,
                num_sequences,
                pool.qsa_token_topk,
            )
            if prefill_all_visible:
                prefill_all_visible_scratch = self._get_qsa_prefill_indices_scratch(
                    token_to_batch_idx.numel(),
                    pool.qsa_token_topk + self.compress_ratio - 1,
                    sequence_lengths.device,
                )
            else:
                packed_blocks = sum(
                    int(seq_lens_cpu[i]) // self.compress_ratio
                    for i in range(num_sequences)
                )
                query_positions = forward_batch.positions.flatten()[
                    : token_to_batch_idx.numel()
                ]
                (
                    prefill_row_starts,
                    prefill_row_ends,
                    prefill_compressed_cu_seqlens,
                ) = build_qsa_row_ranges(
                    sequence_lengths,
                    query_positions,
                    token_to_batch_idx,
                    self.compress_ratio,
                )
                prefill_compressed_scratch = self._get_qsa_prefill_compressed_scratch(
                    packed_blocks,
                    pool.qsa_index_kv_heads,
                    pool.qsa_index_head_dim,
                    pool.qsa_compressed_flat.dtype,
                    pool.qsa_compressed_flat.device,
                )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=forward_batch.out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
            req_pool_indices=row_req_pool_indices,
            write_locs=write_locs,
            compress_group_positions=group_positions,
            compress_sequence_ids=group_sequence_ids,
            compress_member_rows=group_member_rows,
            compress_plan_valid=group_plan_valid,
            compress_prefix_members=group_prefix_members,
            has_cross_prefix_group=has_cross_prefix_group,
            decode_page_table=decode_page_table,
            decode_lengths=decode_lengths,
            decode_logical_positions=decode_logical_positions,
            pending_ring_slots=pending_ring_slots,
            compress_group_ring_locs=compress_group_ring_locs,
            cross_prefix_rope_positions=cross_prefix_rope_positions,
            extend_rope_matrix=extend_rope_matrix,
            prefill_compressed_cu_seqlens=prefill_compressed_cu_seqlens,
            prefill_row_starts=prefill_row_starts,
            prefill_row_ends=prefill_row_ends,
            prefill_compressed_scratch=prefill_compressed_scratch,
            prefill_all_visible=prefill_all_visible,
            prefill_all_visible_scratch=prefill_all_visible_scratch,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=row_req_pool_indices,
        )

    def init_forward_metadata(self, forward_batch):
        if forward_batch.forward_mode.is_idle():
            self.forward_metadata = None
            return
        self.forward_metadata = self._metadata_from_forward_batch(forward_batch)

    def init_forward_metadata_out_graph(
        self,
        forward_batch,
        in_capture: bool = False,
    ):
        if in_capture:
            num_tokens = (
                forward_batch.input_ids.shape[0]
                if self._is_speculative_paged_mode(forward_batch.forward_mode)
                else forward_batch.batch_size
            )
            self._capture_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                num_tokens=num_tokens,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
            )
        else:
            num_padding = getattr(forward_batch, "num_padding", None)
            self._replay_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                num_padding=num_padding if num_padding is not None else 0,
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        if self.device is None:
            raise RuntimeError(
                "QSA backend requires a ModelRunner to initialize CUDA graph state"
            )
        self._cuda_graph_max_tokens = max_num_tokens
        # Size the captured page table to the physical req_to_token row, not the
        # configured context: a speculative step can read past the logical
        # context up to the row's real width, and both page-table writers clamp
        # against the row's full-page-strided starts (ceiling of the row width),
        # so a table built from the narrower configured context would silently
        # drop the trailing pages. self.max_context_len stays the logical
        # configured value for the rest of the backend. Falls back to it when no
        # pool table is present.
        req_to_token = getattr(
            self.req_to_token_pool, "req_to_token", self.req_to_token
        )
        row_width_tokens = (
            req_to_token.shape[1] if req_to_token is not None else self.max_context_len
        )
        max_blocks = math.ceil(row_width_tokens / self.compress_ratio)
        max_pages = max(
            1,
            math.ceil(max_blocks / self.token_to_kv_pool.qsa_compressed_page_size),
        )
        self._graph_seq_lens = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_token_to_batch = torch.arange(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_cu_seqlens_q = torch.arange(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_valid_counts = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_cu_seqlens_k = torch.zeros(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_write_locs = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_compressed_page_table = torch.zeros(
            (max_num_tokens, max_pages), dtype=torch.int32, device=self.device
        )
        self._graph_compressed_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_prefix_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_dummy_token_slot_table = torch.zeros(
            (max_num_tokens, 1), dtype=torch.int32, device=self.device
        )
        self._graph_dummy_out_cache_loc = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_row_req_pool_indices = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_logical_positions = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_state_slots = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_ring_group_locs = torch.zeros(
            (max_num_tokens, self.compress_ratio),
            dtype=torch.int32,
            device=self.device,
        )
        # Staging for draft-extend per-request extend lengths when the
        # caller cannot hand over a GPU tensor (pinned + device pair).
        # Ping-pong the pinned half: a later replay may overwrite the
        # pinned buffer while the previous async HtoD is still queued.
        self._graph_extend_lens = torch.zeros(
            max_bs, dtype=torch.int32, device=self.device
        )
        self._graph_extend_lens_pin = [
            torch.zeros(max_bs, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._extend_lens_pin_idx = 0
        # Provision the sparse-decode scratch now rather than on the first
        # forward: init_cuda_graph_state runs outside CUDA-graph capture, so the
        # workspace is an ordinary eager allocation whose address every width's
        # graphs can bake, and no capture's private memory pool decides how long
        # the shared scratch lives. Only the shared allocation is taken early (it
        # replaces one the first forward would have made anyway); the private
        # fallback keeps today's lazy timing, and so does a platform whose
        # sparse-decode dispatch is not trtllm -- that launch never needs one.
        if (
            self.device is not None
            and getattr(self, "_trtllm_scratch_shareable", False)
            and _resolve_trtllm_sparse_decode() is not None
        ):
            self._ensure_trtllm_workspace(self.device)

    def _ensure_trtllm_workspace(self, device: torch.device) -> torch.Tensor:
        """The zeroed trtllm-gen/XQA scratch this backend hands to a launch.

        Materialised once per backend and, for a stream-ordered execution
        domain, once per device for the whole process (every width's
        target-verify, draft-extend and draft-step backends address the same
        storage). Read defensively: a ``__new__``-style harness backend has no
        eligibility flag and keeps the pre-sharing private workspace.
        """
        workspace = getattr(self, "_trtllm_workspace", None)
        if workspace is None:
            workspace = _acquire_trtllm_workspace(
                getattr(self, "_trtllm_scratch_shareable", False), device
            )
            self._trtllm_workspace = workspace
        return workspace

    def _require_compressed_cuda_graph_support(self) -> None:
        if (
            self.qsa_profile is not None
            and self.qsa_profile.variant != QSA_VARIANT_COMPRESSED
        ):
            raise NotImplementedError(
                "QSA tokenwise CUDA-graph execution requires graph-stable "
                "indexer metadata, which is not available in this tree yet; "
                "run tokenwise QSA with --disable-cuda-graph"
            )

    def _capture_cuda_graph_metadata(
        self,
        *,
        bs,
        num_tokens,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
    ) -> None:
        self._require_compressed_cuda_graph_support()
        # The chain-speculation guard reads the ring's group count off the
        # pool, so resolve the pool before the guard runs.
        if self.token_to_kv_pool is None:
            self.token_to_kv_pool = getattr(self.runner, "token_to_kv_pool", None)
        self._require_chain_speculation(forward_mode, spec_info)
        if self.req_to_token is None:
            req_pool = getattr(self.runner, "req_to_token_pool", None)
            self.req_to_token = getattr(req_pool, "req_to_token", None)
            self.req_to_token_pool = req_pool
        if self._graph_seq_lens is None or self.token_to_kv_pool is None:
            raise RuntimeError("QSA CUDA graph state is not initialized")
        pool = self.token_to_kv_pool
        speculative_paged = self._is_speculative_paged_mode(forward_mode)
        metadata_rows = num_tokens if speculative_paged else bs
        if speculative_paged:
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    num_tokens,
                    req_pool_indices,
                    seq_lens[:bs].detach().cpu(),
                    forward_mode,
                    spec_info,
                    num_padding=bs,
                )
            )
            self._graph_prefix_lengths[:metadata_rows].copy_(
                row_prefix_lengths.to(device=self.device)
            )
            self._graph_seq_lens[:metadata_rows].copy_(
                row_lengths.to(device=self.device)
            )
            self._graph_row_req_pool_indices[:metadata_rows].copy_(
                row_req_pool_indices.to(torch.int32)
            )
        else:
            self._graph_seq_lens[:bs].copy_(seq_lens[:bs].to(torch.int32))
            self._graph_row_req_pool_indices[:bs].copy_(
                req_pool_indices[:bs].to(torch.int32)
            )
            self._graph_prefix_lengths[:bs].copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            out_cache_loc=self._graph_dummy_out_cache_loc[:metadata_rows],
            token_to_kv_pool=pool,
            compress_ratio=pool.qsa_compress_ratio,
            block_topk=pool.qsa_block_topk,
            req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            graph_write_locs=self._graph_write_locs[:metadata_rows],
            graph_compressed_page_table=self._graph_compressed_page_table[
                :metadata_rows
            ],
            graph_compressed_lengths=self._graph_compressed_lengths[:metadata_rows],
            graph_prefix_lengths=self._graph_prefix_lengths[:metadata_rows],
            decode_logical_positions=self._graph_logical_positions[:metadata_rows],
            pending_ring_slots=self._graph_state_slots[:metadata_rows],
            graph_ring_group_locs=self._graph_ring_group_locs[:metadata_rows],
        )
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            fa2_valid_counts=self._graph_fa2_valid_counts[:metadata_rows],
            fa2_cu_seqlens_k=self._graph_fa2_cu_seqlens_k[: metadata_rows + 1],
            fa2_cu_seqlens_q=self._graph_cu_seqlens_q[: metadata_rows + 1],
        )
        self._cuda_graph_metadata[(forward_mode, bs)] = metadata
        self.forward_metadata = metadata

    def _replay_cuda_graph_metadata(
        self,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        self._require_chain_speculation(forward_mode, spec_info)
        metadata = self._cuda_graph_metadata[(forward_mode, bs)]
        # Compressed addressing is arithmetic over req_to_token; pure reads below.
        if self._can_replay_with_gpu_kernels(metadata, seq_lens):
            self._replay_cuda_graph_metadata_gpu(
                metadata,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                seq_lens_cpu=seq_lens_cpu,
                num_padding=num_padding,
            )
            self.forward_metadata = metadata
            return
        if seq_lens_cpu is None:
            # Host-fallback staging only (non-CUDA pools): an explicit
            # slow-path readback, never the serving path.
            seq_lens_cpu = seq_lens[:bs].cpu()
        if self._is_speculative_paged_mode(forward_mode):
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    metadata.sequence_lengths.numel(),
                    req_pool_indices,
                    seq_lens_cpu,
                    forward_mode,
                    spec_info,
                    num_padding=num_padding or 0,
                )
            )
            metadata.sequence_lengths.copy_(row_lengths.to(device=self.device))
            metadata.row_req_pool_indices.copy_(row_req_pool_indices.to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                row_prefix_lengths.to(device=self.device)
            )
        else:
            metadata.sequence_lengths.copy_(seq_lens[:bs].to(torch.int32))
            metadata.row_req_pool_indices.copy_(req_pool_indices[:bs].to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        self._update_qsa_cuda_graph_metadata(
            metadata.indexer_metadata, metadata.row_req_pool_indices
        )
        self.forward_metadata = metadata

    def _can_replay_with_gpu_kernels(self, metadata, seq_lens) -> bool:
        if self.req_to_token is None:
            return False
        from sglang.srt.layers.attention.qsa.graph_metadata import (
            supports_graph_metadata_kernels,
        )

        return seq_lens.is_cuda and supports_graph_metadata_kernels(
            metadata.indexer_metadata.token_to_kv_pool, seq_lens.device
        )

    def _stage_extend_lens(self, spec_info, bs: int, num_tokens: int):
        """GPU per-request extend lengths for draft-extend replays.

        Prefer the runner-provided device tensor; otherwise stage the CPU
        mirror through ping-ponged pinned buffers with an async HtoD copy
        (alternating halves keeps a later overwrite from racing the
        previous buffer's queued HtoD).
        """

        extend_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_lens is not None and extend_lens.numel() >= bs:
            return extend_lens[:bs]
        pin = self._graph_extend_lens_pin[self._extend_lens_pin_idx]
        self._extend_lens_pin_idx = 1 - self._extend_lens_pin_idx
        values = getattr(spec_info, "extend_seq_lens_cpu", None)
        if values is None:
            # Mirrors the legacy fallback: an even per-request share of the
            # captured token capacity.
            pin[:bs].fill_(num_tokens // max(bs, 1))
        elif isinstance(values, torch.Tensor):
            pin[:bs].copy_(values[:bs].to(torch.int32))
        else:
            pin[:bs].copy_(torch.tensor(values[:bs], dtype=torch.int32))
        staged = self._graph_extend_lens
        staged[:bs].copy_(pin[:bs], non_blocking=True)
        return staged[:bs]

    def _replay_cuda_graph_metadata_gpu(
        self,
        metadata,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        """Sync-free graph replay metadata refresh (CUDA pools only).

        Compressed slots are arithmetic over req_to_token; the recorded kernels
        then rebuild every per-row graph buffer on-GPU from lengths plus
        the sidecar — no allocation, no reserve, no copy-on-write.
        """

        from sglang.srt.layers.attention.qsa.graph_metadata import (
            launch_graph_metadata,
        )

        indexer = metadata.indexer_metadata
        pool = indexer.token_to_kv_pool
        speculative = self._is_speculative_paged_mode(forward_mode)
        num_rows = metadata.sequence_lengths.numel() if speculative else bs
        num_padding = max(0, min(int(num_padding or 0), bs))
        if bs <= 0 or num_rows <= 0:
            return

        if speculative:
            if forward_mode.is_target_verify():
                mode = 1
                extend_lens = None
                extend_len = int(spec_info.draft_token_num)
            else:
                mode = 2
                extend_len = 0
                extend_lens = self._stage_extend_lens(spec_info, bs, num_rows)
        else:
            mode = 0
            extend_lens = None
            extend_len = 0
        launch_graph_metadata(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            extend_lens=extend_lens,
            extend_len=extend_len,
            num_padding=num_padding,
            metadata=metadata,
            req_to_token=self.req_to_token,
            pool=pool,
        )

    def _update_qsa_cuda_graph_metadata(
        self, metadata: QSAIndexerMetadata, req_pool_indices: torch.Tensor
    ) -> None:
        """Legacy host-side replay refresh (non-kernel pools/devices).

        Every graph buffer is a pure arithmetic read of lengths plus the
        page-aligned req_to_token rows (compressed slot = raw slot // ratio).
        """
        if self.req_to_token is None:
            raise RuntimeError("QSA req_to_token table is not initialized")
        pool = metadata.token_to_kv_pool
        lengths = metadata.sequence_lengths.long()
        req_indices = req_pool_indices.long()
        ratio = metadata.compress_ratio
        full_page = pool.qsa_compressed_page_size * ratio

        current_positions = (lengths - 1).clamp_min(0)
        compressed_lengths = torch.div(lengths, ratio, rounding_mode="floor")
        metadata.graph_compressed_lengths.copy_(compressed_lengths.to(torch.int32))

        # Boundary rows write their group's slot (last raw slot // ratio);
        # every other row keeps the inert reserved slot 0.
        boundary = (lengths % ratio == 0) & (lengths > 0)
        last_locs = self.req_to_token[req_indices, current_positions].long()
        write_locs = torch.where(
            boundary,
            last_locs // ratio,
            torch.zeros_like(lengths),
        )
        metadata.graph_write_locs.copy_(write_locs.to(torch.int32))

        metadata.decode_logical_positions.copy_(current_positions.to(torch.int32))
        metadata.pending_ring_slots.copy_(
            build_pending_ring_slots(
                token_to_batch_idx=metadata.token_to_batch_idx,
                req_pool_indices=req_pool_indices,
                sequence_lengths=metadata.sequence_lengths,
                logical_positions=current_positions,
                compress_ratio=ratio,
                is_extend=False,
                num_groups=pending_ring_groups(pool),
            )
        )
        metadata.graph_ring_group_locs.copy_(
            build_group_ring_slots(
                req_pool_indices=req_pool_indices,
                group_end_positions=current_positions,
                sequence_ids=metadata.token_to_batch_idx.long(),
                compress_ratio=ratio,
                num_groups=pending_ring_groups(pool),
            ).to(torch.int32)
        )

        # Page-table entries are full-KV page ids from the token-slot rows.
        page_table = metadata.graph_compressed_page_table
        max_pages = page_table.shape[1]
        # Count page starts inside the allocated row with a ceiling so the last
        # in-row start in a trailing partial page is written (matches the graph
        # kernel's row_width_pages); the [: num_pages*full_page : full_page] read
        # clamps at the row width, so the tail past it is never touched.
        row_width = self.req_to_token.shape[1]
        row_width_pages = -(-row_width // full_page)
        num_pages = min(max_pages, row_width_pages)
        table = (
            self.req_to_token[req_indices, : num_pages * full_page : full_page].long()
            // full_page
        ).clamp_min(0)
        page_table[:, :num_pages].copy_(table.to(torch.int32))

    def get_indexer_metadata(self, layer_id: int, forward_batch):
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata.indexer_metadata

    def set_mtp_shared_sparse_indices(self, state) -> None:
        self._mtp_shared_sparse_indices = state

    def should_reuse_mtp_sparse_indices(self, forward_batch) -> bool:
        """Draft decode steps reuse the draft-extend selection."""
        return (
            self._mtp_shared_sparse_indices is not None
            and forward_batch.forward_mode.is_decode()
        )

    def should_capture_mtp_sparse_indices(self, forward_batch) -> bool:
        """Both draft-extend flavors seed the next decode loop: the post-verify
        DRAFT_EXTEND_V2 batch and the post-prefill draft extend (plain EXTEND
        on the draft runner).  DP MAX_LEN mode rewrites (idle ranks fabricate
        an EXTEND with no requests) are excluded via _original_forward_mode."""
        if self._mtp_shared_sparse_indices is None:
            return False
        if forward_batch._original_forward_mode is not None:
            return False
        mode = forward_batch.forward_mode
        return mode.is_draft_extend_v2() or mode.is_extend_without_speculative()

    def capture_mtp_sparse_indices(
        self, topk_indices: torch.Tensor, forward_batch, layer_id: int, metadata=None
    ) -> None:
        """Store each request's final accepted row as the iteration seed."""
        if topk_indices.shape[0] == 0:
            return
        if metadata is None:
            metadata = self.get_indexer_metadata(layer_id, forward_batch)
        if metadata.is_cuda_graph or forward_batch.forward_mode.is_draft_extend_v2():
            self._capture_mtp_sparse_indices_from_extend_lens(
                topk_indices, forward_batch, metadata, layer_id
            )
            return
        if metadata.req_pool_indices is None or metadata.req_pool_indices.numel() == 0:
            return
        state = self._mtp_shared_sparse_indices
        num_rows = topk_indices.shape[0]
        row_to_req = metadata.get_token_to_batch_idx()[:num_rows].long()
        # Each request's last row by scatter-max: nonzero() would read its size
        # back (a stream sync); requests with no rows write the trash row.
        # The eager post-prefill row map is the contiguous batch-major one
        # from _extend_token_to_batch_idx / decode arange, so row_to_req
        # indexes req_pool_indices directly; the graph and DRAFT_EXTEND_V2
        # layouts take the extend-length path above, which already avoids
        # the sync.
        last_row = torch.full_like(metadata.req_pool_indices, -1, dtype=torch.long)
        rows = torch.arange(row_to_req.numel(), device=row_to_req.device)
        last_row.scatter_reduce_(0, row_to_req, rows, "amax")
        anchor_rows = last_row.clamp(min=0)
        req_rows = torch.where(
            last_row >= 0, metadata.req_pool_indices.long(), state.trash_row
        )
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(
            topk_indices.index_select(0, anchor_rows), req_rows, captured_lens, layer_id
        )

    @staticmethod
    def _capture_extend_seq_lens(forward_batch) -> torch.Tensor:
        """GPU extend lengths for speculative capture/layout, in the same
        resolution order as the mode-2 in-graph layout kernels so both read
        the SAME replay-refreshed buffer."""
        spec_info = getattr(forward_batch, "spec_info", None)
        extend_seq_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_seq_lens is None:
            extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is None:
            raise RuntimeError(
                "QSA draft-extend capture requires GPU extend lengths "
                "(spec_info.extend_seq_lens_tensor or "
                "forward_batch.extend_seq_lens)"
            )
        return extend_seq_lens

    def _capture_mtp_sparse_indices_from_extend_lens(
        self, topk_indices, forward_batch, metadata, layer_id: int
    ) -> None:
        """Anchor capture from per-request extend lengths (graph and eager).

        DRAFT_EXTEND_V2 rows are packed request-major in uniform
        num_window_tokens blocks ([front rows][draft-window rows], padding at
        the batch tail), so each request's last ACCEPTED row -- the
        target-aligned seed, mirroring select_index -- sits at
        block_end - (window - front - num_accept).  Requests without a real
        row (zero extend length, or the reserved req-pool slot 0 that graph
        bucket padding points at) are routed to the trash row.  Every op has
        a static shape and reads replay-refreshed buffers
        (extend_seq_lens, num_accept_tokens, req_pool_indices), so the same
        code records into the draft-extend graph.
        """

        state = self._mtp_shared_sparse_indices
        bs = int(forward_batch.batch_size)
        if bs == 0 or forward_batch.req_pool_indices.numel() < bs:
            return
        request_extend_lens = self._capture_extend_seq_lens(forward_batch)[:bs].long()
        block_ends = request_extend_lens.cumsum(0) - 1
        spec_info = forward_batch.spec_info
        num_accept_tokens = getattr(spec_info, "num_accept_tokens", None)
        if num_accept_tokens is not None and num_accept_tokens.numel() >= bs:
            # EagleDraftExtendInput carries per-request accept counts; the
            # prefill-side EXTEND spec type does not, and its rows already
            # end at the seed row (block_ends).
            front_tokens = int(spec_info.num_front_tokens)
            anchor_rows = block_ends - (
                request_extend_lens - front_tokens - num_accept_tokens[:bs].long()
            )
        else:
            anchor_rows = block_ends
        anchor_rows = anchor_rows.clamp(min=0, max=topk_indices.shape[0] - 1)
        req_pool_rows = forward_batch.req_pool_indices[:bs].long()
        req_rows = torch.where(
            (request_extend_lens > 0) & (req_pool_rows > 0),
            req_pool_rows,
            state.trash_row,
        )
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(
            topk_indices.index_select(0, anchor_rows),
            req_rows,
            captured_lens,
            layer_id,
        )

    def lookup_mtp_sparse_indices(self, forward_batch, layer_id: int) -> torch.Tensor:
        metadata = self.get_indexer_metadata(layer_id, forward_batch)
        logical_positions = metadata.decode_logical_positions
        if logical_positions is None:
            logical_positions = metadata.get_seqlens_expanded() - 1
        return self._mtp_shared_sparse_indices.lookup(
            forward_batch.req_pool_indices,
            logical_positions,
            layer_id,
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def _resolve_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata

    @staticmethod
    def _logical_to_physical(
        logical_indices: torch.Tensor, metadata: QwenSparseAttnMetadata
    ) -> torch.Tensor:
        sequence_ids = metadata.token_to_batch_idx.long()
        if sequence_ids.numel() != logical_indices.shape[0]:
            raise ValueError("QSA top-k rows do not match query rows")
        row_lengths = metadata.sequence_lengths.to(torch.int32).index_select(
            0, sequence_ids
        )
        valid = (logical_indices >= 0) & (logical_indices < row_lengths.unsqueeze(1))
        safe = logical_indices.clamp(
            min=0, max=metadata.token_slot_table.shape[1] - 1
        ).long()
        slots = metadata.token_slot_table[sequence_ids[:, None], safe]
        return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        if save_kv_cache:
            self._set_kv_buffer(layer, forward_batch.out_cache_loc, k, v)
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = q.shape[0]
        num_valid_rows = topk_indices.shape[0]
        if num_valid_rows > num_output_rows:
            raise ValueError(
                "QSA top-k rows exceed query rows: "
                f"topk={num_valid_rows}, query={num_output_rows}"
            )
        # DP attention may pad physical token rows beyond the semantic query
        # rows the indexer produced.  Only valid rows may reach the paged or
        # compiled kernels; outputs are zero-restored to the query row count.
        q = q[:num_valid_rows]
        if self._is_speculative_paged_mode(forward_batch.forward_mode):
            output = self._forward_paged_attention(
                q, layer, forward_batch, topk_indices
            )
            return self._pad_extend_output(output, num_output_rows)
        if not q.is_cuda:
            if self._nvfp4_write_scales(layer) is not None:
                raise NotImplementedError("QSA NVFP4 KV has no CPU path")
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)
            pool = self.token_to_kv_pool
            output = qsa_sparse_attention(
                q,
                pool.get_key_buffer(layer.layer_id),
                pool.get_value_buffer(layer.layer_id),
                slots,
                layer.scaling,
            )
            return self._pad_extend_output(output, num_output_rows)

        topk_indices = topk_indices.to(torch.int32).contiguous()
        extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
        sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
        prefix_lens = [
            sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))
        ]
        cu_seqlens_q = F.pad(
            forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),
            (1, 0),
        ).contiguous()
        if not any(prefix_lens):
            output = sparse_gqa_fwd_interface_triton(
                q.contiguous(),
                k[:num_valid_rows].contiguous(),
                v[:num_valid_rows].contiguous(),
                max(sequence_lens, default=1),
                topk_indices,
                cu_seqlens_q,
                layer.scaling,
            )
            return self._pad_extend_output(output, num_output_rows)

        # Everything below can read cache rows, so the reload wait is registered
        # once here, before the packed view and before any FP8 getter.
        pool = self.token_to_kv_pool
        diagnostics = getattr(self, "qsa_stall_diagnostics", None)
        if diagnostics is not None:
            diagnostics.mark_before_kv_getters(layer.layer_id, pool)
        nvfp4 = self._nvfp4_view(layer)
        if (
            nvfp4 is not None
            and getattr(self, "_native_fp4", "") in ("prefill", "all")
            and save_kv_cache
            and sum(extend_lens) == num_valid_rows
            and len(extend_lens) == len(forward_batch.req_pool_indices)
        ):
            from sglang.srt.layers.attention.qsa.native_fp4 import native_attention

            if diagnostics is not None:
                diagnostics.set_phase(layer.layer_id, "before_sparse_attention")
            output = native_attention(
                q,
                nvfp4,
                topk_indices,
                self.req_to_token_pool.req_to_token,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                layer.scaling,
                cu_seqlens_q,
            )
            if output is not None:
                if diagnostics is not None:
                    diagnostics.set_phase(layer.layer_id, "sparse_attention_enqueued")
                return self._pad_extend_output(output, num_output_rows)
        if nvfp4 is None:
            # A packed FP4 pool has no FP8 K/V buffer to read in place from, so
            # the direct-read selector is decided before the buffers are opened.
            k_buffer = pool.get_key_buffer(layer.layer_id)
            v_buffer = pool.get_value_buffer(layer.layer_id)
            # After the cache write, every selected token (including this chunk)
            # can be read in place. Keep the packed path for other layouts.
            if (
                save_kv_cache
                and k_buffer.dtype == v_buffer.dtype == torch.float8_e4m3fn
                and topk_indices.ndim == 2
                and num_valid_rows > 0
                and sum(extend_lens) == num_valid_rows
                and len(extend_lens) == len(forward_batch.req_pool_indices)
                and self.req_to_token_pool.req_to_token.stride(1) == 1
                # Resolving a full top-k matrix costs more than packing short contexts.
                and sum(sequence_lens) * k_buffer.shape[1] * k_buffer.shape[2]
                > topk_indices.numel() * 4
            ):
                if diagnostics is not None:
                    diagnostics.set_phase(layer.layer_id, "before_sparse_attention")
                output = sparse_gqa_paged_prefill_triton(
                    q.contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices.contiguous(),
                    topk_indices,
                    cu_seqlens_q,
                    forward_batch.seq_lens.contiguous(),
                    layer.scaling,
                    max_q=max(extend_lens),
                )
                if diagnostics is not None:
                    diagnostics.set_phase(layer.layer_id, "sparse_attention_enqueued")
                return self._pad_extend_output(output, num_output_rows)
        if diagnostics is not None:
            diagnostics.set_phase(layer.layer_id, "before_req_indices_to_list")
        req_to_token = self.req_to_token_pool.req_to_token
        req_indices = forward_batch.req_pool_indices.tolist()
        if diagnostics is not None:
            diagnostics.set_phase(layer.layer_id, "after_req_indices_to_list")
        # Join the gather INDICES, not the gathered K/V.  An index row is 8 B
        # per token; a K (or V) row is tp_kv_head_num * head_dim bytes.  Gathering
        # per request and then torch.cat-ing the results materialised a SECOND
        # full-context copy of each of K and V purely to concatenate it, so this
        # path peaked at 4x the packed size instead of 2x.  One index_select over
        # the joined index produces the same packed tensor directly, and the
        # length-1 case -- every request under --max-running-requests 1 -- stops
        # paying the cat copy torch.cat allocates even for a one-element list.
        gather_index = [
            req_to_token[req_indices[i], : sequence_lens[i]].long()
            for i in range(len(sequence_lens))
        ]
        gather_index = (
            gather_index[0] if len(gather_index) == 1 else torch.cat(gather_index)
        )
        sequence_lens_tensor = torch.tensor(
            sequence_lens, dtype=torch.int32, device=q.device
        )
        cu_seqlens_k = F.pad(sequence_lens_tensor.cumsum(0), (1, 0)).contiguous()
        # The gather is part of the attention wait, not of the index conversion:
        # a stalled reload here has to read as the attention phase, the way it did
        # before the packed paths existed.
        if diagnostics is not None:
            diagnostics.set_phase(layer.layer_id, "before_sparse_attention")
        if nvfp4 is None:
            packed_k = k_buffer.index_select(0, gather_index)
            packed_v = v_buffer.index_select(0, gather_index)
        else:
            # Same packed full-context tensor the kernel consumes for FP8 caches,
            # dequantized during the gather (no per-pool workspace).
            k_fp4, v_fp4, k_sf, v_sf, k_g, v_g = nvfp4
            packed_k = nvfp4_gather_dequant(
                k_fp4, k_sf, k_g, gather_index, self._nvfp4_scratch_dtype
            )
            packed_v = nvfp4_gather_dequant(
                v_fp4, v_sf, v_g, gather_index, self._nvfp4_scratch_dtype
            )
        output = sparse_gqa_fwd_interface_triton_ck(
            q.contiguous(),
            packed_k,
            packed_v,
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            layer.scaling,
        )
        if diagnostics is not None:
            diagnostics.set_phase(layer.layer_id, "sparse_attention_enqueued")
        return self._pad_extend_output(output, num_output_rows)

    @staticmethod
    def _pad_extend_output(output: torch.Tensor, num_rows: int) -> torch.Tensor:
        output = output.reshape(output.shape[0], -1)
        if output.shape[0] == num_rows:
            return output
        if output.shape[0] > num_rows:
            raise ValueError(
                "QSA attention output rows exceed padded query rows: "
                f"output={output.shape[0]}, query={num_rows}"
            )
        padded = output.new_zeros((num_rows, output.shape[1]))
        padded[: output.shape[0]].copy_(output)
        return padded

    def _get_fa2_scratch(
        self,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        in_graph: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (num_kv_heads, head_dim, dtype, device)
        buffers = self._fa2_scratch.get(key)
        if buffers is None or buffers[0].shape[0] < capacity:
            shape = (capacity, num_kv_heads, head_dim)
            # Zeroed once: a row is packed only up to its last visible page, so
            # bytes past it are never written and must not be NaN garbage.
            buffers = (
                torch.zeros(shape, dtype=dtype, device=device),
                torch.zeros(shape, dtype=dtype, device=device),
            )
            self._fa2_scratch[key] = buffers
        if in_graph:
            # Retain the pair a graph is capturing so a later eager growth that
            # replaces the live scratch does not free the memory the graph baked
            # an address into. Keyed by packed-K data_ptr (unique per live pair).
            self._fa2_graph_scratch[buffers[0].data_ptr()] = buffers
        return buffers[0][:capacity], buffers[1][:capacity]

    def _get_qsa_prefill_compressed_scratch(
        self,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        # QSA layers consume the packed keys before the next layer overwrites
        # them on the model stream. This is scratch, not persisted cache state;
        # keep one high-water allocation per layout, not one per layer/forward.
        key = (num_kv_heads, head_dim, dtype, device)
        buffer = self._qsa_prefill_compressed_scratch.get(key)
        if buffer is None or buffer.shape[0] < capacity:
            buffer = torch.empty(
                (capacity, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            )
            self._qsa_prefill_compressed_scratch[key] = buffer
        return buffer[:capacity]

    def _get_qsa_prefill_indices_scratch(
        self,
        capacity: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        key = (width, device)
        buffer = self._qsa_prefill_indices_scratch.get(key)
        if buffer is None or buffer.shape[0] < capacity:
            buffer = torch.empty(
                (capacity, width),
                dtype=torch.int32,
                device=device,
            )
            self._qsa_prefill_indices_scratch[key] = buffer
        return buffer[:capacity]

    def _get_trtllm_sparse_tables(self, batch, pages_per_row, page, device):
        key = (batch, pages_per_row, device)
        cached = self._trtllm_sparse_tables.get(key)
        if cached is None:
            stride = pages_per_row * page
            cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * stride
            block_tables = (
                torch.arange(batch, dtype=torch.int32, device=device)[:, None]
                * pages_per_row
                + torch.arange(pages_per_row, dtype=torch.int32, device=device)[None, :]
            ).contiguous()
            cached = (cu, block_tables)
            self._trtllm_sparse_tables[key] = cached
        return cached

    def _forward_trtllm_sparse(
        self,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
        trtllm_decode,
        nvfp4=None,
    ) -> torch.Tensor:
        """Selected KV packs into page-aligned row strides so a static
        arange block table can drive FlashInfer's paged decode API;
        per-row valid counts double as its seq_lens, so the varlen
        fallback's cu_seqlens prefix sum is not needed. A qualified
        fixed-W4 target verify leaves here for the direct-slot XQA
        instead, before any of that prep runs."""
        batch, topk = topk_indices.shape
        page = _TRTLLM_SPARSE_PAGE_SIZE
        pages_per_row = (topk + page - 1) // page
        stride = pages_per_row * page
        device = q.device
        sequence_lens = metadata.sequence_lengths
        slot_xqa = _penny_direct_slot_xqa()
        if slot_xqa is not None and _penny_direct_slot_qualified(
            slot_xqa, forward_batch, metadata, q, k_buffer, v_buffer, topk_indices
        ):
            return self._forward_direct_slot_xqa(
                slot_xqa,
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
            )
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            if valid_counts is None:
                raise RuntimeError("QSA CUDA graph metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
        qwen_sparse_valid_counts_triton(
            sequence_lens, topk_indices, valid_counts, batch, topk
        )
        cu_strided, block_tables = self._get_trtllm_sparse_tables(
            batch, pages_per_row, page, device
        )
        capacity_rows = self._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
        if nvfp4 is None:
            num_kv_heads, head_dim = k_buffer.shape[1], k_buffer.shape[2]
            scratch_dtype = k_buffer.dtype
        else:
            num_kv_heads, head_dim = nvfp4[0].shape[1], nvfp4[0].shape[2] * 2
            scratch_dtype = self._nvfp4_scratch_dtype
        packed_k, packed_v = self._get_fa2_scratch(
            max(capacity_rows, batch) * stride,
            num_kv_heads,
            head_dim,
            scratch_dtype,
            device,
            in_graph=metadata.is_cuda_graph,
        )
        row_req = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        )
        if nvfp4 is None:
            qwen_sparse_kv_extraction_compact_triton(
                k_buffer,
                v_buffer,
                self.req_to_token_pool.req_to_token,
                row_req,
                topk_indices,
                sequence_lens,
                cu_strided,
                packed_k,
                packed_v,
                batch,
                topk,
            )
        else:
            qwen_sparse_kv_extraction_compact_nvfp4_triton(
                *nvfp4,
                self.req_to_token_pool.req_to_token,
                row_req,
                topk_indices,
                sequence_lens,
                cu_strided,
                packed_k,
                packed_v,
                batch,
                topk,
            )
        kc = (
            packed_k[: batch * stride]
            .view(-1, page, num_kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        vc = (
            packed_v[: batch * stride]
            .view(-1, page, num_kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        output = trtllm_decode(
            query=q.contiguous(),
            kv_cache=(kc, vc),
            workspace_buffer=self._ensure_trtllm_workspace(device),
            block_tables=block_tables,
            seq_lens=valid_counts,
            max_seq_len=stride,
            bmm1_scale=layer.scaling,
            bmm2_scale=1.0,
        )
        return output.reshape(q.shape[0], -1)

    def _get_direct_slot_scratch(self, slot_xqa, rows: int, device, in_graph: bool):
        """This backend's direct-slot tables: int32 ``[rows, MAX_SEQ_LEN]`` slot
        rows plus the int32 ``[rows]`` valid counts the launch reads as seq_lens.

        The backing pair is kept at the high-water row count exactly like the
        packed-K scratch it replaces, and the pair handed back is a ``[:rows]``
        view of it: resolve and the launch want the current call's row count
        precisely, and a descending capture sequence (C6, then C5, then C4) must
        not reallocate or resize what the bigger graph baked. Both are written in
        full by the resolve pass before every launch (valid prefix, then -1
        padding to the row end), so they may start out empty.
        """
        key = (device, slot_xqa.MAX_SEQ_LEN)
        buffers = self._direct_slot_scratch.get(key)
        if buffers is None or buffers[0].shape[0] < rows:
            buffers = (
                torch.empty(
                    (rows, slot_xqa.MAX_SEQ_LEN),
                    dtype=torch.int32,
                    device=device,
                ),
                torch.empty(rows, dtype=torch.int32, device=device),
            )
            self._direct_slot_scratch[key] = buffers
        if in_graph:
            # Retain the backing pair this capture bakes so a later eager growth
            # that replaces the live pair cannot free the graph's addresses.
            self._direct_slot_graph_scratch[buffers[0].data_ptr()] = buffers
        return buffers[0][:rows], buffers[1][:rows]

    def _forward_direct_slot_xqa(
        self,
        slot_xqa,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Selected slots read straight out of the FP8 pool by the direct loaders.

        One resolve pass replaces the valid-count kernel and the compact gather,
        and the launch needs no packed K/V temporary -- neither to write nor to
        allocate. The workspace, its sharing rules and the output allocation are
        the paged-decode path's, unchanged: the kernel splits the first 8 MiB off
        as semaphores and takes the softmax scale as a query scale.
        """
        rows = int(q.shape[0])
        device = q.device
        # First, and before anything is allocated: an unbuilt module may not be
        # built here, and a refusal must not leave a capture-pool scratch behind.
        module = _penny_direct_slot_module(slot_xqa, device)
        logged = (rows, int(topk_indices.shape[1]), bool(metadata.is_cuda_graph))
        if logged not in self._direct_slot_logged:
            self._direct_slot_logged.add(logged)
            # Only reached on eager calls and during capture -- a replayed graph
            # runs no Python, so this cannot fire per decode step.
            logger.info(
                "QSA direct-slot XQA dispatched: rows=%d index_width=%d "
                "in_graph=%s (fixed-W4 target verify, FP8 E4M3, TP1)",
                logged[0],
                logged[1],
                logged[2],
            )
        slots, counts = self._get_direct_slot_scratch(
            slot_xqa, rows, device, metadata.is_cuda_graph
        )
        slot_xqa.resolve(
            self.req_to_token_pool.req_to_token,
            metadata.row_req_pool_indices,
            topk_indices,
            metadata.sequence_lengths,
            slots,
            counts,
            k_buffer.shape[0],
        )
        output = torch.empty_like(q)
        slot_xqa.run(
            module,
            q,
            k_buffer,
            v_buffer,
            slots,
            counts,
            output,
            self._ensure_trtllm_workspace(device),
            layer.scaling,
        )
        return output.reshape(q.shape[0], -1)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        if save_kv_cache:
            self._set_kv_buffer(layer, forward_batch.out_cache_loc, k, v)
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        return self._forward_paged_attention(q, layer, forward_batch, topk_indices)

    def _forward_paged_attention(
        self,
        q: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        pool = self.token_to_kv_pool
        nvfp4 = self._nvfp4_view(layer)
        if nvfp4 is None:
            k_buffer = pool.get_key_buffer(layer.layer_id)
            v_buffer = pool.get_value_buffer(layer.layer_id)
        else:
            k_buffer = v_buffer = None
        if not q.is_cuda:
            if nvfp4 is not None:
                raise NotImplementedError("QSA NVFP4 KV has no CPU path")
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)
            output = qsa_sparse_attention(q, k_buffer, v_buffer, slots, layer.scaling)
            return output.reshape(q.shape[0], -1)

        metadata = self._resolve_metadata(forward_batch)
        topk_indices = topk_indices.to(torch.int32).contiguous()
        if nvfp4 is not None and getattr(self, "_native_fp4", "") in ("decode", "all"):
            from sglang.srt.layers.attention.qsa.native_fp4 import native_attention

            output = native_attention(
                q,
                nvfp4,
                topk_indices,
                self.req_to_token_pool.req_to_token,
                (
                    metadata.row_req_pool_indices
                    if metadata.row_req_pool_indices is not None
                    else forward_batch.req_pool_indices
                ),
                metadata.sequence_lengths,
                layer.scaling,
            )
            if output is not None:
                return output.flatten(1)
        trtllm_decode = _resolve_trtllm_sparse_decode()
        if trtllm_decode is not None:
            return self._forward_trtllm_sparse(
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                trtllm_decode,
                nvfp4=nvfp4,
            )
        if nvfp4 is not None:
            raise NotImplementedError(
                "QSA NVFP4 KV requires the trtllm sparse decode path (SM100/SM120)"
            )

        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()
        batch, topk = topk_indices.shape
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            cu_seqlens_k = metadata.fa2_cu_seqlens_k
            cu_seqlens_q = metadata.fa2_cu_seqlens_q
            if valid_counts is None or cu_seqlens_k is None or cu_seqlens_q is None:
                raise RuntimeError("QSA CUDA graph FA2 metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=q.device)
            cu_seqlens_k = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
            cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        qwen_sparse_fa2_cu_seqlens_triton(
            sequence_lens,
            topk_indices,
            valid_counts,
            cu_seqlens_k,
            batch,
            topk,
        )
        scratch_capacity = (
            self._cuda_graph_max_tokens * topk
            if metadata.is_cuda_graph
            else batch * topk
        )
        packed_k, packed_v = self._get_fa2_scratch(
            scratch_capacity,
            k_buffer.shape[1],
            k_buffer.shape[2],
            k_buffer.dtype,
            k_buffer.device,
            in_graph=metadata.is_cuda_graph,
        )
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ),
            topk_indices,
            sequence_lens,
            cu_seqlens_k,
            packed_k,
            packed_v,
            batch,
            topk,
        )
        output = flash_attn_varlen_func(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=layer.scaling,
            causal=True,
        )
        return output.reshape(q.shape[0], -1)


class QwenSparseMultiStepDraftBackend:
    """Per-step QSA metadata for consecutive Qwen4-Exp MTP draft decoding."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        if topk != 1:
            raise NotImplementedError(
                "Qwen4-Exp QSA MTP currently supports speculative_eagle_topk=1"
            )
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = [
            QwenSparseAttnBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]

    @staticmethod
    def _as_cpu_lengths(seq_lens_cpu, seq_lens: torch.Tensor) -> torch.Tensor:
        if seq_lens_cpu is None:
            return seq_lens.detach().cpu().to(torch.int32)
        if isinstance(seq_lens_cpu, torch.Tensor):
            return seq_lens_cpu.to(dtype=torch.int32)
        return torch.tensor(seq_lens_cpu, dtype=torch.int32)

    def _step_out_cache_loc(self, forward_batch, step: int):
        """Slice ``forward_batch.out_cache_loc`` the way ``draft_forward`` does.

        ``EAGLEWorker.draft_forward`` reshapes the flat locations to
        ``(batch_size, topk, speculative_num_steps)`` and permutes to
        per-step rows before assigning ``forward_batch.out_cache_loc =
        out_cache_loc[i]`` in step ``i``.  The step metadata must reference
        exactly the same slice; otherwise every QSA step writes its key state
        into the first ``batch_size`` slots of the shared buffer.
        """

        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        steps = self.speculative_num_steps
        batch_rows = int(
            getattr(
                forward_batch,
                "batch_size",
                forward_batch.seq_lens.numel(),
            )
        )
        if out_cache_loc is None or steps <= 1:
            return out_cache_loc
        if out_cache_loc.numel() != batch_rows * self.topk * steps:
            # Idle/zero-row batches and any non-draft layout do not follow
            # the interleaved convention; keep the original view rather than
            # inventing slots.
            return out_cache_loc
        # Same expression chain as EAGLEWorker.draft_forward (views only).
        return (
            out_cache_loc.reshape(batch_rows, self.topk, steps)
            .permute(2, 0, 1)
            .reshape(steps, -1)[step]
        )

    def _make_step_forward_batch(self, forward_batch, step: int, num_padding: int = 0):
        step_forward_batch = copy(forward_batch)
        step_forward_batch.forward_mode = ForwardMode.DECODE
        step_forward_batch.seq_lens = (forward_batch.seq_lens + step + 1).to(
            torch.int32
        )
        if forward_batch.seq_lens_cpu is None:
            # GPU-only serving: downstream metadata paths derive host bounds
            # from batch shape; do not force a per-step D2H here.
            step_forward_batch.seq_lens_cpu = None
        else:
            step_forward_batch.seq_lens_cpu = self._as_cpu_lengths(
                forward_batch.seq_lens_cpu, forward_batch.seq_lens
            ) + (step + 1)
        num_padding = max(
            0,
            min(int(num_padding), int(step_forward_batch.seq_lens.numel())),
        )
        if num_padding:
            step_forward_batch.seq_lens = step_forward_batch.seq_lens.clone()
            step_forward_batch.seq_lens[-num_padding:] = 1
            if step_forward_batch.seq_lens_cpu is not None:
                step_forward_batch.seq_lens_cpu = (
                    step_forward_batch.seq_lens_cpu.clone()
                )
                step_forward_batch.seq_lens_cpu[-num_padding:] = 1
        step_forward_batch.batch_size = int(step_forward_batch.seq_lens.numel())
        step_forward_batch.out_cache_loc = self._step_out_cache_loc(forward_batch, step)
        return step_forward_batch

    def set_mtp_shared_sparse_indices(self, state) -> None:
        for backend in self.attn_backends:
            backend.set_mtp_shared_sparse_indices(state)

    def init_forward_metadata(self, forward_batch):
        for step, backend in enumerate(self.attn_backends):
            backend.init_forward_metadata(
                self._make_step_forward_batch(forward_batch, step)
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for backend in self.attn_backends:
            backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        if in_capture:
            for step, backend in enumerate(self.attn_backends):
                # Every capture row is synthetic.  Keep its sequence length
                # below the first compression boundary so graph warmup cannot
                # mutate a real request slot through the shared dummy
                # req_pool_idx=0.
                step_batch = self._make_step_forward_batch(
                    forward_batch,
                    step,
                    num_padding=forward_batch.batch_size,
                )
                backend._capture_cuda_graph_metadata(
                    bs=step_batch.batch_size,
                    num_tokens=step_batch.batch_size,
                    req_pool_indices=step_batch.req_pool_indices,
                    seq_lens=step_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=step_batch.spec_info,
                )
            return

        num_padding = getattr(forward_batch, "num_padding", None)
        num_padding = num_padding if num_padding is not None else 0
        for step, backend in enumerate(self.attn_backends):
            step_batch = self._make_step_forward_batch(
                forward_batch, step, num_padding=num_padding
            )
            backend._replay_cuda_graph_metadata(
                bs=step_batch.batch_size,
                req_pool_indices=step_batch.req_pool_indices,
                seq_lens=step_batch.seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=step_batch.spec_info,
                seq_lens_cpu=step_batch.seq_lens_cpu,
                num_padding=num_padding,
            )

    def init_forward_metadata_in_graph(self, forward_batch) -> None:
        pass


__all__ = [
    "is_qwen_qsa",
    "QwenSparseAttnMetadata",
    "QwenSparseAttnBackend",
    "QwenSparseMultiStepDraftBackend",
]
