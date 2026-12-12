# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
# Portions Copyright 2026 SGLang-RTXPRO6000 Contributors
#
# Bulk placement of serialized ModelOpt NVFP4 routed-expert weights.
# Data plane - coalesced extents, aligned direct reads into pinned slots, one
# nonblocking H2D per extent, batched descriptor-table scatter, reader pool - is
# derived from the bulk expert loader on aiueo52/sglang-rtxpro6000
# flash-next-fast (b3048f4361e, tip 7fc255d659). That donor placed MoE EP1/TP1
# only; the destination geometry here is derived for MoE TP2 as well, from the
# rules FusedMoE applies. That is why a descriptor covers a range of rows with
# strides instead of one copy per checkpoint row, and why one can zero.
#
# Carried in from the prior port of this module (private 3.2 archive branch
# refs/archive/pennyroyal-startup-202612/3.2-tp-bulk-experts-20261201,
# d708b7f3612): the expert routing tables shared with the model's own
# load_weights (25975e210a3), the placement engine and its stock-loader
# comparison (be98bfb6f88), and visiting a shard by the sorted key order the
# ordinary iterators use rather than by the header's member order (d708b7f3612).
#
# Added from the same donor's Hyperburst v6 line (pin
# 31d982ca5e5252ea49348dabae8688f663aa30fb), for the 22.760 s warm target boot:
# the scatter-plan cache (_save_plan), the RAM-guarded buffered extent reads
# (boot_fast_utils.should_use_page_cache_reads), and the pipelined staging slots
# of _pump_slots, which hand an extent to a reader thread through a queue instead
# of one future per extent. The sparse residual read - the ordinary loader gets
# the keys this plan did not claim, per shard, and never opens a shard it owes
# nothing from - is the interface all three are built on.
"""Direct placement of serialized NVFP4 routed-expert weights.

An expert tensor has exactly one destination in this rank's parameter storage,
and the stock loader gets it there with one :meth:`copy_`. The ordinary path
still pays to arrive: every expert tensor is materialized as a torch tensor,
dispatched through the weight loader, and copied a second time. For a serialized
ModelOpt NVFP4 checkpoint at MoE EP1 the whole payload is a set of byte ranges of
a shard, so this module plans those ranges into as few contiguous extents as the
layout allows, reads each extent with aligned direct requests into a pinned slot,
ships extent payload and scatter descriptors to the device together, and lets one
kernel launch per destination parameter perform every copy in it.

What is derived, not configured: which keys are expert weights (the shard's own
header, routed through the model's own expert mapping), the geometry of each
destination, and this rank's slice of any tensor MoE TP shards. The slicing rules
are re-read from ``FusedMoE._load_w13``, ``_load_w2``,
``_load_per_tensor_weight_scale`` and ``_load_single_value``, including the
TRT-LLM gate/up swap, the up-proj-first fusion order, and the padded destination
path that zeroes a tail before writing it. Everything else in the stream - dense
tensors, ``MTP`` keys, another module's activation scales - keeps flowing through
the ordinary loader, which is why :func:`make_bulk_plan` hands back the per-shard
key list the ordinary iterator needs.

What can use this, exactly
--------------------------

* MoE expert parallelism 1, MoE data parallelism 1, tensor parallelism 1 or 2.
  Other TP degrees and EP>1 are refused: their slicing is not the one derived
  here, and with EP>1 a rank does not hold the experts the checkpoint names.
  EPLB is accepted only while it leaves expert locations identity mapped.
* A checkpoint that is already serialized ModelOpt NVFP4 (``modelopt_fp4`` with
  ``is_checkpoint_nvfp4_serialized``), read from a local directory of safetensors
  shards. Online quantization, FP8 (the 27B profile), MXFP4, GGUF and fused
  expert layouts (``experts.gate_up_proj``) go the ordinary way.
* Expert modules whose loader is the stock ModelOpt NVFP4 fused MoE loader, with
  no fused shared experts and no transposing kernels, both of which change where
  bytes land. Destination storage may not be aliased by another tensor, because
  the scatter writes raw bytes.
* Either gate/up fusion order and either destination padding rule: the FlashInfer
  TRT-LLM gate/up swap, the up-proj-first layout used by FlashInfer CUTLASS and
  CuteDSL v2, and the padded destination that ``_load_w13`` and ``_load_w2``
  reset before copying. Mixed shard counts, mixed layer geometries, a checkpoint
  that names only some of the experts, stale index entries and any key order are
  fine, because the shard header and the destination parameter - not a filename
  or a constant - decide everything.
* Whatever format the server was launched with. ``--load-format
  fastsafetensors``, the format the qualified Flash-Next launcher passes, is
  accepted for this target at TP1 while the plan is selected; the residue cannot
  go through FastSafetensors (that reader takes whole shards, and filtered keys
  are not something it can express), so it is read selectively by key instead.
  At another TP degree, or with the feature off, that dispatch is exactly what
  ships - including the three-shard NEXTN draft's own FastSafetensors route.

Refusals happen before a byte is written and name the reason in one log line. A
read or copy that fails mid-stream raises rather than falling back, because the
destinations already touched must not be re-read by the ordinary loader, and a
boot that serves partially initialized experts is worse than one that stops.
The one environmental fallback is O_DIRECT: filesystems that reject it at open
(tmpfs) are read through aligned buffered requests instead, which is logged
once. Everything the plan promises about *placement* holds either way.

What is kept between boots: the extents, their descriptor tables and the key
lists the ordinary loader still owes, in one file per plan
(SGLANG_MOE_BULK_PLAN_CACHE_DIR, SGLANG_MOE_BULK_PLAN_CACHE), with the metadata
and the descriptor bytes covered together by a checksum: a cached descriptor is
an address the worker writes through, so a corrupted file is refused whole rather
than applied as a wrong weight. Reading the headers
of a serialized ModelOpt checkpoint and deriving its destinations is most of
what planning costs, and for an unchanged checkpoint and a model that still looks
the way the plan was sized for, the answer cannot change. A hit is validated
against the live model before it is used; a miss, a stale file and an unwritable
cache directory are all just the slow path.

Opt in with ``SGLANG_MOE_BULK_LOAD=1``; every other knob, and its default, is
documented next to its declaration in ``sglang.srt.environ``.
"""

from __future__ import annotations

import array
import ctypes
import errno
import hashlib
import json
import logging
import os
import queue
import struct
import threading
import time
import zlib
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Sequence

import torch
from safetensors import safe_open

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.model_loader.boot_fast_utils import should_use_page_cache_reads
from sglang.srt.model_loader.weight_utils import _holds_key_hints
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

ALIGNMENT = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 4096
MIB = 1 << 20
GIB = 1 << 30
_INT64_MAX = 2**63 - 1
_TILE = 8192
_logged_buffered_fallback = False
# The queue pump's answer for a reader that never started: not an error, not a
# request count, and nothing to scatter.
_READ_SKIPPED = object()

# FusedMoE.SHARD_ID_TO_SHARDED_DIM, the w1/w3 slots of
# FusedMoE._load_per_tensor_weight_scale, and its gate/up swap for TRT-LLM.
_SHARD_DIMENSIONS = {"w1": 0, "w2": 1, "w3": 0}
_SHARD_SLOTS = {"w1": 0, "w3": 1}
_TRTLLM_SHARD_SWAP = {"w1": "w3", "w3": "w1", "w2": "w2"}
# The expert parameter kinds the serialized layout writes, after the w13_/w2_
# prefix that says which half of the layer owns them.
_EXPERT_KINDS = ("weight", "weight_scale", "weight_scale_2", "input_scale")
# Scatter descriptor words: kind, source, target, row length, source row stride,
# target row stride, row count. A zero descriptor carries no source.
_WORDS = 7
_COPY, _ZERO = 0, 1


class BulkRefused(ValueError):
    """Bulk placement does not apply here; load every key the ordinary way."""


def log_bulk_refusal(reason: str) -> None:
    """Report that the bulk path did not run, in the shape the run line uses."""
    _log(
        "MoE bulk load: 0 expert tensors, 0.000 GiB, 0 extents, 0 scatter launches, "
        f"refused: {reason}"
    )


def _log(message: str) -> None:
    """Log once per launch, on tensor-parallel rank 0, without a server stack.

    ``log_info_on_rank0`` stays quiet until distributed is up, which is the wrong
    trade for a decision an operator needs in a one-process boot, a test, or a
    script that only plans a load.
    """
    try:
        rank_zero = get_parallel().tp_rank == 0
    except Exception:  # noqa: BLE001 - no mesh yet: this process is rank 0
        rank_zero = True
    if rank_zero:
        logger.info(message)


# ---------------------------------------------------------------------------
# The checkpoint side: what one shard holds
# ---------------------------------------------------------------------------


@dataclass
class ShardSpec:
    """One shard's identity and the byte ranges of the tensors it holds.

    The identity is what a plan cannot survive changing. ``order`` is the
    sorted key order, which is the order every production safetensors
    iterator visits a shard in - ``safe_open`` sorts ``keys()``, a whole-file
    load sorts the result - and which one destination's final value depends
    on. The header's own member order is an artifact of the saver and is
    deliberately not trusted.
    """

    path: str
    index: int
    identity: tuple
    data_offset: int
    ranges: dict
    entries: dict
    order: tuple
    key_order: str = "sorted"

    @property
    def size(self) -> int:
        return self.identity[2]

    def span(self, key: str) -> tuple:
        """(absolute byte offset, length) of one key, checked against the file."""
        try:
            begin, end = self.ranges[key]
        except KeyError:
            raise BulkRefused(f"{os.path.basename(self.path)} lists no range for {key}")
        if not 0 <= begin <= end or self.data_offset + end > self.size:
            raise BulkRefused(
                f"{os.path.basename(self.path)}: range for {key} is outside the file"
            )
        return self.data_offset + begin, end - begin


def _identity_of(path: str, handle: int | None = None) -> tuple:
    """Device, inode, size, mtime, ctime: what a plan was sized against."""
    stat = os.fstat(handle) if handle is not None else os.stat(path)
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


# The orders a plan can visit a shard in, one per reader that can serve this
# checkpoint. Nothing else may decide the order: two colliding expert scalars are
# resolved by the key that arrives last, so a plan built on the wrong order serves
# the other key's value, byte for byte and with no error to show for it.
KEY_ORDERS = ("sorted", "data_offset")


def _header_of(path: str, index: int, key_order: str = "sorted") -> ShardSpec:
    """Parse a shard header into byte ranges, without a safetensors handle."""
    try:
        with open(path, "rb") as stream:
            identity = _identity_of(path, stream.fileno())
            packed = stream.read(8)
            if len(packed) != 8:
                raise BulkRefused(f"{path} has no safetensors header")
            (length,) = struct.unpack("<Q", packed)
            # The header has to fit in the file; a ModelOpt shard can carry a
            # header of tens of megabytes, so the only sane bound is the size.
            if not 0 < length <= identity[2] - 8:
                raise BulkRefused(f"{path}: implausible header length {length}")
            blob = stream.read(length)
            moved = _identity_of(path, stream.fileno())
    except OSError as error:
        raise BulkRefused(f"{path}: cannot read the header ({error})") from None
    if moved != identity:
        raise BulkRefused(f"{path}: checkpoint changed while planning")
    if len(blob) != length:
        raise BulkRefused(f"{path}: truncated safetensors header")
    try:
        header = json.loads(blob)
    except ValueError:
        raise BulkRefused(f"{path}: safetensors header is not JSON") from None
    if not isinstance(header, dict):
        raise BulkRefused(f"{path}: safetensors header is not an object")
    header.pop("__metadata__", None)
    ranges, entries = {}, {}
    for name, entry in header.items():
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or not all(_is_count(value) for value in offsets)
            or offsets[0] > offsets[1]
            or offsets[1] > _INT64_MAX
            or not isinstance(entry.get("dtype"), str)
            or not isinstance(entry.get("shape"), list)
            or not all(_is_count(value) for value in entry["shape"])
        ):
            raise BulkRefused(f"{path}: header entry {name} is unusable")
        ranges[name] = (offsets[0], offsets[1])
        entries[name] = entry
    return ShardSpec(
        path=path,
        index=index,
        identity=identity,
        data_offset=8 + length,
        ranges=ranges,
        entries=entries,
        # Not tuple(header): no production iterator honors the header's member
        # order, so the plan may only claim the order the stream that serves this
        # checkpoint really uses, or a shard that enumerates gate_proj after
        # up_proj gets a different last-writer for the colliding input-scale
        # rows than the loader that ships. Which order that is belongs to the
        # reader: the CPU safetensors iterators sort the names they hand back,
        # FastSafetensors returns tensors in the order the file stores them.
        order=_visit_order(ranges, key_order),
        key_order=key_order,
    )


def _visit_order(ranges: dict, key_order: str) -> tuple:
    """The keys of one header, in the order the reader that serves them uses."""
    if key_order == "data_offset":
        # Ties (an empty tensor shares its predecessor's offset) break by name,
        # so the order is a function of the file rather than of the header.
        return tuple(sorted(ranges, key=lambda name: (ranges[name][0], name)))
    return tuple(sorted(ranges))


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _numel(shape: tuple) -> int:
    size = 1
    for extent in shape:
        size *= extent
    return size


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}


def _dtype_of(name: str, path: str) -> torch.dtype:
    try:
        return _DTYPES[name]
    except KeyError:
        raise BulkRefused(f"{path}: unsupported safetensors dtype {name}") from None


# ---------------------------------------------------------------------------
# The destination side: where one tensor's bytes belong
# ---------------------------------------------------------------------------


@dataclass
class Region:
    """One key's slice, in bytes, and how to scatter it.

    ``rows`` source rows of ``row_bytes``, ``row_stride`` apart starting at
    ``source``, land at ``target`` as rows ``target_stride`` apart. A
    ``row_stride`` of zero repeats one source row along the destination, which is
    how ``_load_single_value`` fills both halves of a row from one scalar.
    ``reset`` is the padded tail: the same shape of record, with no source, and
    the stock path zeroes it before it copies.
    """

    source: int  # first byte this key needs in the shard
    read: int  # bytes covering every source row, gaps included
    row_bytes: int
    row_stride: int
    rows: int
    target: int  # first byte of the destination window in its parameter storage
    target_stride: int
    written: int  # destination bytes this key owns, reset tail included
    reset: tuple = ()  # (target, row_bytes, target_stride, rows)

    @property
    def end(self) -> int:
        """One past the last source byte this key needs."""
        return self.source + self.read

    def descriptors(self, first: int, rows: int, base: int) -> list:
        """The copy, and the reset, for source rows ``first`` up to ``first+rows``.

        ``base`` is the first byte of the extent these rows were read with, since
        a descriptor addresses the staging buffer rather than the file.
        """
        out = []
        if rows and self.row_bytes:
            out.append(
                (
                    _COPY,
                    self.source + first * self.row_stride - base,
                    self.target + first * self.target_stride,
                    self.row_bytes,
                    self.row_stride,
                    self.target_stride,
                    rows,
                )
            )
        if first == 0 and self.reset and self.reset[3]:
            target, row_bytes, target_stride, count = self.reset
            out.append((_ZERO, 0, target, row_bytes, 0, target_stride, count))
        return out


@dataclass
class Destination:
    """The slice rules one expert parameter applies to one projection's tensors.

    Derived once per (parameter, shard id) and reused for every expert and every
    shard, so a checkpoint with a thousand experts pays for the geometry work a
    handful of times.
    """

    param: torch.nn.Parameter
    layer: FusedMoE
    name: str
    kind: str
    unit: int  # checkpoint element size, in bytes
    base: int  # byte offset of this key's window inside expert 0's row
    expert_stride: int
    row_stride: int  # bytes between the start of consecutive source rows
    dest_stride: int  # bytes between the start of consecutive destination rows
    window: int  # elements along the sharded dimension this rank may write
    first: int  # element offset of this rank's source window in the checkpoint
    slots: int  # destination halves one scalar fills, for input scales
    padded: bool
    shard_dim: int

    def place(self, shape: tuple, dtype: torch.dtype, expert_id: int, source: int):
        """The region one checkpoint tensor of this shape and dtype occupies."""
        if dtype != self.param.dtype:
            raise BulkRefused(f"{self.name}: checkpoint dtype differs from destination")
        target = self.base + self.expert_stride * expert_id

        if self.kind in ("input_scale", "weight_scale_2"):
            if len(shape) > 1 or _numel(shape) != 1:
                raise BulkRefused(f"{self.name}: expert {self.kind} is not one value")
            if self.kind == "input_scale":
                # One value, broadcast across the row's slots: a source stride of
                # zero says "read this many bytes once, write them that often".
                rows = self.slots
                row_stride = 0
            else:
                rows, row_stride = 1, self.unit
            return Region(
                source,
                self.unit,
                self.unit,
                row_stride,
                rows,
                target,
                self.unit,
                self.unit * rows,
            )

        if len(shape) != 2:
            raise BulkRefused(f"{self.name}: expert {self.kind} is not a matrix")
        extent = shape[self.shard_dim]
        if self.padded:
            # narrow_padded_param_and_loaded_weight indexes the checkpoint with
            # the buffer's shard size, takes whatever is left of it, and zeroes
            # the remainder of the destination window.
            first = self.window * self.layer.moe_tp_rank
            taken = max(0, min(self.window, extent - first))
        else:
            if extent % self.layer.moe_tp_size:
                raise BulkRefused(
                    f"{self.name}: checkpoint slice is not divisible by MoE TP"
                )
            taken = extent // self.layer.moe_tp_size
            first = taken * self.layer.moe_tp_rank
            if taken > self.window:
                raise BulkRefused(
                    f"{self.name}: checkpoint slice is wider than the destination"
                )

        if self.shard_dim == 0:
            # A run of whole rows, contiguous in checkpoint and destination. The
            # plain path owns only the rows it read: _load_w13 copies into the
            # leading slice and leaves the rest of the buffer as it found it.
            # A rank that gets no rows still gets the reset a padded destination
            # zeroes before copying, so the region carries that tail alone.
            width = self.row_stride
            reset = ()
            if self.padded and taken < self.window:
                reset = (
                    target + taken * width,
                    width,
                    width,
                    self.window - taken,
                )
            return Region(
                source + first * width,
                taken * width,
                width if taken else 0,
                width,
                taken,
                target,
                width,
                (self.window if self.padded else taken) * width,
                reset,
            )

        # A column window of every row: strided source, plain destination rows.
        # The source stride is the checkpoint row width, not the destination's:
        # for a w2 slice the two only coincide at MoE TP1.
        if self.shard_dim and not self.padded and taken < self.window:
            # A per-rank slice narrower than an unpadded destination keeps the
            # full destination stride in the ordinary _load_w2: it copies into
            # narrow(shard_dim, 0, width) of the row and leaves the columns past
            # this rank's slice exactly as it found them. A region sized to the
            # payload would stride the next row into that gap and silently pack
            # the weights; padding is the only gap this plan resets, so decline
            # the geometry (weight and block scale alike) before execution and
            # let the ordinary loader copy it.
            raise BulkRefused(
                f"{self.name}: checkpoint slice is narrower than the destination "
                "and the destination is not padded"
            )
        rows = shape[0]
        source_stride = shape[1] * self.unit
        payload = taken * self.unit
        window = (self.window if self.padded else taken) * self.unit
        reset = ()
        if self.padded and taken < self.window:
            # The reset is per row here: the destination row is wider than the
            # columns the checkpoint still has for this rank.
            reset = (target + payload, window - payload, window, rows)
        if not payload and not reset:
            rows = 0
        return Region(
            source + first * self.unit,
            (rows - 1) * source_stride + payload if payload else 0,
            payload,
            source_stride,
            rows,
            target,
            window,
            rows * window,
            reset,
        )


@dataclass
class TensorLoad:
    """One checkpoint key, its place in the plan, and what to blame on failure."""

    key: str
    shard: int
    parameter: str
    kind: str
    expert_id: int
    source_shard_id: str
    region: Region
    destination: Destination
    live: bool = True

    def path_of(self, plan: BulkPlan) -> str:
        return plan.shards[self.shard].path


@dataclass
class Extent:
    """One aligned read: payload covering several keys, and how to place all of it.

    ``groups`` holds, per destination parameter, where its descriptors start in
    the table and how many there are, so one kernel launch covers every copy this
    extent owes that parameter.
    """

    shard: int
    offset: int  # aligned start of the read
    physical: int  # bytes read, rounded out to whole pages
    needed: int  # bytes of that must be delivered; the rest is rounding
    logical: int  # payload, which is needed minus the leading rounding
    keys: int
    table: bytes
    groups: tuple

    @property
    def transfer(self) -> int:
        return self.physical + len(self.table)

    def words(self) -> list:
        return list(memoryview(bytearray(self.table)).cast("q"))


@dataclass
class BulkPlan:
    """What to read, where it lands, and what the ordinary loader still owes."""

    shards: tuple
    parameters: tuple  # destination parameters, indexed by a group's first field
    tensors: tuple
    extents: tuple
    keys_by_file: dict
    """Per-shard key lists for the ordinary loader, in the plan's visit order."""

    tp_size: int
    tp_rank: int
    slot_bytes: int
    slots: int
    threads: int
    check: int
    padded_loading_layers: tuple
    live: tuple = ()
    read_bytes: int = 0
    written_bytes: int = 0
    physical_bytes: int = 0
    table_bytes: int = 0
    kinds: dict = field(default_factory=dict)  # kind -> [tensors, bytes read]
    placed: int = 0
    modules: int = 0
    direct: bool = True
    cached: bool = False

    def __post_init__(self) -> None:
        # A cached plan carries no per-tensor records, so what it cannot recount
        # it was told: the counters below come from the file with the extents.
        if self.tensors:
            self.live = tuple(item for item in self.tensors if item.live)
            self.read_bytes = sum(item.region.read for item in self.live)
            self.written_bytes = sum(item.region.written for item in self.live)
            self.kinds = {}
            for item in self.live:
                summary = self.kinds.setdefault(item.kind, [0, 0])
                summary[0] += 1
                summary[1] += item.region.read
            self.placed = len(self.live)
            self.modules = len({item.destination.layer for item in self.live})
        self.physical_bytes = sum(extent.physical for extent in self.extents)
        self.table_bytes = sum(len(extent.table) for extent in self.extents)

    @property
    def tensors_placed(self) -> int:
        return self.placed

    @property
    def owned(self) -> set:
        """Every expert key this plan claims, demoted duplicates included.

        A demoted input-scale duplicate is still claimed: letting the ordinary
        stream deliver it would reorder the writes the plan already models.
        Empty on a cached plan, which holds the extents and the key lists the
        ordinary loader still owes rather than one record per tensor.
        """
        return {item.key for item in self.tensors}

    def keys_per_read(self) -> float:
        return self.placed / max(1, len(self.extents))

    def describe(self) -> str:
        """One line on what the plan claims, for the log and for tests."""
        return (
            f"{self.placed} expert tensors in {self.modules} modules"
            + (" (cached plan)" if self.cached else "")
            + ", "
            + ", ".join(
                f"{name} {counts[0]}/{counts[1] / MIB:.1f}MiB"
                for name, counts in sorted(self.kinds.items())
            )
            + f"; {len(self.extents)} extents, {self.read_bytes / MIB:.1f} MiB wanted "
            f"of {self.physical_bytes / MIB:.1f} MiB aligned, "
            f"{self.table_bytes / MIB:.2f} MiB descriptors, "
            f"{self.keys_per_read():.1f} keys per read"
        )


# ---------------------------------------------------------------------------
# Support checks
# ---------------------------------------------------------------------------


def _validate(model, num_experts, parallel, metadata) -> dict:
    """The expert modules of this rank that bulk placement may write."""
    quant = getattr(model, "quant_config", None)
    if quant is None or not getattr(quant, "is_checkpoint_nvfp4_serialized", False):
        raise BulkRefused("expert quantization is not serialized ModelOpt NVFP4")
    if getattr(quant, "get_name", lambda: None)() != "modelopt_fp4":
        raise BulkRefused("expert quantization is not serialized ModelOpt NVFP4")
    if num_experts is None:
        raise BulkRefused("model declares no expert count")
    if parallel.moe_ep_size != 1 or parallel.moe_ep_rank != 0:
        raise BulkRefused("expert parallelism must be one")
    if parallel.moe_dp_size != 1 or parallel.moe_dp_rank != 0:
        raise BulkRefused("expert data parallelism must be one")
    if parallel.tp_size not in (1, 2) or parallel.tp_rank not in (0, 1):
        raise BulkRefused("only MoE TP1 and TP2 can be placed in bulk")
    layers = {}
    for name, module in model.named_modules():
        if isinstance(module, FusedMoE):
            _validate_layer(module)
            layers[name] = module
    if not layers:
        raise BulkRefused("this model has no routed experts to place")
    if metadata is not None and not _identity_metadata(
        metadata, num_experts, [layer.layer_id for layer in layers.values()]
    ):
        raise BulkRefused("expert locations are not identity mapped")
    return layers


def _identity_metadata(metadata, num_experts: int, layer_ids) -> bool:
    """True when EPLB has not moved anything this plan has to follow.

    The stock loader resolves ``logical_to_all_physical(self.layer_id,
    expert_id)`` per layer, so the identity test runs on every routed layer
    this plan participates in, at its real layer id, not on layer 0 alone.
    A row is identity only when it holds exactly one physical expert and that
    entry equals the logical id: duplicated placements, holes and reorderings
    all refuse before a byte is written, rather than placing one layer's
    weights into another layer's slots.
    """
    cpu_map = metadata.logical_to_all_physical_map_cpu
    if cpu_map.dim() != 3 or cpu_map.shape[1] != num_experts:
        return False
    ids = sorted(set(layer_ids))
    if not ids or ids[0] < 0 or ids[-1] >= cpu_map.shape[0]:
        return False
    rows = cpu_map[ids]
    num_valid = getattr(metadata, "logical_to_all_physical_map_num_valid", None)
    counts = (rows >= 0).sum(-1) if num_valid is None else num_valid[ids]
    expected = torch.arange(num_experts, device=rows.device).view(1, -1, 1)
    misplaced = (rows >= 0) & (rows != expected)
    return bool((counts == 1).all()) and not bool(misplaced.any())


def _validate_layer(layer) -> None:
    if layer.moe_ep_size != 1 or layer.moe_ep_rank != 0:
        raise BulkRefused("expert parallelism must be one")
    if layer.moe_tp_size not in (1, 2) or layer.moe_tp_rank not in (0, 1):
        raise BulkRefused("only MoE TP1 and TP2 can be placed in bulk")
    if (
        layer.num_local_experts != layer.num_experts
        or layer._num_local_routed != layer.num_local_experts
        or layer._expert_storage_rank != 0
        or layer._has_fused_shared
    ):
        raise BulkRefused("expert storage is not identity mapped")
    if layer.use_triton_kernels or layer.use_presharded_weights:
        raise BulkRefused("expert loader may transpose checkpoint tensors")
    if (
        getattr(layer, "w1_a_scale", None) is not None
        or getattr(layer, "w2_a_scale", None) is not None
    ):
        raise BulkRefused("experts use MXFP4 activation scales")
    method = layer.quant_method
    if (
        not isinstance(method, ModelOptNvFp4FusedMoEMethod)
        or layer.scheme is not None
        or layer.quant_config.get_name() != "modelopt_fp4"
        or not layer.quant_config.is_checkpoint_nvfp4_serialized
    ):
        raise BulkRefused("expert quantization is not serialized ModelOpt NVFP4")


def _destination_for(
    layer: FusedMoE, param: torch.nn.Parameter, name: str, shard_id: str, device
) -> Destination:
    """The window rules one parameter applies to one projection's tensors.

    The window is what ``FusedMoE._weight_loader_impl`` computes for this shard
    id: gate and up split on output rows, down projection on input columns, and
    the fused half chosen by the up-proj-first order. Widths come from the
    parameter, so a padded destination needs no special case, and how much of it
    is real comes from the checkpoint tensor that arrives.
    """
    loader = getattr(param, "weight_loader", None)
    if (
        getattr(loader, "__self__", None) is not layer
        or getattr(loader, "__func__", None) is not FusedMoE.weight_loader
    ):
        raise BulkRefused("expert parameter has a different weight loader")
    if (
        param.device != device
        or param.layout != torch.strided
        or not param.is_contiguous()
        or param.is_neg()
        or param.is_conj()
        or getattr(param, "is_transposed", False)
        or getattr(param, "is_gguf_weight", False)
        or getattr(param, "is_gguf_weight_type", False)
        or not param.ndim
        or param.shape[0] != layer.num_local_experts
        or not param.numel()
    ):
        raise BulkRefused("expert destination storage is unsupported")

    if layer.use_flashinfer_trtllm_moe:
        # _weight_loader_impl swaps gate and up for the TRT-LLM layout before it
        # picks a dimension, a slot or a narrow, so everything below sees that id.
        shard_id = _TRTLLM_SHARD_SWAP[shard_id]
    kind = name.rpartition(".")[2].removeprefix("w13_").removeprefix("w2_")
    unit = param.dtype.itemsize
    expert = param.data[0]
    base = param.data.storage_offset() * unit
    stride = param.data.numel() * unit // param.data.shape[0]
    slots = param.data.shape[-1] if param.data.ndim == 2 else 1
    padded = bool(layer.__dict__.get("use_padded_loading", layer.use_padded_loading))

    if kind == "input_scale":
        # _load_single_value assigns the value to the expert's whole row.
        return Destination(
            param,
            layer,
            name,
            kind,
            unit,
            base,
            stride,
            unit,
            unit,
            1,
            0,
            slots,
            False,
            0,
        )
    if kind == "weight_scale_2":
        index = _SHARD_SLOTS.get(shard_id, 0) if layer.moe_runner_config.is_gated else 0
        if index >= slots:
            raise BulkRefused("expert scale slot is outside the destination")
        return Destination(
            param,
            layer,
            name,
            kind,
            unit,
            base + index * unit,
            stride,
            unit,
            unit,
            1,
            0,
            1,
            False,
            0,
        )
    if kind not in ("weight", "weight_scale"):
        raise BulkRefused(f"expert parameter {name} is not a bulk target")
    if shard_id not in _SHARD_DIMENSIONS:
        raise BulkRefused(f"{name} has no shard id for its projection")
    shard_dim = _SHARD_DIMENSIONS[shard_id]
    gated_w13 = shard_id in ("w1", "w3") and layer.moe_runner_config.is_gated
    # One key owns one half of a fused gate/up buffer, all of a w2 buffer.
    window = expert.shape[shard_dim] // (2 if gated_w13 else 1)
    high = (shard_id == "w3") != bool(
        getattr(layer.quant_method, "load_up_proj_weight_first", False)
    )
    if shard_dim == 0:
        # Rows of the expert slice: the source row width is the destination row
        # width, and the half this key owns is decided by the fusion order.
        first = window if (gated_w13 and high) else 0
        row_stride = expert.shape[1] * unit
        dest_stride = row_stride
        base += first * row_stride
    else:
        # Columns of the expert slice: the source row is the whole checkpoint
        # row, the destination row is this rank's slice of it.
        first = 0
        row_stride = expert.shape[1] * unit
        dest_stride = window * unit
    return Destination(
        param,
        layer,
        name,
        kind,
        unit,
        base,
        stride,
        row_stride,
        dest_stride,
        window,
        first,
        1,
        padded,
        shard_dim,
    )


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def make_bulk_plan(
    model: torch.nn.Module,
    safetensors_paths: Sequence[str],
    target_device: torch.device,
    *,
    key_order: str = "sorted",
    host_ram_hints: Sequence[str] = (),
) -> BulkPlan:
    """Plan this rank's bulk placement, or raise :class:`BulkRefused`.

    Only keys whose destination this rank owns outright are claimed; every other
    key stays in the ordinary stream, in ``key_order``, so a destination whose
    value depends on write order behaves exactly as it would without this. That
    order is not a detail: it says which of two colliding expert scalars wins, and
    it belongs to the reader that will serve the checkpoint - the CPU iterators
    sort names, FastSafetensors returns tensors as the file stores them.

    ``host_ram_hints`` is the caller's ``host_ram_key_hints`` for a
    ``key_order == "data_offset"`` load, empty otherwise: the substrings by which
    the ordinary FastSafetensors dispatch classifies a shard to the host entry
    (see ``partition_safetensors_files_by_key_hints``), where the CPU reader
    visits sorted names and an adopted early read hands back its residual in the
    header's own order - neither of them file order. A shard carrying one of
    these hints and expert keys would have its colliding gate/up input-scale
    pair decided by the wrong order, so the header pass refuses it before
    claiming anything; shards the hints never touch stay eligible. The hints
    join the cache identity: a hit for identical hints was certified by that
    same pass, so it re-enumerates no headers.

    The header pass and the geometry derivation are the expensive half, and they
    repeat identically on every boot of the same checkpoint, so the plan can be
    kept in the cache directory (see ``_save_plan``). A cache hit is honoured only
    after every parameter its extents write has been re-derived from the model in
    front of this process.
    """
    if key_order not in KEY_ORDERS:
        raise BulkRefused(f"unknown checkpoint key order {key_order}")
    # Only FastSafetensors routes hinted shards through the separate host reader.
    host_ram = tuple(host_ram_hints) if key_order == "data_offset" else ()
    threads = envs.SGLANG_MOE_BULK_LOAD_THREADS.get()
    block = envs.SGLANG_MOE_BULK_LOAD_BLOCK_MB.get() * MIB
    budget = envs.SGLANG_MOE_BULK_LOAD_BUFFER_MB.get() * MIB
    check = envs.SGLANG_MOE_BULK_LOAD_CHECK.get()
    if threads < 1 or not 0 < block <= budget or check < 0:
        raise BulkRefused("invalid bulk reader settings")

    # A warm page cache serves a checkpoint faster than O_DIRECT can bypass it,
    # but only on a host that can afford the pages (see
    # boot_fast_utils.should_use_page_cache_reads). Buffered reads reach their
    # bandwidth with more readers, and the slot budget matters more once the
    # pages are resident anyway, so both move here unless the operator pinned
    # them; the direct path keeps the settings it was qualified with.
    direct = not should_use_page_cache_reads("SGLANG_MOE_BULK_PAGE_CACHE")
    if not direct:
        if "SGLANG_MOE_BULK_LOAD_THREADS" not in os.environ:
            threads = max(threads, 12)
        if "SGLANG_MOE_BULK_LOAD_BUFFER_MB" not in os.environ:
            budget = min(budget, 768 * MIB)
        if block > budget:
            raise BulkRefused("invalid bulk reader settings")

    plan_block = block
    if envs.SGLANG_MOE_BULK_LOAD_EXACT_SLOT.get() and block >= 8 * MIB:
        # One slot carries the payload, its descriptors and the slack of the
        # aligned read that filled it. Reserving that inside one block keeps a
        # slot one power of two: the pinned allocator rounds every request up to
        # the next one, so a slot of block + 1 MiB is charged as 2 * block.
        headroom = min(block // 8, MIB)
        plan_block = max(ALIGNMENT, (block - headroom) // ALIGNMENT * ALIGNMENT)

    parallel = get_parallel()
    route = getattr(model, "_bulk_expert_weight_router", None)
    if route is None:
        raise BulkRefused("this model does not route its expert weights")
    metadata = get_global_expert_location_metadata()
    num_experts = getattr(getattr(model, "config", None), "num_experts", None)
    params = dict(model.named_parameters(remove_duplicate=False))
    # The model's own routing decides destinations, so a name the stock stream
    # would send elsewhere - multimodal, MTP, PLE, another layer range - cannot
    # be claimed here.
    route = route(params)
    layers = _validate(model, num_experts, parallel, metadata)
    counted: dict = {}
    for tensor in (*params.values(), *model.buffers()):
        if tensor.layout == torch.strided:
            handle = tensor.untyped_storage()._cdata
            counted[handle] = counted.get(handle, 0) + 1

    # Parsing every shard header and deriving every destination is most of what a
    # plan costs, and for the same checkpoint and the same model it is always the
    # same answer, so the extents can be kept (see _save_plan). The check pass
    # re-places sampled keys through the stock loader, which needs the per-tensor
    # records a cached plan does not carry, so a qualification run never reads one.
    cache_path = None
    cache_key = None
    if check == 0 and envs.SGLANG_MOE_BULK_PLAN_CACHE.get():
        directory = _cache_dir()
        try:
            identities = [_identity_of(path) for path in safetensors_paths]
            cache_key = _cache_key(
                list(safetensors_paths),
                identities,
                block,
                plan_block,
                budget,
                threads,
                direct,
                parallel,
                model,
                key_order,
                host_ram,
            )
        except OSError:
            cache_key = None
        if directory and cache_key is not None:
            cache_path = os.path.join(directory, f"bulk_plan.{cache_key}.bin")
            cached = _load_cached_plan(
                cache_path, cache_key, params, counted, layers, target_device, check
            )
            if cached is not None:
                return cached

    destinations: dict = {}
    parameters: list = []
    param_names: list = []
    index_of: dict = {}
    tensors: list = []
    claimed: dict = {}
    specs = tuple(
        _header_of(path, index, key_order)
        for index, path in enumerate(safetensors_paths)
    )

    for spec in specs:
        if host_ram and _holds_key_hints(spec.ranges, host_ram):
            if any(".experts." in name for name in spec.ranges):
                # The hints classify this shard to the host entry point: the CPU
                # reader visits sorted names, an adopted early read returns its
                # residual in header order. Neither is the file order this plan
                # was selected on, so a colliding gate/up input-scale pair would
                # land the other scalar; refuse, rather than pick a different
                # last writer or repack the shard.
                raise BulkRefused(
                    f"{os.path.basename(spec.path)} mixes host-RAM keys and "
                    "expert keys, and its reader does not use file order"
                )
        for name in spec.order:
            if ".experts." not in name:
                continue
            routed = route(name)
            if routed is None:
                continue
            mapped, expert_id, shard_id, is_fused = routed
            if is_fused:
                raise BulkRefused(
                    f"the checkpoint stacks expert tensors ({name}), which the bulk "
                    "reader cannot recompose"
                )
            layer = layers.get(mapped.rpartition(".")[0])
            if layer is None:
                continue  # another module's expert key, not ours to place
            kind = mapped.rpartition(".")[2].removeprefix("w13_").removeprefix("w2_")
            if kind not in _EXPERT_KINDS:
                raise BulkRefused(f"{name} routes to {mapped}, not an expert tensor")
            param = params.get(mapped)
            if param is None:
                raise BulkRefused(f"{name} has no destination parameter {mapped}")
            if counted.get(param.untyped_storage()._cdata, 0) > 1:
                # The scatter writes raw bytes: a shared storage would be written
                # through a tensor this plan knows nothing about.
                raise BulkRefused(f"{mapped} shares its storage with another tensor")
            offset, size = spec.span(name)
            entry = spec.entries[name]
            shape = tuple(int(value) for value in entry["shape"])
            dtype = _dtype_of(entry["dtype"], spec.path)
            if _numel(shape) * dtype.itemsize != size:
                raise BulkRefused(f"{name} range does not match its dtype and shape")
            rules = destinations.get((mapped, shard_id))
            if rules is None:
                rules = _destination_for(layer, param, mapped, shard_id, target_device)
                destinations[(mapped, shard_id)] = rules
                if id(param) not in index_of:
                    index_of[id(param)] = len(parameters)
                    parameters.append(param)
                    param_names.append(mapped)
            if expert_id >= rules.param.data.shape[0]:
                raise BulkRefused(f"{name} names an expert this rank does not hold")
            region = rules.place(shape, dtype, expert_id, offset)
            if region.row_stride > block:
                raise BulkRefused(
                    f"{name} has {region.row_stride} byte rows, wider than one block"
                )
            load = TensorLoad(
                key=name,
                shard=spec.index,
                parameter=mapped,
                kind=kind,
                expert_id=expert_id,
                source_shard_id=shard_id,
                region=region,
                destination=rules,
            )
            clash = claimed.get((mapped, region.target))
            if clash is not None:
                # Two keys claim one destination window. That is only legal for
                # input scales, where _load_single_value overwrites the whole row:
                # the later key in stream order wins, exactly as it does in the
                # ordinary loader, and the earlier read is dropped. Anything else
                # is a real collision, and a bulk path that guessed would serve a
                # weight the stock loader would not have produced.
                if kind != "input_scale" or clash.kind != "input_scale":
                    raise BulkRefused(
                        f"{name} and {clash.key} write the same bytes of {mapped}"
                    )
                clash.live = False
            claimed[(mapped, region.target)] = load
            tensors.append(load)

    if not tensors:
        raise BulkRefused("the checkpoint has no serialized expert weights to place")
    extents = _plan_extents(tensors, plan_block, index_of)
    slot_bytes = max((extent.transfer for extent in extents), default=ALIGNMENT)
    # PyTorch's pinned allocator rounds requests up to the next power of two.
    cost = 1 << (slot_bytes + ALIGNMENT - 2).bit_length()
    slots = max(1, min(len(extents) or 1, 2 * threads, budget // cost))
    owned = {item.key for item in tensors}
    plan = BulkPlan(
        shards=specs,
        parameters=tuple(parameters),
        tensors=tuple(tensors),
        extents=extents,
        keys_by_file={
            spec.path: [key for key in spec.order if key not in owned] for spec in specs
        },
        tp_size=parallel.tp_size,
        tp_rank=parallel.tp_rank,
        slot_bytes=slot_bytes,
        slots=slots,
        threads=max(1, min(threads, slots)),
        check=check,
        direct=direct,
        padded_loading_layers=tuple(
            {
                rules.layer
                for rules in destinations.values()
                if rules.padded and rules.kind in ("weight", "weight_scale")
            }
        ),
    )
    if cache_path is not None and cache_key is not None:
        _save_plan(
            cache_path,
            cache_key,
            plan,
            check,
            param_names,
            destinations,
            index_of,
            layers,
        )
    return plan


def _plan_extents(tensors: list, block_bytes: int, index_of: dict) -> list:
    """Coalesce key ranges into as few aligned reads as the layout allows.

    Keys merge into one extent while the gap between them is under a page and the
    extent stays under the block size, because a direct request costs the same for
    a page of slack as for a byte of it: a ModelOpt checkpoint packs its 4-byte
    activation scales head to tail, and without coalescing each of those is a
    separate request for a page. Regions wider than a block are cut on row
    boundaries, so a descriptor always describes whole rows.
    """
    live = [item for item in tensors if item.live]
    live.sort(key=lambda item: (item.shard, item.region.source, item.region.target))
    extents = []
    groups: dict = {}
    keys = 0
    shard = -1
    start = end = 0

    def flush():
        if not groups:
            return
        table = array.array("q")
        layout = []
        for index, descriptors in sorted(groups.items()):
            widest = max(descriptor[3] for descriptor in descriptors) or 1
            layout.append((index, len(table) * 8, len(descriptors), widest))
            for descriptor in descriptors:
                table.extend(descriptor)
        aligned = start & ~(ALIGNMENT - 1)
        extents.append(
            Extent(
                shard=shard,
                offset=aligned,
                physical=_round_up(end, ALIGNMENT) - aligned,
                needed=end - aligned,
                logical=end - start,
                keys=keys,
                table=table.tobytes(),
                groups=tuple(layout),
            )
        )

    for item in live:
        region = item.region
        index = index_of[id(item.destination.param)]
        remaining, placed = region.rows, 0
        while remaining or (region.reset and not placed and not region.read):
            source = region.source + placed * region.row_stride
            if (
                item.shard != shard
                or source >= start + block_bytes
                or (source > end + ALIGNMENT and (placed or not groups))
            ):
                flush()
                groups, keys, shard = {}, 0, item.shard
                start = source & ~(ALIGNMENT - 1)
                end = start
            if not placed:
                keys += 1
            if region.row_stride:
                rows = max(
                    1,
                    min(remaining, (start + block_bytes - source) // region.row_stride),
                )
            else:
                rows = remaining  # a broadcast reads one row however often it writes
            descriptors = region.descriptors(placed, rows, start & ~(ALIGNMENT - 1))
            if descriptors:
                groups.setdefault(index, []).extend(descriptors)
            placed += rows
            remaining -= rows
            if rows and region.row_bytes:
                end = max(
                    end,
                    source + (rows - 1) * region.row_stride + region.row_bytes,
                )
            if not region.read:
                break
    flush()
    return extents


# ---------------------------------------------------------------------------
# The scatter-plan cache
# ---------------------------------------------------------------------------

_CACHE_MAGIC = b"HBBULK03"
_CACHE_VERSION = "bulk_plan_v3"
# magic | u64 metadata length | u32 checksum | metadata | descriptor tables. The
# checksum covers the metadata and the descriptor bytes together: a cached
# descriptor is an address the worker writes through, so one lost bit there is a
# wrong weight rather than a wrong number, and the file is verified whole before
# any of it is trusted. v2 is that check; an older file does not match the magic.
# v3 is the pair of declines added by the PR #236 review - mixed host-RAM shards
# under the data_offset reader, whose hint set is part of the key, and unpadded
# w2 slices narrower than the destination - so a descriptor cached before either
# guard existed is refused whole and the plan is rebuilt through them rather than
# replayed.
_CACHE_HEADER = struct.Struct("<QI")
# A cached plan is metadata plus one descriptor table per extent. Half a gigabyte
# is generous for a checkpoint with a hundred thousand expert tensors, and it is
# the bound under which the lengths inside the file are believed.
_CACHE_MAX_BYTES = 512 << 20
# What a cached destination has to still look like before its extents may be
# applied to it: every geometry decision the planner took from the layer and the
# parameter, and nothing that only the checkpoint could tell it.
_DEST_FIELDS = (
    "name",
    "kind",
    "unit",
    "base",
    "expert_stride",
    "row_stride",
    "dest_stride",
    "window",
    "first",
    "slots",
    "padded",
    "shard_dim",
)


def _cache_dir() -> str:
    """Where cached plans live, or "" when there is nowhere to keep one."""
    directory = envs.SGLANG_MOE_BULK_PLAN_CACHE_DIR.get().strip()
    if directory:
        return directory
    base = os.environ.get("SGLANG_CACHE_DIR", "").strip()
    return os.path.join(base, "bulk_plan") if base else ""


def _cache_key(
    paths,
    identities,
    block,
    plan_block,
    budget,
    threads,
    direct,
    parallel,
    model,
    key_order,
    host_ram,
) -> str:
    """A digest of everything the extents were sized against.

    The file identities cover the checkpoint: a rewritten shard is a different
    plan, not the same plan over new bytes. The model class and expert count are
    in here because a cached plan resolves parameter names, and the reader
    settings because they sized the slots and the block the extents were cut on.
    The key order is in here because it decides which of two colliding expert
    scalars wins: a plan built for one reader is not a plan for the other. The
    host-RAM hints the order was declined against are in here for the same
    reason: the header pass certified the mix away for these hints only, and a
    plan cached against another hint set says nothing about this classification.
    """
    quant = getattr(model, "quant_config", None)
    parts = [
        _CACHE_VERSION,
        f"words={_WORDS}",
        f"key_order={key_order}",
        f"host_ram={sorted(host_ram)}",
        f"block={block}",
        f"plan_block={plan_block}",
        f"budget={budget}",
        f"threads={threads}",
        f"direct={direct}",
        f"tp={parallel.tp_size}/{parallel.tp_rank}",
        f"model={type(model).__module__}.{type(model).__qualname__}",
        f"num_experts={getattr(getattr(model, 'config', None), 'num_experts', None)}",
        f"quant={quant.get_name() if quant is not None else None}",
    ]
    if paths:
        index = os.path.join(os.path.dirname(paths[0]), "model.safetensors.index.json")
        if os.path.isfile(index):
            parts.append(f"index={_identity_of(index)}")
    for path, identity in zip(paths, identities):
        parts.append(f"{path}|{identity}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


def _load_cached_plan(path, cache_key, params, counted, layers, device, check):
    """Rebuild a plan from the cache, or None when it cannot be trusted.

    The caller has already run the support checks over the model; what is left is
    to prove that every parameter the extents write is the parameter the cache
    was sized for: same name, unaliased storage, same window rules. Anything that
    does not match, and anything unreadable, is a cache miss, and the caller
    plans the load from the shard headers as it otherwise would.
    """
    if not os.path.isfile(path):
        return None
    try:
        try:
            with open(path, "rb") as stream:
                # The lengths below are trusted only against what this file
                # actually holds: the size comes from the descriptor, and a
                # cached plan bigger than any plan this checkpoint could have
                # produced is a corrupt file rather than a big one.
                size = os.fstat(stream.fileno()).st_size
                if not 0 < size <= _CACHE_MAX_BYTES:
                    return None
                blob = stream.read(size)
        except OSError as error:
            _log(
                f"MoE bulk plan cache unreadable ({_error_kind(error)}), planning: "
                f"{os.path.basename(path)}"
            )
            return None
        if len(blob) < 8 + _CACHE_HEADER.size or blob[:8] != _CACHE_MAGIC:
            return None
        meta_length, digest = _CACHE_HEADER.unpack_from(blob, 8)
        payload = blob[8 + _CACHE_HEADER.size :]
        # The payload has to carry at least the metadata it just claimed to: a
        # truncated file is an incomplete plan, not a small one.
        if not 0 < meta_length <= len(payload):
            return None
        meta_bytes, tables = payload[:meta_length], payload[meta_length:]
        if zlib.crc32(meta_bytes, zlib.crc32(tables)) != digest:
            _log(
                "MoE bulk plan cache failed its checksum, planning: "
                f"{os.path.basename(path)}"
            )
            return None
        meta = json.loads(meta_bytes)
        if (
            meta.get("version") != _CACHE_VERSION
            or meta.get("cache_key") != cache_key
            or meta.get("check") != check
        ):
            return None
        parameters = []
        for name in meta["params"]:
            param = params.get(name)
            if param is None or counted.get(param.untyped_storage()._cdata, 0) > 1:
                return None
            parameters.append(param)
        for spec in meta["dest_specs"]:
            rules = _destination_for(
                layers[spec["name"].rpartition(".")[0]],
                parameters[spec["param"]],
                spec["name"],
                spec["shard_id"],
                device,
            )
            if str(rules.param.dtype) != spec["dtype"] or any(
                getattr(rules, name) != spec[name] for name in _DEST_FIELDS
            ):
                return None
        extents = []
        for shard, offset, physical, needed, logical, keys, at, size, groups in meta[
            "extents"
        ]:
            if not 0 <= at <= at + size <= len(tables):
                return None
            extents.append(
                Extent(
                    shard=shard,
                    offset=offset,
                    physical=physical,
                    needed=needed,
                    logical=logical,
                    keys=keys,
                    table=tables[at : at + size],
                    groups=tuple(tuple(group) for group in groups),
                )
            )
        shards = tuple(
            ShardSpec(
                path=shard_path,
                index=index,
                identity=tuple(identity),
                data_offset=data_offset,
                ranges={},
                entries={},
                order=(),
                key_order=meta["key_order"],
            )
            for index, (shard_path, identity, data_offset) in enumerate(
                zip(meta["files"], meta["identities"], meta["data_offsets"])
            )
        )
        plan = BulkPlan(
            shards=shards,
            parameters=tuple(parameters),
            tensors=(),
            extents=extents,
            keys_by_file={
                path: list(keys) for path, keys in meta["keys_by_file"].items()
            },
            tp_size=meta["tp"][0],
            tp_rank=meta["tp"][1],
            slot_bytes=meta["slot_bytes"],
            slots=meta["slots"],
            threads=meta["threads"],
            check=check,
            padded_loading_layers=tuple(layers[name] for name in meta["padded_layers"]),
            kinds=meta["kinds"],
            read_bytes=meta["read_bytes"],
            written_bytes=meta["written_bytes"],
            placed=meta["placed"],
            modules=meta["modules"],
            direct=meta["direct"],
            cached=True,
        )
    except (BulkRefused, KeyError, IndexError, TypeError, ValueError) as error:
        _log(
            f"MoE bulk plan cache unusable ({_error_kind(error)}), planning: "
            f"{os.path.basename(path)}"
        )
        return None
    _log(
        f"MoE bulk plan cache hit: {plan.placed} expert tensors, "
        f"{len(plan.extents)} extents, {len(tables) / MIB:.1f} MiB of descriptors "
        f"from {os.path.basename(path)}"
    )
    return plan


def _save_plan(
    path, cache_key, plan, check, param_names, destinations, index_of, layers
):
    """Write the plan and its descriptor tables, atomically, or log why not.

    A cache that cannot be written is not a reason to fail a boot: the plan is
    rebuilt from the headers on every load, this one just slower.
    """
    meta = {
        "version": _CACHE_VERSION,
        "cache_key": cache_key,
        "check": check,
        "files": [spec.path for spec in plan.shards],
        "identities": [list(spec.identity) for spec in plan.shards],
        "data_offsets": [spec.data_offset for spec in plan.shards],
        "key_order": plan.shards[0].key_order if plan.shards else "sorted",
        "keys_by_file": plan.keys_by_file,
        "params": list(param_names),
        "dest_specs": [
            {
                **{name: getattr(rules, name) for name in _DEST_FIELDS},
                "shard_id": shard_id,
                "param": index_of[id(rules.param)],
                "dtype": str(rules.param.dtype),
            }
            for (mapped, shard_id), rules in destinations.items()
        ],
        "padded_layers": sorted(
            name
            for name, layer in layers.items()
            if layer in plan.padded_loading_layers
        ),
        "extents": [
            [
                extent.shard,
                extent.offset,
                extent.physical,
                extent.needed,
                extent.logical,
                extent.keys,
                None,
                None,
                [list(group) for group in extent.groups],
            ]
            for extent in plan.extents
        ],
        "slot_bytes": plan.slot_bytes,
        "slots": plan.slots,
        "threads": plan.threads,
        "tp": [plan.tp_size, plan.tp_rank],
        "direct": plan.direct,
        "kinds": plan.kinds,
        "read_bytes": plan.read_bytes,
        "written_bytes": plan.written_bytes,
        "placed": plan.placed,
        "modules": plan.modules,
    }
    tables = bytearray()
    for extent, entry in zip(plan.extents, meta["extents"]):
        entry[6] = len(tables)
        entry[7] = len(extent.table)
        tables.extend(extent.table)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        blob = json.dumps(meta, separators=(",", ":")).encode()
        temporary = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with open(temporary, "wb") as stream:
            stream.write(_CACHE_MAGIC)
            stream.write(
                _CACHE_HEADER.pack(
                    len(blob), zlib.crc32(blob, zlib.crc32(bytes(tables)))
                )
            )
            stream.write(blob)
            stream.write(tables)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as error:
        _log(
            f"MoE bulk plan cache not written ({_error_kind(error)}): "
            f"{os.path.basename(path)}"
        )


# ---------------------------------------------------------------------------
# The scatter kernel and its host stand-in
# ---------------------------------------------------------------------------

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - Triton ships with the CUDA build
    triton = tl = None
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _scatter_table(staging, destination, table, TILE: tl.constexpr):
        """Apply every descriptor of one group to one parameter's storage.

        Program id 0 walks descriptors, program id 1 the tiles of a row, and the
        row loop walks ``rows`` so a strided tensor costs one descriptor rather
        than one per row. Zero descriptors carry no source: they are the padded
        tail the stock loader resets before it copies.
        """
        word = tl.program_id(0) * 7
        tile = tl.program_id(1)
        kind = tl.load(table + word)
        source = tl.load(table + word + 1)
        target = tl.load(table + word + 2)
        length = tl.load(table + word + 3)
        source_step = tl.load(table + word + 4)
        target_step = tl.load(table + word + 5)
        rows = tl.load(table + word + 6)
        lanes = tile * TILE + tl.arange(0, TILE)
        mask = lanes < length
        out = destination + target + lanes
        for _ in range(rows):
            if kind == 0:
                values = tl.load(staging + source + lanes, mask=mask, other=0)
                tl.store(out, values, mask=mask)
            else:
                tl.store(out, tl.zeros((TILE,), dtype=tl.uint8), mask=mask)
            out += target_step
            source += source_step


def _storage_bytes(param: torch.nn.Parameter) -> torch.Tensor:
    """The parameter's storage as bytes: the coordinate space of a descriptor."""
    storage = param.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=param.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


def _launch_shape(widest: int):
    """Tiles per row and the tile width, from the widest row in a group."""
    tile = 1 << (max(1, widest) - 1).bit_length() >> 1 or 1
    tile = max(64, min(_TILE, tile))
    return tile, -(-widest // tile)


def _scatter_host(
    staging: torch.Tensor, view: torch.Tensor, words, from_: int, count: int
):
    """The descriptor loop, for a CPU destination or a build without Triton."""
    for position in range(from_, from_ + count * _WORDS, _WORDS):
        kind, source, target, length, source_step, target_step, rows = words[
            position : position + _WORDS
        ]
        for _ in range(rows):
            if kind == _ZERO:
                view[target : target + length].zero_()
            else:
                view[target : target + length].copy_(staging[source : source + length])
            target += target_step
            source += source_step


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------


class _Slot:
    """One pinned buffer, its device twin, and the descriptors inside it."""

    def __init__(self, size: int, device: torch.device):
        raw = torch.empty(
            size + ALIGNMENT - 1,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=device.type == "cuda",
        )
        # An aligned view of the allocation, so one extent is one direct request.
        slack = -raw.data_ptr() % ALIGNMENT
        self.raw = raw
        self.host = raw.narrow(0, slack, size)
        self.buffer = (ctypes.c_ubyte * size).from_address(self.host.data_ptr())
        self.staging = (
            torch.empty(size, dtype=torch.uint8, device=device)
            if device.type == "cuda"
            else self.host
        )
        self.event = torch.cuda.Event() if device.type == "cuda" else None

    def fill(self, handle: int, extent: Extent) -> int:
        """Read one extent and append its descriptors, into one buffer.

        Returns the number of requests it took, which is the number a plan with
        few wide extents should barely exceed.
        """
        requests = 0
        with memoryview(self.buffer).cast("B") as memory:
            # A direct request cannot be shorter than a page and cannot cross the
            # end of the file, so the read is bounded by the payload and the last
            # request is allowed to come back short. Everything the descriptors
            # address is inside the payload.
            wanted, position = extent.physical, 0
            while position < extent.needed:
                with memory[position:wanted] as target:
                    placed = os.preadv(handle, [target], extent.offset + position)
                requests += 1
                if not placed:
                    raise OSError(
                        errno.EIO,
                        f"direct read at {extent.offset + position} delivered nothing",
                    )
                position += placed
            memory[extent.physical : extent.transfer] = extent.table
        return requests

    def scatter(self, extent: Extent, views: dict, parameters) -> int:
        """Move this extent to the device and launch what places all of it.

        The copy and the kernels both run on the stream this slot's work belongs
        to, and the event is recorded after them, so a slot cannot be refilled
        until its own reads of the staging buffer are done. That ordering is what
        a copy on one stream and a scatter on another would otherwise break.
        """
        total = extent.transfer
        if self.event is None:
            words = extent.words()
            for _index, offset, count, _widest in extent.groups:
                _scatter_host(
                    self.staging,
                    views[id(parameters[_index])],
                    words,
                    offset // 8,
                    count,
                )
            return 0
        self.staging[:total].copy_(self.host[:total], non_blocking=True)
        launches = 0
        for index, offset, count, widest in extent.groups:
            # Exactly the group's descriptors: _WORDS int64 each, not one word
            # per descriptor, or the kernel reads its neighbours' table slots.
            table = self.staging[
                extent.physical + offset : extent.physical + offset + count * _WORDS * 8
            ].view(torch.int64)
            tile, tiles = _launch_shape(widest)
            _scatter_table[(count, tiles)](
                self.staging, views[id(parameters[index])], table, TILE=tile
            )
            launches += 1
        self.event.record()
        return launches


class BulkLoader:
    """Place a plan while the model's own weight loop runs around it.

    ::

        with BulkLoader(plan, device) as loader:
            for name, tensor in weights:      # the ordinary stream
                model.load_weights(...)

    One manager thread owns the slots and issues the scatters; a bounded pool of
    readers performs the direct requests, so a completed read waits for nothing
    but its turn on the device, and reads are overlapped with the scatters of the
    extents that landed before them. Leaving the context joins both and drains the
    device stream, so a failure raises before any of these destinations can be
    read and a partial placement is loud instead of looking like a tensor nobody
    loaded. ``requests``, ``transfers`` and ``launches`` count what the fast path
    actually did, which is the point of batching it in the first place.
    """

    def __init__(self, plan: BulkPlan, device: torch.device):
        self.plan = plan
        self.device = device
        self.error = None
        self.cancel = threading.Event()
        self.reader_wait = 0.0
        self.transfer_wait = 0.0
        self.launches = 0
        self.transfers = 0
        self.requests = 0
        self.placed = 0
        self.verified = 0
        self.elapsed = 0.0

    @contextmanager
    def load(self):
        stream = None
        if self.device.type == "cuda":
            stream = torch.cuda.Stream(device=self.device)
            # The destinations were allocated on the current stream; do not touch
            # them before whatever is already queued there is done.
            stream.wait_stream(torch.cuda.current_stream(self.device))
        worker = threading.Thread(target=self._run, args=(stream,), name="moe-bulk")
        worker.start()
        try:
            yield self
        except BaseException:
            self.cancel.set()
            raise
        finally:
            worker.join()
        if self.error is not None:
            raise RuntimeError(f"MoE bulk load failed ({self.error})")
        if stream is not None:
            # Order the caller's stream after everything this one wrote, so
            # process_weights_after_loading cannot read a stale destination.
            torch.cuda.current_stream(self.device).wait_stream(stream)
        # The planner already read the padded decision; caching it here keeps the
        # stock loader's lazy property for the layers this plan did not place.
        for layer in self.plan.padded_loading_layers:
            _ = layer.use_padded_loading
        if self.plan.check:
            self._check_slices()
        self.report()

    def report(self) -> None:
        """One line the operator can grep for to confirm the fast path ran."""
        plan = self.plan
        gib = plan.read_bytes / GIB
        message = (
            f"MoE bulk load: {plan.tensors_placed} expert tensors in "
            f"{plan.modules} modules"
            + (" (cached plan)" if plan.cached else "")
            + f", {gib:.3f} GiB in {self.elapsed:.3f} s"
            + (f" ({gib / self.elapsed:.3f} GiB/s), " if self.elapsed else ", ")
            + f"{len(plan.extents)} extents, {self.transfers} reads, "
            f"{self.requests} requests of "
            f"{plan.physical_bytes / GIB:.3f} GiB aligned for "
            f"{gib:.3f} GiB wanted, {plan.keys_per_read():.1f} keys per extent, "
            f"{self.launches} scatter launches, reader wait "
            f"{self.reader_wait:.3f} s, device wait {self.transfer_wait:.3f} s"
        )
        if self.verified:
            message += f", re-checked {self.verified} slices against the stock loader"
        _log(message)

    def _run(self, stream) -> None:
        """The manager: open the shards, read through the pool, scatter as they land."""
        started = time.perf_counter()
        failure = None
        try:
            on_stream = (
                torch.cuda.stream(stream) if stream is not None else nullcontext()
            )
            with torch.inference_mode(), on_stream, ExitStack() as stack:
                self._read_and_scatter(stack)
        except BaseException as error:  # noqa: BLE001 - raised from load()
            failure = error
        # The drain of the device stream is part of what this worker reports, not
        # part of the join: a synchronize that fails while a joined worker says
        # nothing would let postprocessing read destinations the stream had not
        # finished writing. A real read or compute failure keeps the report.
        try:
            self._drain_device_stream(stream, failure)
        except BaseException as error:  # noqa: BLE001 - raised from load()
            # The drain's own failure is only the story when nothing else failed:
            # a read that already broke is the reason this boot stopped.
            if failure is None:
                failure = error
        finally:
            self.elapsed = time.perf_counter() - started
            if failure is not None:
                self.error = _error_kind(failure)

    def _drain_device_stream(self, stream, failure) -> None:
        """Wait for everything this loader queued on its device stream."""
        if stream is None:
            return
        waited = time.perf_counter()
        try:
            stream.synchronize()
        except BaseException as error:  # noqa: BLE001 - reported, or noted
            if failure is not None:
                _log(
                    f"MoE bulk load: the stream drain failed ({_error_kind(error)}) "
                    f"after ({_error_kind(failure)})"
                )
            raise
        finally:
            self.transfer_wait += time.perf_counter() - waited

    def _read_and_scatter(self, stack: ExitStack) -> None:
        """Open the shards the plan reads, then hand the extents to a pump."""
        global _logged_buffered_fallback
        plan = self.plan
        direct = plan.direct
        handles = {}
        for shard in dict.fromkeys(extent.shard for extent in plan.extents):
            spec = plan.shards[shard]
            flags = os.O_RDONLY | (getattr(os, "O_DIRECT", 0) if direct else 0)
            try:
                handle = os.open(spec.path, flags)
            except OSError as error:
                if not (direct and error.errno == errno.EINVAL):
                    raise BulkRefused(f"{spec.path}: {error}") from None
                # Filesystems without O_DIRECT support (tmpfs) reject it at open.
                # Reopen buffered rather than refuse: the requests stay aligned
                # and whole, they just stop bypassing the page cache.
                try:
                    handle = os.open(spec.path, os.O_RDONLY)
                except OSError:
                    raise BulkRefused(f"{spec.path}: {error}") from None
                if not _logged_buffered_fallback:
                    _logged_buffered_fallback = True
                    _log(
                        "MoE bulk load: direct reads unsupported on this "
                        "filesystem, using buffered aligned reads"
                    )
                direct = False
            stack.callback(os.close, handle)
            if _identity_of(spec.path, handle) != spec.identity:
                raise BulkRefused(
                    f"{os.path.basename(spec.path)} changed after planning"
                )
            if not direct and hasattr(os, "posix_fadvise"):
                # A buffered plan reads each shard forward, extent by extent.
                try:
                    os.posix_fadvise(handle, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
            handles[shard] = handle
        views = {id(param): _storage_bytes(param) for param in plan.parameters}
        available = deque(
            _Slot(plan.slot_bytes, self.device) for _ in range(plan.slots)
        )
        if envs.SGLANG_MOE_BULK_FAST_PUMP.get():
            self._pump_slots(handles, available, views)
        else:
            self._pump_futures(handles, available, views)
        for spec in plan.shards:
            if _identity_of(spec.path) != spec.identity:
                raise BulkRefused(
                    f"{os.path.basename(spec.path)} changed during bulk loading"
                )

    def _place(self, slot, extent, views) -> None:
        """Scatter one filled extent, and say which queue its slot goes back on.

        The scatter answers with the kernel launches it made; they have to be
        counted, not collapsed to a boolean, and the slot recycles only once its
        event (recorded after the last launch) retires.
        """
        self.placed += extent.logical
        self.launches += slot.scatter(extent, views, self.plan.parameters)
        if slot.event is None:
            return None
        return slot

    def _pump_futures(self, handles, available, views) -> None:
        """The reader pool: one future per extent, scattered as they land."""
        plan = self.plan
        todo, inflight, pending = deque(plan.extents), deque(), {}
        error = None
        with ThreadPoolExecutor(
            max_workers=plan.threads, thread_name_prefix="moe-bulk-read"
        ) as readers:
            while (todo or pending or inflight) and not self.cancel.is_set():
                while inflight and inflight[0].event.query():
                    available.append(inflight.popleft())
                while todo and available and error is None:
                    slot, extent = available.popleft(), todo.popleft()
                    self.transfers += 1
                    pending[
                        readers.submit(slot.fill, handles[extent.shard], extent)
                    ] = (slot, extent)
                if not pending:
                    if error is not None:
                        break  # drain what was submitted, then report
                    continue
                waited = time.perf_counter()
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                self.reader_wait += time.perf_counter() - waited
                for future in ready:
                    slot, extent = pending.pop(future)
                    try:
                        self.requests += future.result()
                    except (
                        BaseException
                    ) as failure:  # noqa: BLE001 - raised from load()
                        # Stop submitting, but still place everything that did
                        # come back: the abort must be loud, and it must be the
                        # *first* failure, not whichever thread lost last.
                        available.append(slot)
                        if error is None:
                            error = failure
                        continue
                    if self._place(slot, extent, views):
                        inflight.append(slot)
                    else:
                        available.append(slot)
            self._drain(inflight)
            if error is not None:
                raise error

    def _pump_slots(self, handles, available, views) -> None:
        """Plain reader threads with slot queues, one hand-off per extent.

        A future per extent costs a lock and a wake-up each, and a ModelOpt
        checkpoint is several thousand small extents: the reads and the scatters
        of the extents that landed before them are what the threads exist to
        overlap, so the hand-off itself is the part worth removing.
        """
        plan = self.plan
        work, done = queue.Queue(), queue.Queue()

        def reader() -> None:
            while True:
                item = work.get()
                if item is None:
                    return
                handle, slot, extent = item
                if self.cancel.is_set():
                    # Never filled. The slot goes back empty: scattering it would
                    # copy whatever the previous extent left in the buffer and call
                    # that a weight.
                    done.put((slot, extent, _READ_SKIPPED))
                    continue
                try:
                    done.put((slot, extent, slot.fill(handle, extent)))
                except BaseException as failure:  # noqa: BLE001 - raised from load()
                    done.put((slot, extent, failure))

        workers = [
            threading.Thread(target=reader, name=f"moe-bulk-read-{index}", daemon=True)
            for index in range(plan.threads)
        ]
        for thread in workers:
            thread.start()
        todo, inflight = deque(plan.extents), deque()
        error, outstanding = None, 0
        try:
            while (todo or outstanding) and not self.cancel.is_set():
                if error is not None and not outstanding:
                    # The first failure is in hand and no reader can still answer.
                    # Walking the rest of the todo list would spin here forever on
                    # a device that is not going to deliver, and it would not be
                    # the error anybody needs to read.
                    break
                while inflight and inflight[0].event.query():
                    available.append(inflight.popleft())
                if todo and not available and not outstanding and inflight:
                    # Nothing is left to wait on but the device: the oldest
                    # scatter has to retire before another read has a slot.
                    slot = inflight.popleft()
                    waited = time.perf_counter()
                    slot.event.synchronize()
                    self.transfer_wait += time.perf_counter() - waited
                    available.append(slot)
                while todo and available and error is None:
                    slot, extent = available.popleft(), todo.popleft()
                    self.transfers += 1
                    work.put((handles[extent.shard], slot, extent))
                    outstanding += 1
                if outstanding:
                    waited = time.perf_counter()
                    ready = [done.get()]
                    self.reader_wait += time.perf_counter() - waited
                    while True:
                        try:
                            ready.append(done.get_nowait())
                        except queue.Empty:
                            break
                    for slot, extent, result in ready:
                        outstanding -= 1
                        if isinstance(result, BaseException):
                            available.append(slot)
                            if error is None:
                                error = result
                            continue
                        if result is _READ_SKIPPED:
                            available.append(slot)
                            continue
                        self.requests += result
                        if self._place(slot, extent, views):
                            inflight.append(slot)
                        else:
                            available.append(slot)
            self._drain(inflight)
            if error is not None:
                raise error
        finally:
            for _ in workers:
                work.put(None)
            for thread in workers:
                thread.join()

    def _drain(self, inflight) -> None:
        """Wait for the scatters still on the stream before reporting a failure."""
        if inflight:
            waited = time.perf_counter()
            for slot in inflight:
                slot.event.synchronize()
            self.transfer_wait += time.perf_counter() - waited

    def _check_slices(self) -> None:
        """Re-place sampled keys through the stock loader and compare bytes.

        Catches a region derived from the wrong rule, a destination whose storage
        was replaced after planning, and a plan applied to another checkpoint. The
        evidence is the bytes the stock path would have written there, including
        the reset a padded destination gets before the copy.
        """
        wanted = max(1, self.plan.check)
        step = max(1, len(self.plan.live) // wanted)
        for item in self.plan.live[::step][:wanted]:
            self._check_one(item)
            self.verified += 1

    def _check_one(self, item: TensorLoad) -> None:
        with safe_open(item.path_of(self.plan), framework="pt") as handle:
            loaded = handle.get_tensor(item.key)
        rules = item.destination
        param = rules.param
        region = rules.place(
            tuple(loaded.shape), loaded.dtype, item.expert_id, item.region.source
        )
        if (region.target, region.written) != (
            item.region.target,
            item.region.written,
        ):
            raise RuntimeError(
                f"bulk placement of {item.key} no longer matches where the stock "
                "loader would put it"
            )
        # The stock loader, onto a clone of the destination's storage: whatever it
        # writes at these offsets is what the bulk path should have written.
        clone = torch.zeros(
            param.untyped_storage().nbytes(), dtype=torch.uint8, device=param.device
        ).untyped_storage()
        view = torch.empty(0, dtype=param.dtype, device=param.device).set_(
            clone, param.data.storage_offset(), param.data.shape, param.data.stride()
        )
        rules.layer.weight_loader(
            _Scratch(param, view),
            loaded,
            item.parameter,
            item.source_shard_id,
            item.expert_id,
        )
        placed = _storage_bytes(param)
        window = placed[region.target : region.target + region.written]
        want = clone_bytes(clone, param.device)[
            region.target : region.target + region.written
        ]
        if not torch.equal(want, window):
            raise RuntimeError(
                f"bulk placement of {item.key} differs from the stock loader's at "
                "the same destination"
            )


class _Scratch:
    """A parameter whose storage is the caller's clone, for the check pass."""

    def __init__(self, param: torch.nn.Parameter, data: torch.Tensor):
        self._param = param
        self.data = data

    def __getattr__(self, name):
        return getattr(self._param, name)


def clone_bytes(storage, device="cpu") -> torch.Tensor:
    """A byte view of one storage, on the device that storage lives on."""
    return torch.empty(0, dtype=torch.uint8, device=device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


def _error_kind(error) -> str:
    if isinstance(error, OSError):
        return f"{type(error).__name__}, errno {error.errno}"
    if isinstance(error, BulkRefused):
        return f"refused: {error}"
    return type(error).__name__
