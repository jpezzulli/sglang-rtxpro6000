# SPDX-License-Identifier: Apache-2.0
"""Experimental direct fill of an existing pinned host PLE table from a
safetensors shard.

The maintained Flash-Next RAM PLE route hands the table shards to the CPU
safetensors reader, which materializes every row tensor before the model copies
it into the already-pinned host table. This prototype skips that copy chain: it
parses the shard header, and when every tensor in the file is a FP8 PLE row
range that maps byte-for-byte into the destination table, it reads the data
section straight into the pinned rows with O_DIRECT, so the table rows do not
transit a temporary tensor and the page cache. A file that is not pure in that
sense (Orca's 00009 holds a BF16 weight scale next to FP8 rows) goes to the
stock reader by design. Once a pure file has been selected for direct loading,
a failure is an error, not a fallback: no O_DIRECT, an open/pread failure, or a
short read raises with the file and the underlying error, instead of quietly
re-reading through the buffered path.

The destination table outlives the load (the model owns the registration); the
views returned here are windows into it, so the caller's loaded-key accounting
is unchanged: the existing placement code copies a destination view onto its own
rows and records the key like any other reader's tensor.

The second half of this module is the independently selectable early read
(``SGLANG_PLE_EARLY_READ=1``): the scheduler entry hands the checkpoint to one
reader thread, which plans the table, maps it once and streams its rows into that
mapping while the launch sets up CUDA, builds the model and reads the target
weights, and the model's pinned-table allocation takes the mapping as its own
storage -- waiting for the plan and the mapping only, so the read overlaps the
target weights instead of holding the model build, and without page-locking it,
so the registration waits until the rows are in place. The completion handoff is taken where
the rows are first consumed, so no gather reads a row that is still arriving.
Selection there is by logical key rather than by file purity: a mixed shard's
rows come from the early read and only its unrelated tensors, named, are read by
the loader (``plan_shard`` / ``read_residual_keys``), so no shard's payload is
opened twice.
"""

from __future__ import annotations

import ctypes
import errno
import json
import logging
import mmap
import os
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple

import torch

logger = logging.getLogger(__name__)

# O_DIRECT requires the file offset, buffer address and length to be multiples
# of the device block size; 4096 covers every Linux filesystem we run on, at
# the cost of reading at most a page of neighbor data per range edge.
_ALIGNMENT = 4096
# Reusable page-aligned bounce buffer; also the largest direct read issued, and
# the size of one early-read extent.
_CHUNK = 8 << 20
_MAX_HEADER = 100 << 20

# The maintained profile stores the PLE table as FP8 e4m3; any other storage
# dtype (including a BF16 table or a mixed shard's scale) is not pure and is
# declined before selection, so it stays on the stock reader.
_DTYPE = torch.float8_e4m3fn

# Kept as a module attribute so tests can simulate a platform without
# direct I/O.
_O_DIRECT = getattr(os, "O_DIRECT", None)


def _round_alignment(size: int) -> int:
    return (size + _ALIGNMENT - 1) & ~(_ALIGNMENT - 1)


def _enabled(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in ("1", "true", "on", "yes")


def direct_fill_enabled() -> bool:
    """Opt-in for the experimental direct-fill route (default off)."""
    return _enabled(os.environ.get("SGLANG_PLE_DIRECT_FILL"))


def read_header(path: str) -> Tuple[Dict, int]:
    """Parse a safetensors header. Returns (entries, data section start).

    Raises ValueError for anything that is not a readable safetensors header.
    """
    try:
        with open(path, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            if not 0 < size < _MAX_HEADER:
                raise ValueError(size)
            header = json.loads(f.read(size))
    except (OSError, ValueError, struct.error) as exc:
        raise ValueError(f"unreadable safetensors header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header in {path}")
    return header, 8 + size


def plan_shard(
    path: str,
    destination_for: Callable[[str, torch.dtype, Tuple[int, ...]], Optional[object]],
) -> Optional[Tuple[List[Tuple[str, int, int, torch.Tensor]], List[str]]]:
    """Split a shard into FP8 PLE rows with destinations, and the tensors beside them.

    Non-mutating: only the header and the destination map are consulted, no weight
    bytes are read. Returns ``(rows, residual)``, where ``rows`` are the
    ``(key, file offset, byte count, destination)`` entries of every tensor this
    model stores as straight table bytes and ``residual`` names the file's other
    tensors -- a scale, an expert, a row of another table, a row of this table
    outside this rank's window. None declines the file whole: an unreadable or
    truncated header, metadata that is not a string map, no PLE row at all, or a
    row this model places somewhere a straight byte copy cannot go.
    """
    try:
        header, data_start = read_header(path)
        file_size = os.path.getsize(path)
    except (OSError, ValueError):
        return None
    rows: List[Tuple[str, int, int, torch.Tensor]] = []
    residual: List[str] = []
    for key, entry in header.items():
        if key == "__metadata__":
            if not isinstance(entry, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in entry.items()
            ):
                return None
            continue
        if not isinstance(entry, dict):
            return None  # not a tensor entry at all: not a file to select
        dtype_name = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if (
            dtype_name != "F8_E4M3"
            or not isinstance(shape, list)
            or len(shape) != 2
            or not all(isinstance(d, int) and d > 0 for d in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and o >= 0 for o in offsets)
        ):
            residual.append(key)  # a scale, an expert, anything that is not a row
            continue
        start, end = offsets
        dest = destination_for(key, _DTYPE, tuple(shape))
        if dest is None:
            residual.append(key)  # a row this model keeps off the table
            continue
        if (
            dest.dtype != _DTYPE
            or tuple(dest.shape) != tuple(shape)
            or not dest.is_contiguous()
            or end - start != shape[0] * shape[1]  # e4m3 itemsize is one byte
            or data_start + end > file_size
        ):
            return None
        rows.append((key, data_start + start, end - start, dest))
    if not rows:
        return None
    rows.sort(key=lambda item: item[1])
    return rows, residual


def plan_direct_fill(
    path: str,
    destination_for: Callable[[str, torch.dtype, Tuple[int, ...]], Optional[object]],
) -> Optional[List[Tuple[str, int, int, torch.Tensor]]]:
    """Plan a byte-exact direct fill of one shard, or None when the file is
    not pure FP8 PLE rows with a straight-byte-copy destination.

    Non-mutating: only the header and the destination map are consulted, no
    weight bytes are read, so callers can classify a file before deciding
    which reader the preceding files still pending deserve.

    ``destination_for(key, dtype, shape)`` returns the contiguous destination
    tensor the checkpoint bytes for ``key`` map to (same dtype and shape), or
    None when the placement is not a straight byte copy. Every tensor key in
    the file must have a destination, so a shard holding a scale or any other
    tensor is declined whole (see ``plan_shard`` for the split itself). The
    checkpoint's ``__metadata__`` entry (Orca declares ``{"format": "pt"}``) is
    not a tensor and is skipped; metadata that is not a string map is not a
    valid safetensors file and declines too. An unreadable or truncated header
    declines the same way: selection is by content, failures after selection
    are errors.
    """
    planned = plan_shard(path, destination_for)
    if planned is None or planned[1]:
        return None
    return planned[0]


def _pread_aligned(
    fd: int, buf: memoryview, count: int, offset: int, file_size: int
) -> int:
    """Read ``count`` aligned bytes at ``offset``; returns bytes read.

    A short tail is only tolerated at the end of the file; an unaligned tail
    beyond EOF simply is not there, and the caller still verifies that the
    full tensor range was read.
    """
    done = 0
    while done < count:
        n = os.preadv(fd, [buf[done:count]], offset + done)
        if n <= 0:
            if offset + done >= file_size:
                break
            raise OSError(errno.EIO, "short safetensors read")
        done += n
        if offset + done >= file_size:
            break
    return done


def direct_fill(path: str, plan, stats: Optional[dict] = None) -> None:
    """Apply a planned direct fill; raises when the selected read fails.

    A selected pure shard is an error if direct I/O cannot be performed (no
    O_DIRECT support, a refusing open or read, a short read, or bounce-buffer
    setup that fails), with the file named in the exception: the operator
    chose this route and must see why it broke, rather than a silent retry
    through the buffered reader.
    """
    if not plan:
        return
    o_direct = _O_DIRECT
    if o_direct is None:
        raise RuntimeError(
            f"PLE direct load of {path} selected, but O_DIRECT is unsupported here"
        )
    try:
        file_size = os.path.getsize(path)
        mm = memoryview(mmap.mmap(-1, _CHUNK))
    except OSError as exc:
        raise OSError(
            exc.errno, f"PLE direct load of {path} cannot set up: {exc}"
        ) from exc
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | o_direct)
        for key, file_start, nbytes, dest in plan:
            dest_view = memoryview(dest.view(torch.uint8).reshape(-1).numpy())
            pos = 0
            while pos < nbytes:
                file_pos = file_start + pos
                aligned_pos = file_pos - (file_pos % _ALIGNMENT)
                want = min(nbytes - pos, _CHUNK - _ALIGNMENT)
                count = (want + (file_pos - aligned_pos) + _ALIGNMENT - 1) & ~(
                    _ALIGNMENT - 1
                )
                buf = mm[:count]
                read = _pread_aligned(fd, buf, count, aligned_pos, file_size)
                lo = max(file_pos, aligned_pos)
                hi = min(file_pos + want, aligned_pos + read)
                if hi <= lo:
                    raise OSError(errno.EIO, f"{key}: no bytes at {file_pos}")
                dest_view[lo - file_start : hi - file_start] = buf[
                    lo - aligned_pos : hi - aligned_pos
                ]
                if hi < file_pos + want and hi < file_start + nbytes:
                    raise OSError(errno.EIO, f"{key}: short read at {file_pos}")
                pos += hi - file_pos
    except (OSError, TypeError, ValueError, BufferError) as exc:
        # open/pread failures, short reads, and an invalid destination (a
        # mapping that went bad between classify and fill): a selected file
        # fails with its name and the underlying error, it is not retried.
        raise OSError(
            getattr(exc, "errno", None) or errno.EIO,
            f"PLE direct load of {path} failed: {exc}",
        ) from exc
    finally:
        if fd is not None:
            os.close(fd)
        mm.release()
    if stats is not None:
        stats["bytes"] = stats.get("bytes", 0) + sum(n for _, _, n, _ in plan)
        stats["files"] = stats.get("files", 0) + 1


def fill_shard(
    path: str,
    destination_for: Callable[[str, torch.dtype, Tuple[int, ...]], Optional[object]],
    stats: Optional[dict] = None,
) -> Optional[List[Tuple[str, torch.Tensor]]]:
    """Plan and directly fill one shard in place.

    Returns the (key, destination view) pairs, or None when the file is not
    pure (and belongs on the stock reader). A pure file whose selected direct
    read fails raises with the file and the underlying error.
    """
    plan = plan_direct_fill(path, destination_for)
    if plan is None:
        return None
    direct_fill(path, plan, stats)
    return [(key, dest) for key, _, _, dest in plan]


# ---------------------------------------------------------------------------
# Early in-process read of the host PLE rows (SGLANG_PLE_EARLY_READ=1)
#
# Ported from Hyperburst v6 normal: donor
# https://github.com/aiueo52/sglang-rtxpro6000 at v6 pin
# 31d982ca5e5252ea49348dabae8688f663aa30fb, whose in-process anon-mmap PLE
# reader is commit a1c213c4c15b8e10bcf3697ada90f2efba97d1f6.
# Copyright 2026 aiueo52 and contributors, Apache License 2.0.
#
# The port keeps the donor's read: one shared list of 8 MiB extents over every
# planned row range, sorted by (file, offset) and pulled off one cursor by the
# workers, each holding one page-aligned bounce buffer and landing its bytes with
# libc memcpy through ctypes -- a ctypes call releases the GIL, the memoryview
# slice assignment this replaces did not, and the launch's own threads are the
# ones that paid for it. Each file is read its own way, though: a shard that
# asked for the page cache, or refused direct I/O at its open or at its first
# read, has its payload pread straight into the mapping, with no bounce and no
# copy, and the refused extent is not bounced either.
#
# What the port drops is what the candidate startup path does not have: the
# prefork/launcher process, the memfd handoff, the plan cache and the THP variants.
#
# Ordering, because three parties touch the same pages:
#   1. start_early_read() hands the checkpoint to a reader thread, which plans the
#      table and maps it -- once, there -- and starts filling it, so the scheduler
#      entry returns while the index and the shard headers are still being read;
#   2. claim_early_table() hands that one mapping to the pinned-table allocation
#      as its own storage, without waiting, so the rows keep streaming while the
#      target weights load. Page-locking a table whose rows are still arriving
#      would pin bytes that are on their way, so the PORTABLE|MAPPED registration
#      and its device alias move to the model's post-load hook (see
#      qwen4_exp.Qwen4ExpPinnedHostEmbedding._register_host_table), which runs
#      after the barrier below and after any ordinary read that has to refill
#      rows this one did not place;
#   3. finish_early_read() is the completion barrier, taken once at the entry of
#      the host-RAM run (before any file's reader is chosen, so a declined file
#      cannot have its rows overwritten mid-read), again by anything that places a
#      row, and again from the model's post-load hook. No gather can read a row
#      that is still arriving, and the post-load registration above lands at the
#      same point, so the table is page-locked before graph capture and before
#      the HiCache host pool pins its own buffers.
# The mapping is never replaced: a claim that does not fit aborts the read and
# releases this mapping, and the table then goes the ordinary route.
# ---------------------------------------------------------------------------

_EARLY_INDEX = "model.safetensors.index.json"
_EARLY_CONFIG = "config.json"
_EARLY_KEY = re.compile(r"^(.*)\.ngram_embedding\.shard_(\d+)\.weight$")
_EARLY_ARCH = "Qwen4ExpForConditionalGeneration"
# The one load route that consumes an adopted table: the host-RAM branch of
# DefaultModelLoader, reached under --load-format fastsafetensors. Another route
# (a bulk or residual reader) has to call claim_early_table itself to get it.
_EARLY_LOAD_FORMAT = "fastsafetensors"
# Slack over the checkpoint extent, so a table whose padded vocabulary has more
# rows than the checkpoint holds can still take the mapping. The padding rows are
# never written and read as the zeros they are.
_EARLY_TAIL = 2 << 20
# A read that has not finished by now is not going to finish usefully.
_EARLY_WAIT_S = 900.0


def early_read_enabled(environ: Mapping = os.environ) -> bool:
    """Opt-in for the early in-process PLE row read (default off)."""
    return _enabled(environ.get("SGLANG_PLE_EARLY_READ"))


class EarlyReadError(ValueError):
    """A checkpoint with no early-readable host PLE table, with the reason."""


class _Aborted(Exception):
    """The read was given up on and its mapping is on its way out."""


def _early_reason(exc: BaseException) -> str:
    reason = type(exc).__name__
    if isinstance(exc, OSError) and exc.errno is not None:
        reason += " " + errno.errorcode.get(exc.errno, "UNKNOWN")
    return f"{reason}: {exc}"


def _early_plan(
    model_dir: str,
) -> Tuple[Dict[str, object], Dict[str, List[Tuple[str, int, int, int]]]]:
    """Table layout and per-file row ranges of a checkpoint's PLE row tensors.

    Selection is by logical key -- the index's weight_map plus each file's own
    header -- not by file purity: the rows of a mixed shard (real Orca's 00009
    carries 4.1 GiB of the table beside its BF16 ``weight_scale``) are read by this
    plan and the unrelated bytes beside them simply are not, so no shard is opened
    a second time for them. Returns ``(table, files)``, with ``table`` the
    destination layout (rows, dim, dtype, bytes, mapping size) and ``files`` the
    (key, file offset, byte count, destination row) ranges of each shard file,
    keyed by realpath.

    Raises EarlyReadError for a checkpoint that does not hold one complete,
    uniform set of FP8 n-gram row tensors: the caller then starts no read at all.
    """
    try:
        with open(os.path.join(model_dir, _EARLY_INDEX), "rb") as handle:
            weight_map = json.load(handle)["weight_map"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EarlyReadError(f"unreadable checkpoint index: {exc}") from exc
    if not isinstance(weight_map, dict):
        raise EarlyReadError("checkpoint index holds no weight map")

    prefixes: Set[str] = set()
    by_file: Dict[str, List[Tuple[str, int]]] = {}
    for key, name in weight_map.items():
        match = _EARLY_KEY.fullmatch(key) if isinstance(key, str) else None
        if match is None or not isinstance(name, str):
            continue
        prefixes.add(match.group(1))
        by_file.setdefault(name, []).append((key, int(match.group(2))))
    if not prefixes:
        raise EarlyReadError("no n-gram shard keys")
    if len(prefixes) > 1:
        raise EarlyReadError("more than one n-gram table")
    prefix = next(iter(prefixes))
    if "/" in prefix or "\\" in prefix:
        raise EarlyReadError("invalid n-gram key")

    shards: Dict[int, Tuple[str, str, int, int, int]] = {}
    dim: Optional[int] = None
    for name, keys in by_file.items():
        parts = name.replace("\\", "/").split("/")
        if not name or os.path.isabs(name) or ".." in parts:
            raise EarlyReadError(f"invalid shard file {name}")
        path = os.path.join(model_dir, *parts)
        try:
            header, data_start = read_header(path)
            file_size = os.path.getsize(path)
        except (ValueError, OSError) as exc:
            raise EarlyReadError(str(exc)) from exc
        for key, idx in keys:
            entry = header.get(key)
            if not isinstance(entry, dict) or idx in shards:
                raise EarlyReadError(f"invalid n-gram tensor {key}")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if (
                # FP8 e4m3 only, the maintained table dtype: one byte per element.
                entry.get("dtype") != "F8_E4M3"
                or not isinstance(shape, list)
                or len(shape) != 2
                or not all(isinstance(d, int) and d > 0 for d in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(o, int) and o >= 0 for o in offsets)
            ):
                raise EarlyReadError(f"invalid n-gram tensor {key}")
            rows, width = shape
            start, end = offsets
            if end - start != rows * width or data_start + end > file_size:
                raise EarlyReadError(f"truncated n-gram tensor {key}")
            if dim is None:
                dim = width
            elif width != dim:
                raise EarlyReadError("n-gram shards disagree on row width")
            shards[idx] = (
                os.path.realpath(path),
                key,
                data_start + start,
                end - start,
                rows,
            )

    count = len(shards)
    if count == 0 or sorted(shards) != list(range(count)):
        raise EarlyReadError("n-gram shard indices are not contiguous")
    shard_rows = shards[0][4]
    if any(shards[i][4] != shard_rows for i in range(count - 1)) or (
        shards[count - 1][4] > shard_rows
    ):
        raise EarlyReadError("n-gram shards do not have uniform row counts")
    assert dim is not None
    rows = (count - 1) * shard_rows + shards[count - 1][4]
    extent = rows * dim
    table: Dict[str, object] = {
        "prefix": prefix,
        "shards": count,
        "shard_rows": shard_rows,
        "rows": rows,
        "dim": dim,
        "dtype": _DTYPE,
        "bytes": extent,
        "map_bytes": extent + _EARLY_TAIL,
    }
    files: Dict[str, List[Tuple[str, int, int, int]]] = {}
    for idx, (path, key, file_start, nbytes, n_rows) in shards.items():
        files.setdefault(path, []).append((key, file_start, nbytes, idx * shard_rows))
    return table, files


def _pread_into(view: memoryview, fd: int, dst: int, src: int, length: int) -> None:
    """Buffered (page cache) read of one tensor range into the mapping."""
    done = 0
    while done < length:
        n = os.preadv(fd, [view[dst + done : dst + length]], src + done)
        if n <= 0:
            raise OSError(errno.EIO, "short safetensors read")
        done += n


def _load_memcpy():
    """libc memcpy. A ctypes call releases the GIL for the copy; a memoryview
    slice assignment holds it, and the whole startup pays in stalls."""
    libc = ctypes.CDLL(None)
    fn = libc.memcpy
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_void_p
    return fn


def _buffer_addr(buf) -> int:
    """Base address of a mapping, without copying or owning an export."""
    ref = ctypes.c_char.from_buffer(buf)
    addr = ctypes.addressof(ref)
    del ref
    return addr


class _ExtentSink:
    """Where one extent lands: the final table mapping, plus this worker's bounce.

    One per worker. The bounce belongs to the worker that uses it and is only
    allocated when some file actually reads direct, so a buffered extent stays
    what it is: one positional read of exactly the payload, with no bounce and
    no copy.
    """

    def __init__(self, mm: mmap.mmap, base: int, memcpy) -> None:
        self.view = memoryview(mm)
        self.addr = base
        self.memcpy = memcpy
        self.bounce: Optional[mmap.mmap] = None
        self.bounce_view: Optional[memoryview] = None
        self.bounce_addr = 0

    def bounce_pair(self):
        if self.bounce is None:
            self.bounce = mmap.mmap(-1, _CHUNK + 2 * _ALIGNMENT)
            self.bounce_view = memoryview(self.bounce)
            self.bounce_addr = _buffer_addr(self.bounce)
        return self.bounce_view, self.bounce_addr

    def close(self) -> None:
        # Release the export before the mapping, or the close is refused.
        if self.bounce_view is not None:
            self.bounce_view.release()
        if self.bounce is not None:
            self.bounce.close()
        self.view.release()


# What a filesystem says when it will not do direct I/O at all, or not for this
# file: either way that one shard goes to the page cache and the read goes on.
_REFUSALS = (errno.EINVAL, errno.EOPNOTSUPP)


class _ShardSource:
    """One shard file of the early read, landing its own extents.

    O_DIRECT when the launch asked for it and the filesystem takes it. A refusal
    at open settles the file to the page cache before its first extent, and a
    refusal at the first read settles it and the same extent is read buffered,
    so no extent of a refused file is ever bounced or memcpy'd. Every range is a
    pread, so the workers share one fd and no seek.
    """

    def __init__(self, path: str, direct: bool) -> None:
        self.path = path
        self.fd = None
        self.fell_back = False
        # A fallback that could not be completed: every later read of this file is
        # this failure, not another attempt over a descriptor that is gone.
        self.error: Optional[OSError] = None
        self.file_size = os.path.getsize(path)
        self.direct = bool(direct and _O_DIRECT is not None)
        # A source's mode is settled at its first read, and published under
        # _probe: no worker can see a half-swapped fd or a mode that changes
        # under it.
        self.probed = not self.direct
        self._probe = threading.Lock()
        try:
            self._open()
        except OSError as exc:
            if not self.direct or exc.errno not in _REFUSALS:
                raise
            self._to_buffered(exc)

    def _open(self) -> None:
        self.fd = os.open(self.path, os.O_RDONLY | (_O_DIRECT if self.direct else 0))

    def _to_buffered(self, exc: OSError) -> None:
        """Put this file on the page cache, and publish it only once it can read.

        The direct descriptor is given up whether or not the buffered one opens (a
        leaked fd would outlive both), but the settled mode and its descriptor are
        published together, after the reopen worked: a reader that gets past the
        probe gate must never find an fd that is not there yet. A reopen that
        fails leaves the source broken and says so, so the read dies on that error
        instead of trying direct again over a cleared descriptor.
        """
        old, self.fd = self.fd, None
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except OSError as reopen:
            self.error = reopen
            raise
        finally:
            if old is not None:
                os.close(old)
        self.fd = fd
        self.direct = False
        # Settled from this extent onward: buffered, no bounce, no copy.
        self.probed = True
        self.fell_back = True
        logger.info(
            "PLE early read of %s falls back to the page cache: %s",
            os.path.basename(self.path),
            exc,
        )

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def read_extent(self, sink: _ExtentSink, dst: int, src: int, length: int) -> None:
        """Land one extent of this file at ``dst``, this file's own way.

        Direct: an aligned read into the worker's bounce and libc memcpy into the
        table (both release the GIL). Buffered: exactly the payload, pread
        straight into the final mapping.
        """
        if self.error is not None:
            raise self.error
        if not self.probed:
            with self._probe:
                if self.error is not None:
                    raise self.error
                if not self.probed:
                    try:
                        self._direct(sink, dst, src, length)
                    except OSError as exc:
                        if exc.errno not in _REFUSALS:
                            raise
                        # Publishes the settled descriptor with the mode, or fails.
                        self._to_buffered(exc)
                        self._buffered(sink, dst, src, length)
                    else:
                        # A direct read that worked settles the mode. Without this
                        # the gate stays open for the rest of the read and every
                        # later extent of this one shard is serialised behind a
                        # lock that has nothing left to protect.
                        self.probed = True
                    return
        if self.direct:
            self._direct(sink, dst, src, length)
        else:
            self._buffered(sink, dst, src, length)

    def _buffered(self, sink: _ExtentSink, dst: int, src: int, length: int) -> None:
        _pread_into(sink.view, self.fd, dst, src, length)

    def _direct(self, sink: _ExtentSink, dst: int, src: int, length: int) -> None:
        bounce, bounce_addr = sink.bounce_pair()
        lo = src & ~(_ALIGNMENT - 1)
        lead = src - lo
        with bounce[: _round_alignment(lead + length)] as view:
            self._pread(view, lo, lead + length)
        sink.memcpy(sink.addr + dst, bounce_addr + lead, length)

    def _pread(self, view: memoryview, start: int, required: int) -> None:
        """Read the aligned range ``[start, start + len(view))`` into ``view``.

        ``required`` payload bytes have to be there: only the aligned tail slop
        that is past the end of the file may come back short, and a read that
        reaches the known end of the file stops there (the same EOF rule
        ``_pread_aligned`` uses on the serial route) rather than asking again: the
        answer at that offset is not reliably a clean zero, and an unaligned tail
        retry on a direct descriptor comes back as EINVAL, which looks exactly
        like a filesystem that has stopped supporting direct I/O. Once the mode is
        settled, a direct refusal is an I/O error rather than a fallback: the
        filesystem has already been given its chance to say no.
        """
        done = 0
        while done < len(view):
            n = os.preadv(self.fd, [view[done:]], start + done)
            if n <= 0:
                if start + done >= self.file_size:
                    break
                raise OSError(errno.EIO, "short safetensors read")
            done += n
            if start + done >= self.file_size:
                break
        if done < required:
            raise OSError(errno.EIO, "short safetensors read")


def _close_mapping(mm: mmap.mmap) -> None:
    """Close a mapping nobody adopted. A view the collector has not gotten to is
    worth less than a startup that dies over it: this read is already given up on,
    so its rows go the ordinary route and the pages stay until the process ends."""
    try:
        mm.close()
    except BufferError:
        pass


class EarlyPleReader:
    """One background read of a checkpoint's PLE rows into one host mapping.

    Everything the read needs is made on its own thread -- the plan from the
    checkpoint index, the one mapping, the worker start -- so the scheduler entry
    that constructs this returns while the plan is still being read. Two points
    are published, and only the first one is waited for: ``_ready`` says the
    table layout and the mapping exist and a claim can take them (the payload may
    still be arriving), ``_done`` says the payload settled.

    There is never a second mapping: a claim that does not fit, a plan that
    cannot be made, and any other give-up settle the workers and release the one
    mapping (or never make it at all), so a startup that cannot use the early
    read does not also pay for the table it is about to map itself. After a claim
    the mapping *is* the model's table, so a read that breaks afterwards leaves
    the rows uncovered for the loader to read rather than failing the startup,
    and a table that is already somebody's tensor is never unmapped underneath it
    (see ``detach_early_table``).

    The rows are streamed by ``_read_extents``: one shared extent cursor, one
    bounded bounce buffer and one libc memcpy per worker, each shard read its own
    way (see the port note above).
    """

    def __init__(self, model_dir: str, environ: Mapping = os.environ) -> None:
        self._model_dir = model_dir
        self._direct = _enabled(environ.get("SGLANG_PLE_EARLY_DIRECT", "1"))
        try:
            threads = int(environ.get("SGLANG_PLE_EARLY_THREADS", "8"))
        except (TypeError, ValueError):
            threads = 8
        self._threads = max(1, min(16, threads))
        # Filled in on the thread, under _lock, together with _ready.
        self.table: Dict[str, object] = {}
        self._files: Dict[str, List[Tuple[str, int, int, int]]] = {}
        self._mm: Optional[mmap.mmap] = None
        self._raw: Optional[torch.Tensor] = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._done = threading.Event()
        self._abort = threading.Event()
        self._ranges: Dict[str, Set[Tuple[str, int, int, int]]] = {}
        self._info: Dict[str, object] = {"ok": False, "reason": "read did not finish"}
        self._ended = False
        self._claimed = False
        self._give_up = False
        self._keep_mapping = False
        self._direct_used = False
        self._thread = threading.Thread(
            target=self._run, name="ple-early-read", daemon=True
        )
        self._thread.start()

    @property
    def info(self) -> Dict[str, object]:
        return self._info

    @property
    def base(self) -> int:
        """Address the covered destinations are relative to."""
        return self._raw.data_ptr()

    @property
    def mapping(self) -> Optional[mmap.mmap]:
        return self._mm

    def wait_ready(self, timeout_s: float = _EARLY_WAIT_S) -> bool:
        """True when the table layout and the mapping are published (payload may
        still be arriving); False when they never were and ``info`` says why."""
        return self._ready.wait(timeout_s)

    def _planned(self, table, files) -> None:
        """Map the table once and publish the layout: a claim can be taken now."""
        self._mm = mmap.mmap(
            -1,
            int(table["map_bytes"]),
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        try:
            self._raw = torch.frombuffer(self._mm, dtype=torch.uint8)
        except Exception:
            _close_mapping(self._mm)
            self._mm = None
            raise
        with self._lock:
            self.table = table
            self._files = files
            self._info = dict(
                self._info,
                shards=table["shards"],
                bytes=table["bytes"],
            )
        self._ready.set()

    def _settle(
        self,
        table: Dict[str, object],
        ok: bool,
        reason: str,
        ranges: Dict[str, Set[Tuple[str, int, int, int]]],
        started: float,
    ) -> None:
        """Record how the read ended, release what nobody adopted, and answer both
        gates. Every path out of ``_run`` comes through here, so a claim or an
        abort can never be left waiting on a thread that died on the way.
        """
        seconds = round(time.monotonic() - started, 3)
        if table:
            # Logged at the I/O, not at whichever handoff happens to notice the
            # read is over: a host-coverage log is not an I/O duration.
            logger.info(
                "PLE early read %s: %d byte(s) in %.2fs (direct=%s)",
                "complete" if ok else "did not complete",
                table["bytes"],
                seconds,
                self._direct_used,
            )
        else:
            logger.info("PLE early read not started: %s", reason)
        with self._lock:
            if self._give_up:
                # Somebody gave this read up while the workers were settling: that
                # is the reason the startup will be told, not a stale ok=True.
                ok, reason = False, str(self._info.get("reason") or "aborted")
            self._info = {
                "ok": ok,
                "reason": reason,
                "shards": table.get("shards", 0),
                "bytes": table.get("bytes", 0),
                "direct": self._direct_used,
                "seconds": seconds,
            }
            # Ranges are coverage only if the whole read made them so; rows a
            # half-finished read did place are indistinguishable from zeros.
            self._ranges = ranges if ok else {}
            self._ended = True
            release = (
                self._give_up or (not ok and not self._claimed)
            ) and not self._keep_mapping
            mm = self._mm if release else None
            if release:
                self._mm = self._raw = None
        try:
            if mm is not None:
                _close_mapping(mm)
        finally:
            self._ready.set()
            self._done.set()

    def _extents(self):
        """Shared extent list and per-file coverage of the planned row ranges.

        Every range is cut into ``_CHUNK`` extents and the whole set is sorted by
        (file, offset), so the workers walk the shards in order together instead
        of each taking one file: a table of many small shards is read by every
        thread, and one big shard is read by all of them at once. Coverage is
        still proved per planned range, at whatever granularity the extents were
        cut.
        """
        # One byte per element, so the row stride is the row width.
        stride = int(self.table["dim"])
        extents: List[Tuple[str, int, int, int]] = []
        covered: Dict[str, Set[Tuple[str, int, int, int]]] = {}
        for path, entries in self._files.items():
            ranges = set()
            for key, file_start, nbytes, row in entries:
                dst = row * stride
                ranges.add((key, file_start, nbytes, dst))
                for pos in range(0, nbytes, _CHUNK):
                    extents.append(
                        (path, file_start + pos, min(_CHUNK, nbytes - pos), dst + pos)
                    )
            covered[path] = ranges
        extents.sort()
        return extents, covered

    def _open_source(self, path: str) -> _ShardSource:
        return _ShardSource(path, self._direct)

    def _read_extents(self) -> Dict[str, Set[Tuple[str, int, int, int]]]:
        """Fill the one mapping off the shared cursor (the donor's read).

        Each worker owns one sink of the final mapping and, when some file
        actually reads direct, one bounce buffer of the biggest extent plus the
        alignment slop of both its edges and the libc memcpy into the table. A
        file on the page cache -- asked for, or refusing direct I/O -- needs
        neither: its positional read is already the whole copy, from its very
        first extent.
        """
        extents, covered = self._extents()
        items = iter(extents)
        memcpy = _load_memcpy() if self._direct and _O_DIRECT is not None else None
        map_bytes = int(self.table["map_bytes"])
        lock = threading.Lock()
        stop = threading.Event()
        errors: List[BaseException] = []
        sources: Dict[str, _ShardSource] = {}
        try:
            for path in sorted(self._files):
                sources[path] = self._open_source(path)

            def failed(exc: BaseException) -> None:
                # Take the traceback off: it is what keeps the worker frames, and
                # with them the mapping's exported views, alive during cleanup.
                exc.__traceback__ = None
                with lock:
                    errors.append(exc)
                stop.set()

            def worker() -> None:
                sink = None
                try:
                    sink = _ExtentSink(self._mm, self.base, memcpy)
                    while not stop.is_set():
                        if self._abort.is_set():
                            raise _Aborted()
                        with lock:
                            item = next(items, None)
                        if item is None:
                            break
                        path, src, length, dst = item
                        if dst < 0 or dst + length > map_bytes:
                            raise OSError(
                                errno.EIO, "PLE row outside the table mapping"
                            )
                        sources[path].read_extent(sink, dst, src, length)
                except BaseException as exc:
                    failed(exc)
                finally:
                    # Getting the export back is part of the read: a sink that
                    # cannot close leaves the mapping exported, and that is not a
                    # table anybody should trust. It is reported, not swallowed --
                    # and reported without holding the traceback that would keep
                    # the very export cleanup is about.
                    if sink is not None:
                        try:
                            sink.close()
                        except BaseException as exc:
                            failed(exc)

            futures: List = []
            with ThreadPoolExecutor(
                max_workers=self._threads, thread_name_prefix="ple-early"
            ) as pool:
                futures = [pool.submit(worker) for _ in range(self._threads)]
            for future in futures:
                # A worker that never ran, or died outside its own forwarding, is
                # a failed read too -- it must not leave the whole coverage map
                # standing as if the extents had landed.
                try:
                    future.result()
                except BaseException as exc:
                    exc.__traceback__ = None
                    exc.__context__ = None
                    exc.__cause__ = None
                    with lock:
                        errors.append(exc)
            del futures[:]
        finally:
            self._direct_used = bool(
                self._direct
                and _O_DIRECT is not None
                and all(source.direct for source in sources.values())
            )
            for source in sources.values():
                source.close()
        if errors:
            raise errors[0]
        if next(items, None) is not None:
            raise OSError(errno.EIO, "PLE early read stopped with extents unread")
        return covered

    def _run(self) -> None:
        """Plan, map, read. Whatever happens, both gates get an answer.

        A plan that raises anything unexpected, or a table that cannot be mapped
        (MemoryError is the boring one), is settled the same way a declined
        checkpoint is: the claim is woken with the reason and the mapping that was
        made is closed, so nothing waits on a dead thread and nothing is left
        mapped twice.
        """
        started = time.monotonic()
        try:
            table, files = _early_plan(self._model_dir)
            if self._abort.is_set():
                # Given up on before the table was ever mapped: no mapping is made.
                self._settle(
                    {},
                    False,
                    str(self._info.get("reason") or "aborted"),
                    {},
                    started,
                )
                return
            self._planned(table, files)
            logger.info(
                "PLE early read started: %d shard(s) / %d byte(s) into one host mapping"
                "%s",
                table["shards"],
                table["bytes"],
                " via O_DIRECT" if self._direct else "",
            )
        except BaseException as exc:
            reason = _early_reason(exc)
            exc.__traceback__ = None
            self._settle(self.table, False, reason, {}, started)
            return
        ok, reason, ranges = False, "", {}
        try:
            ranges = self._read_extents()
            ok = True
        except _Aborted:
            reason = "aborted"
        except BaseException as exc:
            reason = _early_reason(exc)
            exc.__traceback__ = None
        self._settle(table, ok, reason, ranges, started)

    def claim(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        timeout_s: float = _EARLY_WAIT_S,
    ) -> Optional[torch.Tensor]:
        """Take the mapping as a ``shape``/``dtype`` table.

        Waits for the plan and the mapping only, never for the payload: the rows
        may still be arriving, and whoever reads the first byte of the table takes
        the completion handoff. None means there is nothing to claim -- the
        checkpoint was declined, the read was given up on, or it was claimed once
        already -- and a shape the read cannot hold gives the read up (see
        ``abort``) instead of adopting bytes the placement would not find again:
        a wider row would land every tensor in the wrong place, and a shorter
        table would drop shards.

        A plan that has not published by the deadline is a wedged read, not an
        absent one: the worker is cancelled and the wait failed loudly rather than
        waited out or quietly declined. Waiting here would block the startup on
        the thing that just blocked, and declining would take the ordinary route
        and map the table a second time beside a mapping the read still has in
        hand -- the reader keeps custody until it settles, and settling closes it.
        """
        if not self.wait_ready(timeout_s):
            reason = "the table plan and mapping did not publish in %.0fs" % timeout_s
            self.cancel_late(reason)
            raise TimeoutError("PLE early read: " + reason)
        table = self.table
        if not table:
            return None  # declined, with the reason in info
        shape = tuple(int(d) for d in shape)
        fits = (
            len(shape) == 2
            and dtype is table["dtype"]
            and shape[1] == int(table["dim"])
            and shape[0] >= int(table["rows"])
            and shape[0] * int(table["dim"]) <= int(table["map_bytes"])
        )
        if not fits:
            self.abort(
                "table %s/%s does not fit the %d x %d FP8 checkpoint rows"
                % (shape, dtype, table["dim"], table["rows"])
            )
            return None
        with self._lock:
            if self._claimed or self._raw is None:
                return None
            self._claimed = True
            return self._raw[: shape[0] * int(table["dim"])]

    def wait(self, timeout_s: float):
        """(finished whole, covered ranges, still in flight)."""
        if not self._done.wait(timeout_s):
            return False, {}, True
        with self._lock:
            return bool(self._info["ok"]), dict(self._ranges), False

    def covered(self, path: str, plan) -> bool:
        """True when this finished read placed every range of ``plan`` byte-exactly.

        Proved by key, source range AND destination: the planned destination has to
        be the very rows of this mapping, so a shard the model places elsewhere
        (another split_ngram_parts, a second table, a table that is not this
        mapping) is read instead of pointing at rows that are not there. False while
        the read is still running, so nothing calls a row present that is arriving.
        """
        if not plan:
            return False
        with self._lock:
            ok, placed_all, raw = self._info["ok"], self._ranges, self._raw
        raw_base = raw.data_ptr() if raw is not None else None
        if not ok or raw_base is None:
            return False
        placed = placed_all.get(os.path.realpath(path))
        if placed is None:
            return False
        for key, file_start, nbytes, dest in plan:
            if (
                nbytes != dest.nbytes
                or dest.untyped_storage().data_ptr() != raw_base
                or (key, file_start, nbytes, dest.data_ptr() - raw_base) not in placed
            ):
                return False
        return True

    def cancel_late(self, reason: str) -> None:
        """Give the read up from a caller that is not going to wait for it.

        The same cancellation as ``abort``, minus the ``_done`` wait: on a worker
        that has just missed the caller's deadline that wait is the hang itself.
        The reader keeps whatever mapping it has made or is about to make and its
        own settlement closes it, so the table is never mapped twice and never
        abandoned open.
        """
        self._abort.set()
        with self._lock:
            self._give_up = True
            self._info = dict(self._info, ok=False, reason=reason)

    def abort(self, reason: str, release: bool = True) -> None:
        """Give this read up: settle the workers, then release the one mapping.

        ``release=False`` is for a table somebody already adopted. Its pages are a
        live tensor's storage by then, so the read settles and lets go of the
        bookkeeping without unmapping it: the owner keeps the mapping, and the
        backing stays as long as the tensor that reads it does.
        """
        self._abort.set()
        with self._lock:
            self._give_up = True
            self._keep_mapping = self._keep_mapping or not release
            self._info = dict(self._info, ok=False, reason=reason)
            # Once the thread is done, whoever gives up closes the mapping; while
            # it runs, the thread does it and no mapping is left behind.
            mm = self._mm if self._ended else None
            if self._ended:
                self._mm = self._raw = None
        self._done.wait()
        if mm is not None and release:
            _close_mapping(mm)


_EARLY_READER: Optional[EarlyPleReader] = None
# The reader whose mapping became a model's table, where it starts, and what it
# covers once the completion handoff has been taken.
_ADOPTED: Optional[EarlyPleReader] = None
_COVERED: Dict[str, Set[Tuple[str, int, int, int]]] = {}
_BARRIER_TAKEN = False


def start_early_read(model_dir: str, environ: Mapping = os.environ) -> bool:
    """Start the early read of ``model_dir``; False when no reader could start.

    The plan and the mapping are made on the read's own thread, so a checkpoint
    that holds no readable n-gram table is declined there rather than here: the
    answer this entry point gives is whether a reader exists at all, and
    ``claim_early_table`` reports the decline (in its log, and as None) before any
    payload read and without mapping anything. That is what lets the scheduler
    entry return while the index and the shard headers are still being read.
    """
    global _EARLY_READER
    if _EARLY_READER is not None:
        return True
    try:
        _EARLY_READER = EarlyPleReader(model_dir, environ)
    except (EarlyReadError, OSError, ValueError) as exc:
        logger.info("PLE early read not started: %s", exc)
        _EARLY_READER = None
        return False
    return True


def _qualified_flash_next_config(model_dir: str) -> bool:
    """True when the checkpoint's own config marks a Flash-Next model with PLE layers.

    The offload decision is ``--ple-offload-embedding``, not a config field:
    ``load_model_utils`` copies the resolved ServerArgs flag onto the text config,
    and real Orca's config.json carries ``ple_layer_ids`` but no
    ``ple_offload_embedding`` at all. Read from the plain config.json, so a model id
    that is not a local directory answers no with no HF round trip.
    """
    try:
        with open(os.path.join(model_dir, _EARLY_CONFIG), "rb") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    if _EARLY_ARCH not in (config.get("architectures") or []):
        return False
    text = config.get("text_config")
    text = text if isinstance(text, dict) else config
    return bool(text.get("ple_layer_ids"))


def start_early_read_from_server_args(
    server_args, environ: Mapping = os.environ
) -> bool:
    """Start the early read on the scheduler's own startup path.

    The gate is the qualified Flash-Next launch rather than a guess at it: the
    ``--ple-offload-embedding`` ServerArgs bool that the model build itself honours,
    the checkpoint's own architecture and ``ple_layer_ids`` markers, one
    model-parallel rank (the table is replicated, unsplit host memory, so TP or PP
    beyond that keeps the existing serial reader rather than mapping a table the
    stage may not own), and the load format whose host-RAM branch consumes the
    handoff.
    """
    if (
        not early_read_enabled(environ)
        or getattr(server_args, "ple_offload_embedding", None) is not True
        or getattr(server_args, "tp_size", None) != 1
        or getattr(server_args, "pp_size", None) != 1
    ):
        return False
    load_format = getattr(server_args, "load_format", None)
    if (
        not isinstance(load_format, str)
        or load_format.strip().lower() != _EARLY_LOAD_FORMAT
    ):
        return False
    model_dir = getattr(server_args, "model_path", None) or ""
    if not model_dir or not _qualified_flash_next_config(model_dir):
        return False
    return start_early_read(model_dir, environ)


def claim_early_table(
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    timeout_s: float = _EARLY_WAIT_S,
) -> Optional[Tuple[mmap.mmap, torch.Tensor]]:
    """Adopt the early read's mapping as ``(mapping, table bytes)`` for a table.

    Called by the pinned-table allocation instead of mapping fresh memory. It
    waits for the plan and the mapping, and only for those: the rows may still be
    arriving, and the first consumer of them takes the completion handoff (see
    ``finish_early_read``), so the read overlaps the target weights instead of
    holding up the model build. Returns None -- leaving the ordinary allocation in
    place -- when there is no reader, the checkpoint was declined, the read was
    already given up on, or the table does not fit it. A plan that has not
    published within ``timeout_s`` raises TimeoutError instead: the read is
    wedged, not absent, and a second mapping would be the wrong answer to that.
    """
    global _EARLY_READER, _ADOPTED
    reader, _EARLY_READER = _EARLY_READER, None
    if reader is None:
        return None
    try:
        raw = reader.claim(shape, dtype, timeout_s)
    except TimeoutError:
        # Nothing was adopted and the wedged read keeps whatever mapping it made
        # (or will make) until it settles: stay reachable so the handoff or a
        # reset can settle it, and let the startup fail on the timeout.
        _EARLY_READER = reader
        raise
    if raw is None:
        logger.info("PLE early read not used: %s", reader.info.get("reason"))
        return None
    _ADOPTED = reader
    logger.info(
        "PLE early read claimed: %d shard(s) / %d byte(s) of host table, still reading",
        reader.table["shards"],
        reader.table["bytes"],
    )
    mapping = reader.mapping
    return mapping, raw


def finish_early_read(timeout_s: float = _EARLY_WAIT_S) -> bool:
    """Take the completion handoff once: True when the adopted rows are covered.

    A read still in flight past the wait is an error rather than a fallback: the
    table already *is* that read's mapping, so retrying the rows would mean mapping
    a second copy of the table. An error keeps being an error: the handoff is not
    marked taken until it has an answer, so a later attempt waits and fails again
    rather than reporting a miss while the workers are still running.
    """
    global _EARLY_READER, _ADOPTED, _COVERED, _BARRIER_TAKEN
    if _BARRIER_TAKEN:
        return bool(_COVERED)
    reader = _ADOPTED
    if reader is None:
        # Nothing claimed the mapping, so nothing will read these rows early:
        # settle the workers and release the table-sized mapping now rather than
        # holding tens of GiB that no consumer is waiting for.
        pending, _EARLY_READER = _EARLY_READER, None
        if pending is not None:
            pending.abort("no table claimed the early read")
        _BARRIER_TAKEN = True
        return False
    ok, ranges, in_flight = reader.wait(timeout_s)
    if in_flight:
        # Not a fallback: the host table *is* this read's mapping, so re-reading
        # the rows would mean mapping the table a second time. Say what hung.
        raise RuntimeError(
            "PLE early read of %d byte(s) was still in flight after %.0fs: the "
            "host PLE table is that read's mapping, so the load cannot fall back "
            "to reading the rows itself" % (reader.table["bytes"], timeout_s)
        )
    _BARRIER_TAKEN = True
    if not ok:
        # The table is the model's own now; the rows simply are not in it yet, so
        # every PLE file goes back to a reader that does read them.
        logger.info("PLE early read not used: %s", reader.info.get("reason"))
        return False
    _COVERED = ranges
    logger.info(
        "PLE early read handed over: %d shard(s) / %d byte(s) of host table, read "
        "in %.2fs (direct=%s)",
        reader.table["shards"],
        reader.table["bytes"],
        reader.info["seconds"],
        reader.info["direct"],
    )
    return True


def release_early_table(buf: mmap.mmap, reason: str) -> bool:
    """Give an adopted table's read up because its registration failed.

    Returns True only for the mapping the early read actually handed over -- the
    reader settles, then releases it -- so the caller closes its own fresh mapping
    and nobody closes the same pages (or an unrelated table) twice.
    """
    global _ADOPTED
    reader = _ADOPTED
    if reader is None or reader.mapping is not buf:
        return False
    _ADOPTED = None
    reader.abort(reason)
    return True


def detach_early_table(buf: mmap.mmap, reason: str) -> bool:
    """Give an adopted table's read up *without* unmapping the table itself.

    Once a model has taken the mapping its pages are that tensor's storage, so
    closing them under it would leave the table's rows pointing at gone pages --
    and a startup that dies over a failed pin has no business unmapping memory the
    model still holds. Here the reader settles and lets go of the bookkeeping,
    the embedding keeps the mapping it was handed (and the backing with it), and
    every later gather fails closed because no device alias was ever published.
    Returns True only for the adopted mapping, as ``release_early_table`` does.
    """
    global _ADOPTED
    reader = _ADOPTED
    if reader is None or reader.mapping is not buf:
        return False
    _ADOPTED = None
    reader.abort(reason, release=False)
    return True


def early_read_adopted() -> bool:
    """True once a model's pinned table took the early read's mapping."""
    return _ADOPTED is not None


def already_read(path: str, plan: List[Tuple[str, int, int, torch.Tensor]]) -> bool:
    """True when the early read placed every planned range in this table.

    Takes the completion handoff first (the host-RAM run takes it at its entry, so
    this is normally the memoised answer), and answers by key, source range and
    destination (see ``EarlyPleReader.covered``): a shard the model places
    elsewhere, or one the read did not finish, is not coverage.
    """
    if not plan or not finish_early_read():
        return False
    return _ADOPTED is not None and _ADOPTED.covered(path, plan)


def read_residual_keys(path: str, keys: List[str]) -> List[Tuple[str, torch.Tensor]]:
    """Read a shard's non-PLE tensors by name, and only those.

    The mixed-shard handoff: a covered n-gram shard still carries weights that
    belong on the device (real Orca's per-tensor ``weight_scale``), and those come
    back through the safetensors reader key by key while the rows beside them --
    gigabytes of them -- are not opened again.
    """
    if not keys:
        return []
    import safetensors

    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        return [(key, handle.get_tensor(key)) for key in keys]


def reset_early_read() -> None:
    """Forget any planned, claimed or adopted read (tests, weight reloads)."""
    global _EARLY_READER, _ADOPTED, _COVERED, _BARRIER_TAKEN
    for reader in (_EARLY_READER, _ADOPTED):
        if reader is not None:
            reader.abort("early read reset")
    _EARLY_READER = _ADOPTED = None
    _COVERED = {}
    _BARRIER_TAKEN = False
