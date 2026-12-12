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
(``SGLANG_PLE_EARLY_READ=1``): the scheduler process maps the table once and
streams its rows into that mapping while the launch sets up CUDA, builds the model
and reads the target weights, and the model's pinned-table allocation takes the
mapping as its own storage -- without waiting, so the read overlaps the target
weights instead of holding the model build. The completion handoff is taken where
the rows are first consumed, so no gather reads a row that is still arriving.
Selection there is by logical key rather than by file purity: a mixed shard's
rows come from the early read and only its unrelated tensors, named, are read by
the loader (``plan_shard`` / ``read_residual_keys``), so no shard's payload is
opened twice.
"""

from __future__ import annotations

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
# Reusable page-aligned bounce buffer; also the largest direct read issued.
_CHUNK = 8 << 20
_MAX_HEADER = 100 << 20

# The maintained profile stores the PLE table as FP8 e4m3; any other storage
# dtype (including a BF16 table or a mixed shard's scale) is not pure and is
# declined before selection, so it stays on the stock reader.
_DTYPE = torch.float8_e4m3fn

# Kept as a module attribute so tests can simulate a platform without
# direct I/O.
_O_DIRECT = getattr(os, "O_DIRECT", None)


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
# The port keeps the donor's shape -- plan the table from the checkpoint index,
# stream the row bytes into one anonymous mapping off-thread, hand that mapping to
# the model's pinned-table allocation, and take the completion handoff where the
# rows are first consumed -- and drops what the candidate startup path does not
# have: the prefork/launcher process, memfd handoff, plan cache, THP variants and
# the always-bounced read. Reads go through direct_fill (the O_DIRECT machinery
# above) by default, or a plain preadv where the operator asks for the page cache
# or the filesystem refuses direct I/O.
#
# Ordering, because three parties touch the same pages:
#   1. start_early_read() plans the table and maps it -- once, here -- and the
#      reader thread starts filling it;
#   2. claim_early_table() hands that one mapping to the pinned-table allocation,
#      which registers it PORTABLE|MAPPED and resolves its device alias. It does
#      not wait, so the rows keep streaming while the target weights load;
#   3. finish_early_read() is the completion barrier, taken once at the entry of
#      the host-RAM run (before any file's reader is chosen, so a declined file
#      cannot have its rows overwritten mid-read), again by anything that places a
#      row, and again from the model's post-load hook. No gather can read a row
#      that is still arriving, and the registration is complete before the HiCache
#      host pool pins its own buffers.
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

    The mapping is made here, before the thread starts: the read never allocates a
    second one, and a claim that does not fit -- or any other give-up -- settles the
    workers and releases this one, so a startup that cannot use the early read does
    not also pay for the table it is about to map itself. After a claim the mapping
    *is* the model's table, so a read that breaks afterwards leaves the rows
    uncovered for the loader to read rather than failing the startup.
    """

    def __init__(self, model_dir: str, environ: Mapping = os.environ) -> None:
        self.table, self._files = _early_plan(model_dir)
        self._direct = _enabled(environ.get("SGLANG_PLE_EARLY_DIRECT", "1"))
        try:
            threads = int(environ.get("SGLANG_PLE_EARLY_THREADS", "8"))
        except (TypeError, ValueError):
            threads = 8
        self._threads = max(1, min(16, threads))
        self._mm: Optional[mmap.mmap] = mmap.mmap(
            -1,
            int(self.table["map_bytes"]),
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        self._raw: Optional[torch.Tensor] = torch.frombuffer(
            self._mm, dtype=torch.uint8
        )
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._abort = threading.Event()
        self._ranges: Dict[str, Set[Tuple[str, int, int, int]]] = {}
        self._info: Dict[str, object] = {"ok": False, "reason": "read did not finish"}
        self._ended = False
        self._claimed = False
        self._give_up = False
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

    def _read_file(self, path: str, entries: List[Tuple[str, int, int, int]]):
        if self._abort.is_set():
            raise _Aborted()
        # One byte per element, so the row stride is the row width.
        stride = dim = int(self.table["dim"])
        raw = self._raw
        covered = {
            (key, file_start, nbytes, row * stride)
            for key, file_start, nbytes, row in entries
        }
        ordered = sorted(entries, key=lambda entry: entry[1])
        if self._direct and _O_DIRECT is not None:
            try:
                direct_fill(
                    path,
                    [
                        (
                            key,
                            file_start,
                            nbytes,
                            raw[row * stride : row * stride + nbytes]
                            .view(_DTYPE)
                            .view(nbytes // stride, dim),
                        )
                        for key, file_start, nbytes, row in ordered
                    ],
                )
                return path, covered
            except OSError as exc:
                # A filesystem that will not do direct I/O at all (tmpfs, some
                # network mounts) costs the page cache, not the whole read.
                if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                    raise
                logger.info(
                    "PLE early read of %s falls back to the page cache: %s",
                    os.path.basename(path),
                    exc,
                )
        fd = os.open(path, os.O_RDONLY)
        view = memoryview(self._mm)
        try:
            for key, file_start, nbytes, row in ordered:
                if self._abort.is_set():
                    raise _Aborted()
                _pread_into(view, fd, row * stride, file_start, nbytes)
        finally:
            view.release()
            os.close(fd)
        return path, covered

    def _run(self) -> None:
        started = time.monotonic()
        futures: List = []
        ok, reason, ranges = False, "", {}
        try:
            with ThreadPoolExecutor(
                max_workers=self._threads, thread_name_prefix="ple-early"
            ) as pool:
                futures = [
                    pool.submit(self._read_file, path, entries)
                    for path, entries in sorted(self._files.items())
                ]
                for future in futures:
                    path, covered = future.result()
                    ranges[path] = covered
            ok = True
        except _Aborted:
            reason = "aborted"
        except Exception as exc:
            reason = _early_reason(exc)
            # Take the traceback off first: it is what keeps the worker frames,
            # and with them the mapping's exported views, alive.
            exc.__traceback__ = None
        del futures[:]
        with self._lock:
            if self._give_up:
                # Somebody gave this read up while the workers were settling: that
                # is the reason the startup will be told, not a stale ok=True.
                ok, reason = False, str(self._info.get("reason") or "aborted")
            self._info = {
                "ok": ok,
                "reason": reason,
                "shards": self.table["shards"],
                "bytes": self.table["bytes"],
                "direct": self._direct,
                "seconds": round(time.monotonic() - started, 3),
            }
            # Ranges are coverage only if the whole read made them so; rows a
            # half-finished read did place are indistinguishable from zeros.
            self._ranges = ranges if ok else {}
            self._ended = True
            release = self._give_up or (not ok and not self._claimed)
            mm = self._mm if release else None
            if release:
                self._mm = self._raw = None
        try:
            if mm is not None:
                _close_mapping(mm)
        finally:
            self._done.set()

    def claim(
        self, shape: Tuple[int, ...], dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        """Take the mapping as a ``shape``/``dtype`` table, without waiting.

        Fits only a rank-2 table of the checkpoint's own storage dtype and row
        width, at least as long as the rows it holds and still inside the mapping:
        a wider row would land every tensor in the wrong place, and a shorter table
        would drop shards, so those give the read up (see ``abort``) instead of
        adopting bytes the placement would not find again.
        """
        table = self.table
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

    def abort(self, reason: str) -> None:
        """Give this read up: settle the workers, then release the one mapping."""
        self._abort.set()
        with self._lock:
            self._give_up = True
            self._info = dict(self._info, ok=False, reason=reason)
            # Once the thread is done, whoever gives up closes the mapping; while
            # it runs, the thread does it and no mapping is left behind.
            mm = self._mm if self._ended else None
            if self._ended:
                self._mm = self._raw = None
        self._done.wait()
        if mm is not None:
            _close_mapping(mm)


_EARLY_READER: Optional[EarlyPleReader] = None
# The reader whose mapping became a model's table, where it starts, and what it
# covers once the completion handoff has been taken.
_ADOPTED: Optional[EarlyPleReader] = None
_COVERED: Dict[str, Set[Tuple[str, int, int, int]]] = {}
_BARRIER_TAKEN = False


def start_early_read(model_dir: str, environ: Mapping = os.environ) -> bool:
    """Plan and start the early read of ``model_dir``; False when it cannot."""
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
    shape: Tuple[int, ...], dtype: torch.dtype
) -> Optional[Tuple[mmap.mmap, torch.Tensor]]:
    """Adopt the early read's mapping as ``(mapping, table bytes)`` for a table.

    Called by the pinned-table allocation instead of mapping fresh memory, and it
    never waits: the rows may still be arriving, and the first consumer of them
    takes the completion handoff (see ``finish_early_read``), so the read overlaps
    the target weights instead of holding up the model build. Returns None --
    leaving the ordinary allocation in place -- when there is no reader, the read
    was already given up on, or the table does not fit it.
    """
    global _EARLY_READER, _ADOPTED
    reader, _EARLY_READER = _EARLY_READER, None
    if reader is None:
        return None
    raw = reader.claim(shape, dtype)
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
        "PLE early read complete: %d shard(s) / %d byte(s) in %.2fs (direct=%s)",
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
