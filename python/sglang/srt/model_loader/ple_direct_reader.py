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
"""

from __future__ import annotations

import errno
import json
import mmap
import os
import struct
from typing import Callable, Dict, List, Optional, Tuple

import torch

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


def direct_fill_enabled() -> bool:
    """Opt-in for the experimental direct-fill route (default off)."""
    return os.environ.get("SGLANG_PLE_DIRECT_FILL", "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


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
    tensor is declined whole. The checkpoint's ``__metadata__`` entry (Orca
    declares ``{"format": "pt"}``) is not a tensor and is skipped; metadata
    that is not a string map is not a valid safetensors file and declines too.
    An unreadable or truncated header declines the same way: selection is by
    content, failures after selection are errors.
    """
    try:
        header, data_start = read_header(path)
        file_size = os.path.getsize(path)
    except (OSError, ValueError):
        return None
    plan: List[Tuple[str, int, int, torch.Tensor]] = []
    for key, entry in header.items():
        if key == "__metadata__":
            if not isinstance(entry, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in entry.items()
            ):
                return None
            continue
        if not isinstance(entry, dict):
            return None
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
            return None
        start, end = offsets
        nbytes = end - start
        if nbytes != shape[0] * shape[1] or data_start + end > file_size:
            return None  # e4m3 itemsize is exactly one byte
        dest = destination_for(key, _DTYPE, tuple(shape))
        if (
            dest is None
            or dest.dtype != _DTYPE
            or tuple(dest.shape) != tuple(shape)
            or not dest.is_contiguous()
        ):
            return None
        plan.append((key, data_start + start, nbytes, dest))
    if not plan:
        return None
    plan.sort(key=lambda item: item[1])
    return plan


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
                count = (
                    (want + (file_pos - aligned_pos) + _ALIGNMENT - 1)
                    & ~(_ALIGNMENT - 1)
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
