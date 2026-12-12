# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
# Portions Copyright 2026 SGLang-RTXPRO6000 Contributors
#
# The RAM guard is the selector the Hyperburst v6 fast front used for its buffered
# checkpoint reads (aiueo52/sglang-rtxpro6000 flash-next-fast, pin
# 31d982ca5e5252ea49348dabae8688f663aa30fb, model_loader/boot_fast_utils.py),
# lifted without the index-JSON cache and the SGLANG_FAST_FRONT coupling that
# belong to that launcher.
"""RAM-headroom guard for fast-startup checkpoint reads.

``should_use_page_cache_reads`` decides whether a reader that *can* bypass the
page cache should. ``O_DIRECT`` is the right default for a cold boot: it keeps a
multi-gigabyte read from evicting everything else in RAM. On a host with a lot of
RAM and a warm checkpoint, though, the pages are already there, and a buffered
read of them streams at memory speed while the direct read goes back to the
device. The guard is what makes that choice safe rather than optimistic: it only
reports the buffered mode when the host's own MemAvailable and its cgroup limit
both leave room for the read, so an operator turns the feature on once and a
smaller box silently keeps the behaviour it can afford.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

_WARNED: set = set()
_WARN_LOCK = threading.Lock()

_TRUTHY = ("1", "true", "on", "yes")
_FALSY = ("0", "false", "off", "no", "")


def read_host_meminfo_gib() -> Tuple[Optional[float], Optional[float]]:
    """``(MemTotal, MemAvailable)`` in GiB, or ``(None, None)`` without /proc/meminfo."""
    total_kb = avail_kb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb is not None and avail_kb is not None:
                    break
    except (OSError, ValueError, IndexError):
        return None, None
    kib_per_gib = float(1 << 20)
    return (
        total_kb / kib_per_gib if total_kb is not None else None,
        avail_kb / kib_per_gib if avail_kb is not None else None,
    )


def read_cgroup_memory_max_gib() -> Optional[float]:
    """The tightest ``memory.max`` on this process's cgroup path, or None if uncapped."""
    try:
        with open("/proc/self/cgroup", "r", encoding="utf-8") as stream:
            path = next(
                (
                    line[3:].strip().rstrip("/")
                    for line in stream
                    if line.startswith("0::")
                ),
                None,
            )
        if path is None:
            return None
        limit = None
        while True:
            try:
                with open(
                    f"/sys/fs/cgroup{path}/memory.max", "r", encoding="utf-8"
                ) as cap:
                    raw = cap.read().strip()
            except OSError:
                raw = ""
            if raw.isdigit():
                limit = int(raw) if limit is None else min(limit, int(raw))
            if not path:
                break
            path = path.rsplit("/", 1)[0] if "/" in path else ""
        return limit / float(1 << 30) if limit is not None else None
    except OSError:
        return None


def should_use_page_cache_reads(env_name: str) -> bool:
    """True when ``env_name`` asks for buffered reads *and* this host can afford them.

    An unset or false value is a plain no: the caller keeps using ``O_DIRECT``.
    ``SGLANG_PAGE_CACHE_FORCE=1`` skips the guard for measurement; the two
    thresholds (``SGLANG_PAGE_CACHE_MIN_TOTAL_GB``,
    ``SGLANG_PAGE_CACHE_MIN_AVAIL_GB``) are for qualification runs, not for tuning
    per launch. A refusal is logged once per knob, because a feature that is on
    in the configuration and off in the kernel telemetry is otherwise invisible.
    """
    raw = os.environ.get(env_name)
    if raw is None or raw.strip().lower() in _FALSY:
        return False
    if raw.strip().lower() not in _TRUTHY:
        return False
    if os.environ.get("SGLANG_PAGE_CACHE_FORCE", "0").strip().lower() in _TRUTHY:
        return True

    min_total = float(os.environ.get("SGLANG_PAGE_CACHE_MIN_TOTAL_GB", "180"))
    min_avail = float(os.environ.get("SGLANG_PAGE_CACHE_MIN_AVAIL_GB", "120"))
    total_gib, avail_gib = read_host_meminfo_gib()
    if total_gib is None or avail_gib is None:
        return False
    cgroup_gib = read_cgroup_memory_max_gib()
    effective_total = (
        min(total_gib, cgroup_gib) if cgroup_gib is not None else total_gib
    )
    if effective_total < min_total or avail_gib < min_avail:
        with _WARN_LOCK:
            if env_name not in _WARNED:
                _WARNED.add(env_name)
                logger.info(
                    "%s disabled by the RAM guard (effective total %.1f GiB "
                    "[host %.1f, cgroup %s] < %.1f, or available %.1f GiB < %.1f); "
                    "reading with O_DIRECT",
                    env_name,
                    effective_total,
                    total_gib,
                    f"{cgroup_gib:.1f}" if cgroup_gib is not None else "uncapped",
                    min_total,
                    avail_gib,
                    min_avail,
                )
        return False
    return True
