"""Programmatic Dependent Launch (PDL) for the fork's own Triton kernels.

The decode step runs ~1850 kernels inside CUDA graphs and the GPU is idle for
only ~0.15 ms of the ~11.3 ms, so the cost is not the launch gap but each small
kernel's own ramp: block scheduling plus the first dependent loads. PDL lets
kernel N+1 start scheduling blocks and run its *independent* prologue (weight,
scale and index loads that do not depend on N's output) while N drains, and
block on ``griddepcontrol.wait`` only for the loads that really do depend on N.

Two things are needed per kernel:

* the launch carries ``launch_pdl=True`` (Triton turns that into
  ``cudaLaunchAttributeProgrammaticStreamSerialization`` on the launch config);
* the body calls :func:`pdl_wait` before its first dependent load and
  :func:`pdl_trigger` once the buffers the *next* kernel may overwrite have
  been read for the last time.

Both are gated on ``SGLANG_TRITON_PDL=1`` (default off). When off, ``PDL`` is
``False``, so the ``griddepcontrol`` instructions are not traced at all and
``launch_pdl=False`` is Triton's own default: the generated PTX and the launch
config are identical to the un-instrumented build.

On SM120 the terminal ``griddepcontrol.launch_dependents`` is redundant: CUDA
triggers the dependent launch implicitly once every thread block of the
primary kernel has exited, and the trigger site is always the last statement
of those kernels. :func:`pdl_at_exit` tells a launch whether to drop the
explicit form and keep the wait; see :func:`pdl_trigger`.

The JIT CUDA kernels (``kernels/jit/csrc``) already do this on their own via
``PDLWaitPrimary`` / ``PDLTriggerSecondary`` / ``LaunchKernel::enable_pdl`` and
are not affected by this flag.
"""

from __future__ import annotations

import functools
import os

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

__all__ = [
    "PDL",
    "pdl_at_exit",
    "triton_pdl_enabled",
    "pdl_wait",
    "pdl_trigger",
]


def _detect() -> bool:
    if os.environ.get("SGLANG_TRITON_PDL", "0").lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    try:
        import torch

        if getattr(torch.version, "hip", None) or getattr(torch.version, "musa", None):
            return False
        # griddepcontrol is sm_90 (Hopper) and later.
        major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        return major >= 9
    except Exception:
        return False


#: ``True`` when ``SGLANG_TRITON_PDL=1`` and the device supports griddepcontrol.
#: Launch sites pass it as both ``launch_pdl=PDL`` and ``USE_PDL=PDL``.
PDL = _detect()

#: Exact consumer Blackwell only, as the MIX2 gate reads it: SM121/GB10 keep the
#: explicit terminal trigger.
_EXACT_SM120 = (12, 0)


@functools.lru_cache(maxsize=8)
def _at_exit_of(index: int) -> bool:
    """Cached: a CUDA device's capability cannot change under us."""
    try:
        import torch

        return torch.cuda.get_device_capability(index) == _EXACT_SM120
    except Exception:
        return False


def pdl_at_exit(device) -> bool:
    """Whether a kernel launching on ``device`` ends on CUDA's implicit trigger.

    Callers pair it with ``launch_pdl``: the kernel families that take it emit no
    terminal ``griddepcontrol.launch_dependents`` on SM120, because CUDA performs
    the same trigger when their last thread block exits, and their consumers keep
    :func:`pdl_wait`. It is asked of the launch device, not of an import-time
    probe, so a mixed host (SM120 beside SM121) cannot decide by whichever device
    happened to be current first. The gate's shape follows the donor
    aiueo52/sglang-rtxpro6000@31d982ca5e5252ea49348dabae8688f663aa30fb,
    ``python/sglang/kernels/triton_pdl.py:78``, which no-ops the instruction for
    every caller; this fork keeps it on other architectures and for other callers.
    """
    if not PDL:  # PDL off: nothing to decide, and no capability read at all
        return False
    import torch

    if isinstance(device, str):
        device = torch.device(device)
    if getattr(device, "type", "cuda") != "cuda":
        return False
    index = getattr(device, "index", None)
    if index is None:
        index = torch.cuda.current_device()
    return _at_exit_of(int(index))


def triton_pdl_enabled() -> bool:
    return PDL


@triton.jit
def pdl_wait(USE_PDL: tl.constexpr):
    """Block until the preceding kernel in the stream has made its stores visible.

    Everything *before* this in the kernel may read only memory the preceding
    kernel does not write (weights, scales, constants, its own program ids).
    """
    if USE_PDL:
        gdc_wait()


@triton.jit
def pdl_trigger(USE_PDL: tl.constexpr, AT_EXIT: tl.constexpr = False):
    """Allow the next kernel in the stream to start scheduling its blocks.

    Only correct after the last read of every buffer the next kernel may
    overwrite; placing it at the very end of the body is always safe and still
    hides the next kernel's scheduling ramp behind this kernel's drain.

    ``AT_EXIT=True`` (``pdl_at_exit(device)``, SM120) emits nothing at that point:
    CUDA performs the same trigger implicitly when the last thread block exits, so
    a body that ends there saves the instruction and the dependent launch waits
    for this kernel's drain anyway.
    """
    if USE_PDL and not AT_EXIT:
        gdc_launch_dependents()
