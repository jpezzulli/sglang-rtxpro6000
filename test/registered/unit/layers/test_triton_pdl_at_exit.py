"""CPU multi-device regression for the SM120 at-exit PDL decision.

The at-exit form of the terminal dependent-launch trigger belongs to the device a
kernel launches on, not to whichever device happened to be current when the module
was first imported: a host that runs an exact SM120 beside an SM121 has to decide
per launch, in either import order. And it belongs to the FP8 linears only -- the
BF16 path that shares ``w8a16_gemv._launch`` keeps the donor's explicit trigger.
Every device, weight and launch below is mocked, so this runs on a CPU host, and it
goes red on an import-time capability snapshot in both directions.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys

import pytest
import torch

from sglang.kernels import triton_pdl
from sglang.kernels.ops.gemm import hillclimb_wide_gemm
from sglang.srt.layers import hc_mix2_triton as mix2
from sglang.srt.layers import hillclimb_hc_wide as wide
from sglang.srt.layers.quantization import w8a16_gemv as gemv
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HC, HS, LOWRANK = 4, 2560, 320
K = HC * HS
ROWS = 16
EPS = 1e-6
# (BLOCK_N, BLOCK_K, SPLITS, USE_DOT, W_KN, warps, stages): the measured fp8
# single-split plan, so the GEMV takes the unsplit branch without _plan/_num_sms.
GEMV_CFG = (32, 128, 1, True, None, 4, 3)
# The wide launcher's own table: (m_pad, BLOCK_N, BLOCK_K, SPLITS, warps, stages,
# M_PAD) -> its split-K branch.
WIDE_CFG = (0, 32, 128, 8, 4, 3, 16)

# The mocked mixed host: an exact SM120 beside an SM121. Both are
# griddepcontrol-eligible, so only the at-exit decision may differ between them.
CAPABILITY = {0: (12, 0), 1: (12, 1)}

_MODULES = (triton_pdl, mix2, wide, gemv, hillclimb_wide_gemm)


def _row_major(shape):
    strides, acc = [], 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= dim
    return tuple(reversed(strides))


def _prod(shape):
    out = 1
    for dim in shape:
        out *= dim
    return out


class _Tensor:
    """Just enough CUDA tensor for a launcher that records instead of running."""

    def __init__(self, shape, device, dtype=None):
        self.shape = tuple(shape)
        self.device = torch.device(device)
        self.dtype = dtype or torch.bfloat16
        self._strides = _row_major(self.shape)

    def stride(self, axis):
        return self._strides[axis]

    def numel(self):
        return _prod(self.shape)

    def reshape(self, *args):
        return self

    def is_contiguous(self):
        return True


class _Recorder:
    """Stands in for the kernels; only the launch kwargs are under test."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(kwargs)

        return launch


@contextlib.contextmanager
def mocked_host(current):
    """This fork with PDL on, on the mocked mixed host, imported with ``current``.

    Reload re-runs each module's import-time work (that is the import order being
    probed) and the saved ``__dict__``s put every module back afterwards, so
    nothing here leaks into the rest of the suite.
    """
    saved = {module: dict(module.__dict__) for module in _MODULES}
    saved_torch = (
        torch.cuda.get_device_capability,
        torch.cuda.current_device,
        torch.empty,
        torch.empty_like,
        torch.ones,
    )
    saved_env = os.environ.get("SGLANG_TRITON_PDL")
    try:

        def capability(device=None):
            index = (
                device if isinstance(device, int) else getattr(device, "index", None)
            )
            return CAPABILITY[0 if index is None else index]

        torch.cuda.get_device_capability = capability
        torch.cuda.current_device = lambda: current
        torch.empty = torch.empty_like = lambda *a, **k: None
        torch.ones = lambda *a, **k: None
        os.environ["SGLANG_TRITON_PDL"] = "1"
        for module in _MODULES:
            importlib.reload(module)
        # Scratch arrays would need real CUDA; the recorders never read them.
        gemv._workspace = lambda device: (None, None)
        hillclimb_wide_gemm._scratch = lambda device, slot: (None, None)
        yield
    finally:
        (
            torch.cuda.get_device_capability,
            torch.cuda.current_device,
            torch.empty,
            torch.empty_like,
            torch.ones,
        ) = saved_torch
        if saved_env is None:
            os.environ.pop("SGLANG_TRITON_PDL", None)
        else:
            os.environ["SGLANG_TRITON_PDL"] = saved_env
        for module, state in saved.items():
            module.__dict__.clear()
            module.__dict__.update(state)


def record_launches(calls, rec, device):
    """One launch of every PDL caller on ``cuda:<device>``, with its expectation.

    ``calls`` maps the tag to the recorded launches and the PDL_AT_EXIT that
    caller must hand the kernel on this device.
    """
    at = f"cuda:{device}"
    sm120 = CAPABILITY[device] == (12, 0)
    x = _Tensor((ROWS, K), at)
    norm_w = _Tensor((K,), at)
    fp8 = _Tensor((LOWRANK, K), at, torch.float8_e4m3fn)
    bf16 = _Tensor((LOWRANK, K), at)
    s = _Tensor((LOWRANK,), at, torch.float32)
    up = _Tensor((K, LOWRANK), at, torch.float8_e4m3fn)
    s_up = _Tensor((K,), at, torch.float32)
    y = _Tensor((ROWS, LOWRANK), at)

    def take(tag, count, expected):
        calls[f"{tag} {at}"] = (list(rec.calls[-count:]), expected)

    # The FP8 W8A16 linear, in scope.
    gemv.w8a16_gemv(x, fp8, s, GEMV_CFG, out=y)
    take("w8a16", 1, sm120)
    # bf16_gemv shares _launch with the unquantised weight and a scale of one
    # (the draft MTP entry projections); it is out of scope and must keep the
    # explicit trigger on every device. Its scale-of-one slot would allocate on
    # the launch device, so stand in for it here.
    gemv._ONES[x.device] = s
    gemv.bf16_gemv(x, bf16, GEMV_CFG, out=y)
    take("bf16", 1, False)
    # The wide FP8 split-K launcher, in scope.
    hillclimb_wide_gemm._launch_splitk(x, fp8, s, y, WIDE_CFG)
    take("wide_gemv", 1, sm120)
    # Both MIX2 launchers, in scope (three kernels each).
    mix2.hc_norm_mix2(x, norm_w, EPS, fp8, up, HC, HS, s, s_up)
    take("mix2", 3, sm120)
    wide.hc_norm_mix2_wide(
        x, norm_w, EPS, fp8, up, s, s_up, hc=HC, hs=HS, use_pdl=triton_pdl.PDL
    )
    take("mix2_wide", 3, sm120)


def test_pdl_at_exit_follows_the_launch_device_in_either_import_order():
    for current in (0, 1):  # the device that is current while the modules load
        rec = _Recorder()
        calls = {}
        with mocked_host(current):
            assert triton_pdl.PDL is True, current  # eligible on both devices
            if hasattr(triton_pdl, "pdl_at_exit"):
                assert triton_pdl.pdl_at_exit(torch.device("cuda:0")) is True, current
                assert triton_pdl.pdl_at_exit(torch.device("cuda:1")) is False, current
            mix2._hc_branch_stats_kernel = mix2._hc_down_kernel = mix2._hc_up_kernel = (
                rec
            )
            # The wide launcher imports the kernels by name, so it holds its own
            # bindings to the same three.
            wide._hc_branch_stats_kernel = wide._hc_down_kernel = wide._hc_up_kernel = (
                rec
            )
            gemv._w8a16_gemv_kernel = rec
            record_launches(calls, rec, 0)
            record_launches(calls, rec, 1)
        assert len(calls) == 10, sorted(calls)
        for tag, (kwargs_list, expected) in calls.items():
            device = int(tag.rsplit("cuda:", 1)[1])
            assert kwargs_list, tag
            for kwargs in kwargs_list:
                # The launch attribute and the body's wait are unchanged; only the
                # terminal trigger's form follows the device and the weight dtype.
                assert kwargs["USE_PDL"] is True, (current, tag)
                assert kwargs["launch_pdl"] is True, (current, tag)
                assert kwargs["PDL_AT_EXIT"] is expected, (current, tag, device)


def test_pdl_at_exit_is_quiet_when_pdl_is_off():
    """The default build must not read a capability at all, on any device."""
    calls = []
    real = torch.cuda.get_device_capability

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    saved = dict(triton_pdl.__dict__)
    saved_env = os.environ.get("SGLANG_TRITON_PDL")
    try:
        os.environ.pop("SGLANG_TRITON_PDL", None)
        importlib.reload(triton_pdl)
        torch.cuda.get_device_capability = counting
        assert triton_pdl.PDL is False
        for device in ("cuda:0", "cuda:1", torch.device("cuda"), None):
            assert triton_pdl.pdl_at_exit(device) is False, device
        assert calls == [], calls
    finally:
        torch.cuda.get_device_capability = real
        if saved_env is None:
            os.environ.pop("SGLANG_TRITON_PDL", None)
        else:
            os.environ["SGLANG_TRITON_PDL"] = saved_env
        triton_pdl.__dict__.clear()
        triton_pdl.__dict__.update(saved)


if __name__ == "__main__":
    # CI's run_unittest_files launches `python3 <file> -f` (legacy unittest
    # failfast), which pytest would reject; translate it to -x the way the
    # dispatch test next door does, so the registered invocation actually runs
    # this file instead of importing it and exiting 0 with zero tests.
    _args = ["-x" if _arg == "-f" else _arg for _arg in sys.argv[1:]]
    sys.exit(pytest.main([__file__, "-v", *_args]))
