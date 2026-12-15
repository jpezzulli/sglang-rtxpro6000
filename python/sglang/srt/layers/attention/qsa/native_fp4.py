"""Experimental Flash-Next SM120 attention, reading packed NVFP4 slots directly."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _module():
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "qsa_native_fp4",
        cuda_files=["attention/qsa_native_fp4.cuh"],
        cuda_wrappers=[("run", "sglang::qsa_sm120_fp4::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def native_attention(q, pool, idx, mapping, req, lens, scale, cu=None):
    """Return None for unsupported layouts. cu=None means one metadata row per query."""
    if (
        pool is None
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.shape[1:] != (24, 256)
        or not len(q)
        or torch.cuda.get_device_capability(q.device) != (12, 0)
    ):
        return None
    k, v, ks, vs, kg, vg = pool
    rows = len(q)
    # Shared draft indices append up to W8 positions to the frozen 2048+3.
    max_width = 2051 if cu is not None else 2051 + 8
    if (
        k.shape[1:] != (2, 128)
        or k.shape != v.shape
        or ks.shape != (len(k), 2, 16)
        or ks.shape != vs.shape
        or any(
            t.element_size() != 1 or not t.is_contiguous() or t.data_ptr() % 16
            for t in (k, v, ks, vs)
        )
        or any(t.dtype != torch.float32 or t.shape != (1,) for t in (kg, vg))
        or idx.ndim != 2
        or len(idx) != rows
        or not 0 < idx.shape[1] <= max_width
        or mapping.ndim != 2
        or mapping.dtype != torch.int32
        or not mapping.is_contiguous()
        or req.ndim != 1
        or lens.shape != req.shape
        or (cu is None and len(req) != rows)
        or (cu is not None and (cu.shape != (len(req) + 1,) or cu.device != q.device))
        or any(t.device != q.device for t in (*pool, idx, mapping, req, lens))
    ):
        return None
    q = q.contiguous()
    if q.data_ptr() % 16:
        return None
    # Two KV heads per row. Target about four one-warp blocks per SM, then
    # stop splitting when the rows alone supply that parallelism. Use only
    # static graph dimensions, never a device-side count of active requests.
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    splits = min(32, (idx.shape[1] + 31) // 32, (2 * sms + rows - 1) // rows)
    work = q.new_empty(
        (0 if splits == 1 else rows * 24 * splits * 258,), dtype=torch.float32
    )
    out = torch.empty_like(q)
    _module().run(
        q,
        k.view(torch.uint8),
        v.view(torch.uint8),
        ks.view(torch.uint8),
        vs.view(torch.uint8),
        kg,
        vg,
        idx.int().contiguous(),
        mapping,
        req.int().contiguous(),
        lens.int().contiguous(),
        q.new_empty(0, dtype=torch.int32) if cu is None else cu.int().contiguous(),
        out,
        work,
        splits,
        float(scale),
    )
    return out
