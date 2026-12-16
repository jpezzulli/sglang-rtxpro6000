"""FP8 QSA cached-prefix extend, adapted from sgl-project/sglang#56491."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
from sglang.srt.layers.attention.qsa import sparse_attn
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="requires FP8",
)
@pytest.mark.parametrize("prefix,second_prefix", [(0, 8192), (4096, 8192), (0, 64)])
def test_fp8_extend_reads_selected_slots(monkeypatch, prefix, second_prefix):
    torch.manual_seed(11)
    lengths = [prefix + 40, second_prefix + 27]
    device = "cuda"
    req = torch.tensor([2, 0], device=device)
    table = torch.randperm(3 * 8256, device=device, dtype=torch.int32).view(3, -1)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[40, 27],
        extend_seq_lens=torch.tensor([40, 27], device=device, dtype=torch.int32),
        seq_lens_cpu=lengths,
        seq_lens=torch.tensor(lengths, device=device, dtype=torch.int32),
        req_pool_indices=req,
        out_cache_loc=torch.cat(
            [table[2, prefix : prefix + 40], table[0, second_prefix : lengths[1]]]
        ),
    )
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=24, head_dim=256, scaling=1 / 16)
    q = torch.randn(72, 24, 256, device=device, dtype=torch.bfloat16)
    k, v = torch.randn(2, table.numel(), 2, 256, device=device).to(torch.float8_e4m3fn)
    nk, nv = torch.randn(2, 67, 2, 256, device=device, dtype=torch.bfloat16)

    def save(layer, loc, keys, values):
        for dst, src in ((k, keys), (v, values)):
            dst.view(torch.uint8)[loc.long()] = src.to(dst.dtype).view(torch.uint8)

    attn = backend.QwenSparseAttnBackend.__new__(backend.QwenSparseAttnBackend)
    attn.token_to_kv_pool = SimpleNamespace(
        get_key_buffer=lambda _: k, get_value_buffer=lambda _: v, set_kv_buffer=save
    )
    attn.req_to_token_pool = SimpleNamespace(req_to_token=table)
    pos = torch.cat([torch.arange(40) + prefix, torch.arange(27) + second_prefix]).to(
        device
    )
    indices = (pos[:, None] - torch.arange(2051, device=device)).clamp_min(-1).int()
    args = (q, nk, nv, layer, batch)
    save(layer, batch.out_cache_loc, nk, nv)
    packed = attn.forward_extend(*args, save_kv_cache=False, topk_indices=indices)

    def unexpected_path(*args, **kwargs):
        pytest.fail("FP8 extend used the larger temporary buffer")

    # For a short context the slot matrix alone would exceed both KV copies.
    unexpected = (
        "sparse_gqa_paged_prefill_triton"
        if second_prefix == 64
        else "sparse_gqa_fwd_interface_triton_ck"
    )
    monkeypatch.setattr(backend, unexpected, unexpected_path)
    for buf in (k, v):
        buf.view(torch.uint8)[batch.out_cache_loc.long()] = 0
    actual = attn.forward_extend(*args, topk_indices=indices)
    assert actual.shape == (72, 24 * 256)
    assert not actual[67:].count_nonzero()
    torch.testing.assert_close(actual, packed, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_paged_masks_invalid_and_future_positions():
    q = torch.zeros(3, 24, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q[:, :2]).contiguous()
    v = torch.ones_like(k)
    v[2].fill_(9)
    table = torch.tensor([[1, -1, 3, 2, 1]], dtype=torch.int32, device="cuda")[:, :4]
    idx = torch.tensor([[0, 3, 4], [-1, 1, 2], [3, 4, -1]], device="cuda").int()
    out = sparse_attn.sparse_gqa_paged_prefill_triton(
        q,
        k,
        v,
        table,
        torch.tensor([0], device="cuda"),
        idx,
        torch.tensor([0, 3], device="cuda"),
        torch.tensor([5], device="cuda"),
        1 / 16,
        max_q=3,
    )
    expected = torch.stack([v[0, 0], k[0, 0], v[2, 0]])[:, None].expand_as(q)
    torch.testing.assert_close(out, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
