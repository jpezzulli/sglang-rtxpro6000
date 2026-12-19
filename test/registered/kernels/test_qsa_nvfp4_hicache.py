"""SM120 checks for packed QSA cache transfers and sparse attention reads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.qsa.nvfp4_kv import (
    nvfp4_gather_dequant,
    qwen_sparse_kv_extraction_compact_nvfp4_triton,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    QSANVFP4KVCacheMethod,
)
from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil
from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestPackedKVGuards(unittest.TestCase):
    def test_runtime_storage_rejected_before_attachment(self):
        from sglang.srt.mem_cache.pool_host.mha import NVFP4MHAHost
        from sglang.srt.mem_cache.unified_cache.storage_attachment import (
            StorageAttachment,
        )

        host = object.__new__(NVFP4MHAHost)
        group = SimpleNamespace(entries=[SimpleNamespace(host_pool=host)])
        controller = SimpleNamespace(mem_pool_host=group)
        cache = SimpleNamespace(cache_controller=controller, enable_storage=False)
        ok, msg = StorageAttachment(cache).attach("file")
        self.assertFalse(ok)
        self.assertIn("RAM", msg)

    def test_qsa_launch_guards(self):
        from sglang.srt.layers.attention.qsa import config

        model = SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
        )
        args = dict(backend="flashinfer", supported_gpu=True, storage=None, draft=None)
        with patch.dict("os.environ", SGLANG_QSA_NVFP4_KV="0"):
            with self.assertRaisesRegex(ValueError, "SGLANG_QSA_NVFP4_KV"):
                config.validate_nvfp4_qsa(model, **args)
        with patch.dict("os.environ", SGLANG_QSA_NVFP4_KV="1"):
            self.assertTrue(config.validate_nvfp4_qsa(model, **args))
            for key, value, message in [
                ("backend", "trtllm_mha", "flashinfer"),
                ("supported_gpu", False, "SM120"),
                ("storage", "file", "RAM"),
                ("draft", "fp8_e4m3", "draft"),
            ]:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                    config.validate_nvfp4_qsa(model, **{**args, key: value})

    def test_direct_slot_selector_declines_a_packed_pool(self):
        # The private direct-slot XQA (SGLANG_PENNY_QSA_DIRECT) reads FP8 slots
        # straight out of the pool, so on a packed FP4 cache -- whose backend
        # holds no FP8 K/V buffer at all, and which reaches the trtllm gather
        # whenever the native kernel is off or declines -- it must answer "no"
        # instead of raising while inspecting the buffers it never got.
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        slot_xqa = SimpleNamespace(
            MAX_SEQ_LEN=2048, NUM_Q_HEADS=24, NUM_KV_HEADS=2, HEAD_DIM=256
        )
        q = torch.zeros(12, 24, 256, dtype=torch.bfloat16)
        topk = torch.zeros(12, 64, dtype=torch.int32)
        batch = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(topk=1, draft_token_num=4),
        )
        metadata = SimpleNamespace(
            row_req_pool_indices=torch.zeros(12, dtype=torch.int32),
            sequence_lengths=torch.full((12,), 64, dtype=torch.int32),
        )
        fp8 = torch.zeros(64, 2, 256, dtype=torch.float8_e4m3fn)
        select = backend._penny_direct_slot_qualified
        self.assertTrue(select(slot_xqa, batch, metadata, q, fp8, fp8, topk))
        self.assertFalse(select(slot_xqa, batch, metadata, q, None, None, topk))
        # A backend built without __init__ has no cached quant method either;
        # reading the pool is what answers for it.
        fixture = backend.QwenSparseAttnBackend.__new__(backend.QwenSparseAttnBackend)
        fixture.token_to_kv_pool = SimpleNamespace()
        self.assertIsNone(fixture._nvfp4_view(SimpleNamespace(layer_id=0)))

        # A packed pool answers the write path with device scale slices alone --
        # the raw KV buffers are the ones that wait on a cache reload, and no
        # stall marker is watching before forward_extend opens them.
        class Packed:
            name = "nvfp4"
            k_scales_gpu = torch.zeros(8)
            v_scales_gpu = torch.ones(8)

        def raw_buffers(layer_id):
            raise AssertionError("packed KV read before the getter marker")

        fixture._kv_quant_method = False
        fixture.token_to_kv_pool = SimpleNamespace(
            get_kv_cache_quant_method=lambda: Packed, get_raw_kv_buffer=raw_buffers
        )
        scales = fixture._nvfp4_write_scales(SimpleNamespace(layer_id=2))
        self.assertTrue(torch.equal(scales[0], Packed.k_scales_gpu[2:3]))
        self.assertTrue(torch.equal(scales[1], Packed.v_scales_gpu[2:3]))
        with self.assertRaises(AssertionError):
            fixture._nvfp4_view(SimpleNamespace(layer_id=2))


def _pool(layers):
    method = QSANVFP4KVCacheMethod(layers, "cuda")
    pool = SimpleNamespace(
        size=256,
        head_dim=256,
        v_head_dim=256,
        head_num=2,
        layer_num=layers,
        device="cuda",
        start_layer=0,
        end_layer=layers,
        layer_shard_enabled=False,
        quant_method=method,
        **method.create_buffers(256, 2, 256, layers, "cuda"),
    )
    for key in ("k", "v"):
        pointers = [t.data_ptr() for t in getattr(pool, key + "_buffer")]
        setattr(
            pool,
            key + "_data_ptrs",
            torch.tensor(pointers, dtype=torch.uint64, device="cuda"),
        )
    return pool


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "requires SM120",
)
class TestQSANVFP4(unittest.TestCase):
    def test_target_and_draft_page_round_trip(self):
        p, draft = _pool(12), _pool(1)
        host = get_mha_host_pool_cls(p)(
            p, 2, 0, 64, "page_first", mtp_draft_device_pools=(draft,)
        )
        self.addCleanup(host.destroy)
        self.assertEqual(host.size_per_token, 13 * 2 * (128 + 16) * 2)
        src = torch.arange(64, 192, device="cuda")
        pages = torch.cat([src[64:], src[:64]])
        dst = src + 64
        tensors = [
            t
            for pool in (p, draft)
            for name in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer")
            for t in getattr(pool, name)
        ]
        for t in tensors:
            t.random_(0, 256)
        refs = [t[src] for t in tensors]
        host.backup_from_device_all_layer(p, pages, src, "kernel")
        for t in tensors:
            t.zero_()
        for i in range(12):
            host.load_to_device_per_layer(p, pages, dst, i, "kernel")
        host.load_to_device_per_layer(draft, pages, dst, 12, "kernel", is_draft=True)
        for t, ref in zip(tensors, refs):
            torch.testing.assert_close(t[dst], ref, rtol=0, atol=0)

    def test_gathers_match_flashinfer(self):
        def indices(*values):
            return torch.tensor(values, dtype=torch.int32, device="cuda")

        x = torch.randn(256, 2, 256, device="cuda", dtype=torch.bfloat16)
        g = torch.tensor([0.025], device="cuda")
        a, b, _ = NVFP4KVQuantizeUtil.quantize(x, g)
        src = torch.arange(64, 192, device="cuda")
        ref = NVFP4KVQuantizeUtil.dequantize(a, b, g)[src]
        y = nvfp4_gather_dequant(a, b, g, src, torch.bfloat16)
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        idx = torch.arange(128, device="cuda", dtype=torch.int32).reshape(2, 64)
        k, v = torch.zeros_like(y), torch.zeros_like(y)
        qwen_sparse_kv_extraction_compact_nvfp4_triton(
            a,
            a,
            b,
            b,
            g,
            g,
            src.int().repeat(2, 1),
            indices(0, 1),
            idx,
            indices(128, 128),
            indices(0, 64, 128),
            k,
            v,
            2,
            64,
        )
        for val in (k, v):
            torch.testing.assert_close(val, ref, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
