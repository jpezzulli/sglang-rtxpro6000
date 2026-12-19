"""Native SM120 QK vs FP32 on the same packed Flash-Next pool."""

import unittest
from itertools import pairwise

import torch

from sglang.srt.layers.attention.qsa.native_fp4 import native_attention
from sglang.srt.layers.attention.qsa.nvfp4_kv import reference_dequant
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def case(rows, width, prefix=False):
    torch.manual_seed(246 + rows)
    slots = 4096
    q = torch.randn(rows, 24, 256, device="cuda", dtype=torch.bfloat16)
    codes = torch.randint(256, (2, slots, 2, 128), device="cuda", dtype=torch.uint8)
    sf = torch.rand(2, slots, 2, 16, device="cuda").add_(0.25)
    sf = sf.to(torch.float8_e4m3fn).view(torch.uint8)
    kg, vg = torch.tensor([0.375, 0.1875], device="cuda").split(1)
    pool = (codes[0], codes[1], sf[0], sf[1], kg, vg)
    mapping = torch.stack(
        [torch.randperm(slots, device="cuda") for _ in range(3)]
    ).int()
    idx = torch.arange(width, device="cuda", dtype=torch.int32).repeat(rows, 1)
    idx[:, 1::17] = -1
    idx[:, -1] = 4096
    if rows > 1:
        idx[1] = -1
    if prefix:
        req = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
        lens = torch.tensor([17, 3072], device="cuda", dtype=torch.int32)
        cu = torch.tensor([0, 3, rows], device="cuda", dtype=torch.int32)
    else:
        req = torch.arange(rows, device="cuda", dtype=torch.int32) % 3
        lens = 3072 - torch.arange(rows, device="cuda", dtype=torch.int32)
        cu = None
    return q, pool, idx, mapping, req, lens, 1 / 16, cu


def reference(q, pool, idx, mapping, req, lens, scale, cu):
    kc, vc, ks, vs, kg, vg = pool
    k = reference_dequant(kc, ks, kg)
    v = reference_dequant(vc, vs, vg)
    out = torch.zeros_like(q, dtype=torch.float32)
    bounds = list(range(len(q) + 1)) if cu is None else cu.tolist()
    for b, (first, end) in enumerate(pairwise(bounds)):
        for r in range(first, end):
            pos = idx[r]
            valid = (pos >= 0) & (pos <= lens[b] - end + r)
            slots = mapping[req[b], pos[valid].long()].long()
            qr = q[r].float().view(2, 12, 256)
            logits = (qr @ k[slots].permute(1, 2, 0)) * scale
            out[r] = (logits.softmax(-1) @ v[slots].transpose(0, 1)).reshape(24, 256)
    return out


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "requires SM120",
)
class TestNativeFP4(unittest.TestCase):
    def check_output(self, args, result):
        expected = reference(*args)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(result.shape, expected.shape)
        err = (result.float() - expected).norm() / expected.norm()
        self.assertLess(err.item(), 0.015)
        if len(result) > 1:
            self.assertEqual(result[1].count_nonzero().item(), 0)

    def test_direct_reads(self):
        for rows, width, prefix in [
            (1, 2051, False),
            (8, 2048, False),
            (13, 2051, True),
        ]:
            args = case(rows, width, prefix)
            self.check_output(args, native_attention(*args))

    def test_replay_reads_new_scales_and_indices(self):
        args = case(4, 2051)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            native_attention(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = native_attention(*args)
        args[1][4].mul_(0.5)
        args[1][5].mul_(2)
        args[2][:, 32:] = -1
        args[4].zero_()
        graph.replay()
        self.check_output(args, result)

    def test_resume_after_empty_tiles(self):
        # The final three positions revisit split zero after two empty tiles.
        args = case(1, 2051)
        args[2].fill_(-1)
        args[2][0, -3:] = torch.arange(33, 36, device="cuda")
        self.check_output(args, native_attention(*args))

    def test_shared_mtp_tail_replay(self):
        for width in (2055, 2059):
            with self.subTest(width=width):
                args = case(1, width)
                idx = args[2]
                idx.copy_(torch.arange(width, device="cuda"))
                idx[:, 2051:] = -1
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self.assertIsNotNone(native_attention(*args))
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = native_attention(*args)
                graph.replay()
                self.check_output(args, result)
                idx[:, 2051:] = torch.arange(2051, width, device="cuda")
                graph.replay()
                self.check_output(args, result)

    def test_unsupported_heads_fall_back(self):
        q, *args = case(1, 32)
        self.assertIsNone(native_attention(q[:, :16], *args))

    def test_large_verify_workspace(self):
        # A full 32-way split needs 96.75 MiB for 128 rows. At this batch
        # size row parallelism should keep scratch below half that even on
        # the 188-SM RTX PRO 6000.
        args = case(128, 2051)
        native_attention(*args)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        result = native_attention(*args)
        peak = torch.cuda.max_memory_allocated() - before
        self.assertLess(peak, 48 * 1024**2)
        self.check_output(args, result)

    def test_maximum_v_uniform_weights(self):
        args = case(1, 32)
        args[0].zero_()
        args[1][1].fill_(0x77)
        args[1][3].fill_(0x7E)
        args[2].copy_(torch.arange(32, device="cuda"))
        self.check_output(args, native_attention(*args))


if __name__ == "__main__":
    unittest.main()
