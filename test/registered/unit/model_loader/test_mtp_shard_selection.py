"""Unit tests for key-hint safetensors shard selection for MTP draft loading
(3.2 candidate) and the upstream NVFP4 scale swizzle device backport."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import safetensors.torch
import torch

from sglang.srt.layers.quantization import utils as quant_utils
from sglang.srt.layers.quantization.utils import swizzle_blockscale
from sglang.srt.model_loader import loader as loader_module
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import (
    filter_safetensors_files_by_key_hints,
    safetensors_weights_iterator,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

INDEX_NAME = "model.safetensors.index.json"


def _write_shard(folder, name, tensors):
    safetensors.torch.save_file(tensors, os.path.join(folder, name))
    return os.path.join(folder, name)


def _write_index(folder, weight_map):
    with open(os.path.join(folder, INDEX_NAME), "w") as f:
        json.dump({"weight_map": weight_map}, f)


def _mixed_checkpoint(folder):
    """Three shards: MTP keys live inside shard 2, mixed with target keys."""
    s1 = _write_shard(
        folder,
        "model-00001-of-00003.safetensors",
        {"layers.0.q_proj.weight": torch.ones(2)},
    )
    s2 = _write_shard(
        folder,
        "model-00002-of-00003.safetensors",
        {
            "layers.0.k_proj.weight": torch.ones(2) * 2,
            "mtp.fc.weight": torch.ones(2) * 3,
            "mtp.layers.0.gate.weight": torch.ones(2) * 4,
        },
    )
    s3 = _write_shard(
        folder,
        "model-00003-of-00003.safetensors",
        {"layers.1.q_proj.weight": torch.ones(2) * 5},
    )
    _write_index(
        folder,
        {
            "layers.0.q_proj.weight": os.path.basename(s1),
            "layers.0.k_proj.weight": os.path.basename(s2),
            "mtp.fc.weight": os.path.basename(s2),
            "mtp.layers.0.gate.weight": os.path.basename(s2),
            "layers.1.q_proj.weight": os.path.basename(s3),
        },
    )
    return [s1, s2, s3]


def _partial_index_checkpoint(folder):
    """Review-1 regression: a real MTP key is missing from the index weight_map.

    Shard A holds target.weight AND mtp.fc_hidden.weight; the index maps
    target.weight->A and (elsewhere) mtp.fc_embedding.weight->B, omitting
    mtp.fc_hidden.weight. Stock loads A and B and the draft sees both MTP
    tensors, so any selection that trusts the index over the shard header
    silently loses mtp.fc_hidden.weight.
    """
    a = _write_shard(
        folder,
        "model-a.safetensors",
        {
            "target.weight": torch.ones(2),
            "mtp.fc_hidden.weight": torch.ones(2) * 7,
        },
    )
    b = _write_shard(
        folder,
        "model-b.safetensors",
        {"mtp.fc_embedding.weight": torch.ones(2) * 8},
    )
    c = _write_shard(
        folder,
        "model-c.safetensors",
        {"layers.9.q_proj.weight": torch.ones(2)},
    )
    _write_index(
        folder,
        {
            "target.weight": os.path.basename(a),
            "mtp.fc_embedding.weight": os.path.basename(b),
            "layers.9.q_proj.weight": os.path.basename(c),
        },
    )
    return [a, b, c]


class TestFilterSafetensorsFilesByKeyHints(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_mixed_shard_keeps_all_matching_tensors(self):
        files = _mixed_checkpoint(self.folder)

        with self.assertLogs(
            "sglang.srt.model_loader.weight_utils", level="INFO"
        ) as logs:
            selected = filter_safetensors_files_by_key_hints(files, ("mtp",))
        self.assertEqual(selected, [files[1]])
        self.assertIn("loading 1 of 3 safetensors files", logs.output[0])

        # The retained mixed shard still yields every relevant tensor, with values.
        weights = dict(safetensors_weights_iterator(selected))
        self.assertTrue(torch.equal(weights["mtp.fc.weight"], torch.ones(2) * 3))
        self.assertTrue(
            torch.equal(weights["mtp.layers.0.gate.weight"], torch.ones(2) * 4)
        )
        # Target key in the same shard is present but ignored downstream; keys
        # from skipped shards never reach the consumer at all.
        self.assertNotIn("layers.1.q_proj.weight", weights)

    def test_header_is_authoritative_over_partial_index(self):
        # Shard A's mtp.fc_hidden.weight is NOT in the index; A's header says
        # otherwise, so A must survive the selection alongside B.
        files = _partial_index_checkpoint(self.folder)

        selected = filter_safetensors_files_by_key_hints(files, ("mtp",))
        self.assertEqual(selected, [files[0], files[1]])

        weights = dict(safetensors_weights_iterator(selected))
        self.assertTrue(torch.equal(weights["mtp.fc_hidden.weight"], torch.ones(2) * 7))
        self.assertTrue(
            torch.equal(weights["mtp.fc_embedding.weight"], torch.ones(2) * 8)
        )

    def test_multiple_hints_and_order_preserved(self):
        files = _mixed_checkpoint(self.folder)
        # Hint matching two shards: order follows the input list, not the OS.
        selected = filter_safetensors_files_by_key_hints(files, ("mtp", "layers.1"))
        self.assertEqual(selected, [files[1], files[2]])

    def test_no_matching_keys_keeps_all_files(self):
        # Checkpoint whose shards hold no hint key at all: the draft would load
        # nothing today, so keep the exact existing full scan.
        files = _write_shard(
            self.folder,
            "model-only.safetensors",
            {"layers.0.q_proj.weight": torch.ones(1)},
        )
        selected = filter_safetensors_files_by_key_hints([files], ("mtp",))
        self.assertEqual(selected, [files])

    def test_missing_index_still_selects_by_header(self):
        # No index on disk at all: stock eligibility is unchanged (all files),
        # and header selection does not need an index.
        s1 = _write_shard(
            self.folder, "model-1.safetensors", {"mtp.fc.weight": torch.ones(1)}
        )
        s2 = _write_shard(
            self.folder, "model-2.safetensors", {"layers.0.q.weight": torch.ones(1)}
        )

        selected = filter_safetensors_files_by_key_hints([s1, s2], ("mtp",))
        self.assertEqual(selected, [s1])

    def test_unreadable_header_file_is_kept(self):
        # A file that is not readable safetensors must stay in the list so the
        # normal load path raises the same error the stock loader would raise.
        files = _mixed_checkpoint(self.folder)
        corrupt = os.path.join(self.folder, "model-corrupt.safetensors")
        with open(corrupt, "w") as f:
            f.write("not a safetensors file")

        selected = filter_safetensors_files_by_key_hints(files + [corrupt], ("mtp",))
        self.assertEqual(selected, [files[1], corrupt])

    def test_separate_mtp_file_outside_index_is_kept(self):
        # mtp.safetensors packaged outside the index (maybe_add_mtp_safetensors
        # style): its header carries the MTP keys, so it survives selection.
        files = _mixed_checkpoint(self.folder)
        extra = _write_shard(
            self.folder, "mtp.safetensors", {"mtp.fc.weight": torch.ones(1)}
        )

        selected = filter_safetensors_files_by_key_hints(files + [extra], ("mtp",))
        self.assertEqual(selected, [files[1], extra])


class TestLoaderWiring(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _load_config(self):
        from sglang.srt.configs.load_config import LoadConfig

        return LoadConfig(load_format="auto")

    def _model_config(self, architectures):
        return SimpleNamespace(
            model_path=self.folder,
            revision=None,
            hf_config=SimpleNamespace(
                architectures=architectures, num_nextn_predict_layers=0
            ),
        )

    def _run_iterator(self, source, opened):
        real_iterator = loader_module.safetensors_weights_iterator

        def spy(paths, *args, **kwargs):
            opened.extend(paths)
            kwargs.pop("max_workers", None)
            return real_iterator(paths, *args, **kwargs)

        fake_bag = SimpleNamespace(
            weight_loader_disable_mmap=False,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=0,
            weight_loader_drop_cache_after_load=False,
        )
        with mock.patch.object(
            loader_module, "safetensors_weights_iterator", spy
        ), mock.patch.object(
            loader_module, "buffered_multi_thread_safetensors_weights_iterator", spy
        ), mock.patch.object(
            loader_module, "get_model", lambda: fake_bag
        ), mock.patch.object(
            loader_module, "get_server_args", lambda: None
        ):
            return dict(
                loader_module.DefaultModelLoader(
                    self._load_config()
                )._get_weights_iterator(source)
            )

    def test_source_init_new_reads_model_attr(self):
        model_config = SimpleNamespace(model_path=self.folder, revision=None)
        hinted = SimpleNamespace(load_key_hints=["mtp"])
        plain = SimpleNamespace()

        source = DefaultModelLoader.Source.init_new(model_config, hinted)
        self.assertEqual(source.load_key_hints, ("mtp",))
        source = DefaultModelLoader.Source.init_new(model_config, plain)
        self.assertIsNone(source.load_key_hints)

    def test_draft_class_declares_hints_and_siblings_do_not(self):
        from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        # The instantiating draft provides the positive scope signal...
        self.assertEqual(Qwen4ExpForCausalLMMTP.load_key_hints, ("mtp",))
        # ...while the sibling MTP/27B-DFlash drafts and other loaders' models
        # keep the current full-shard behavior.
        self.assertFalse(hasattr(Qwen3_5ForCausalLMMTP, "load_key_hints"))
        self.assertFalse(hasattr(DFlashDraftModel, "load_key_hints"))
        self.assertFalse(hasattr(DFlash2DraftModel, "load_key_hints"))

    def test_loader_level_partial_index_loses_no_mtp_tensor(self):
        # Public-API reproduction of the review-1 regression: the draft source
        # must open BOTH shards carrying MTP tensors even though the index
        # omits mtp.fc_hidden.weight. Red on the first (index-based) candidate.
        files = _partial_index_checkpoint(self.folder)
        source = DefaultModelLoader.Source(
            model_or_path=self.folder,
            revision=None,
            model_config=self._model_config(["Qwen4ExpForCausalLMMTP"]),
            load_key_hints=("mtp",),
        )

        opened = []
        weights = self._run_iterator(source, opened)

        self.assertEqual(opened, [files[0], files[1]])
        self.assertTrue(torch.equal(weights["mtp.fc_hidden.weight"], torch.ones(2) * 7))
        self.assertTrue(
            torch.equal(weights["mtp.fc_embedding.weight"], torch.ones(2) * 8)
        )

    def test_loader_level_skips_unneeded_shards(self):
        files = _mixed_checkpoint(self.folder)
        source = DefaultModelLoader.Source(
            model_or_path=self.folder,
            revision=None,
            model_config=self._model_config(["Qwen4ExpForCausalLMMTP"]),
            load_key_hints=("mtp",),
        )

        opened = []
        weights = self._run_iterator(source, opened)

        self.assertEqual(opened, [files[1]])
        self.assertEqual(
            set(weights),
            {"layers.0.k_proj.weight", "mtp.fc.weight", "mtp.layers.0.gate.weight"},
        )

    def test_loader_without_hints_loads_every_shard(self):
        files = _mixed_checkpoint(self.folder)
        source = DefaultModelLoader.Source(
            model_or_path=self.folder,
            revision=None,
            model_config=self._model_config(["Qwen4ExpForCausalLM"]),
        )

        weights = self._run_iterator(source, [])

        self.assertEqual(
            set(weights),
            {
                "layers.0.q_proj.weight",
                "layers.0.k_proj.weight",
                "mtp.fc.weight",
                "mtp.layers.0.gate.weight",
                "layers.1.q_proj.weight",
            },
        )

    def test_malformed_index_fails_loud_on_normal_path(self):
        # Guard: the stock loader still raises on a malformed index; the key-hint
        # selection must not swallow it.
        files = _mixed_checkpoint(self.folder)
        with open(os.path.join(self.folder, INDEX_NAME), "w") as f:
            f.write("{not json")
        source = DefaultModelLoader.Source(
            model_or_path=self.folder,
            revision=None,
            model_config=self._model_config(["Qwen4ExpForCausalLMMTP"]),
            load_key_hints=("mtp",),
        )

        with self.assertRaises(Exception):
            self._run_iterator(source, [])
        del files


class TestSwizzleBlockscaleDevice(unittest.TestCase):
    """CPU verification of the sgl-project/sglang#39141 backport: padding must
    be allocated on the input tensor's device (scale.device), not always CPU.
    The final ``.contiguous().cuda()`` device contract is unchanged; the
    CUDA-side leg is GPU-unverified here (no accelerator on this host)."""

    def _capture_zeros(self, scale):
        real_zeros = torch.zeros
        captured = {}

        def spy(shape, *args, **kwargs):
            captured["shape"] = shape
            captured.update(kwargs)
            return real_zeros(shape, *args, **kwargs)

        with mock.patch.object(quant_utils.torch, "zeros", spy), mock.patch.object(
            torch.Tensor, "cuda", lambda self, *a, **k: self
        ):
            out = swizzle_blockscale(scale)
        return captured, out

    def test_padding_allocated_on_scale_device(self):
        scale = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
        scale = scale.to(torch.float8_e4m3fn)

        captured, out = self._capture_zeros(scale)
        self.assertEqual(captured.get("device"), scale.device)
        # Padding zero rows/cols only; original values survive the swizzle.
        self.assertEqual(tuple(captured["shape"]), (1, 128, 8))
        self.assertEqual(out.shape, (128, 8))

    def test_2d_input_unsqueezed_layout_unchanged(self):
        scale = torch.zeros(130, 6, dtype=torch.float8_e4m3fn)
        captured, out = self._capture_zeros(scale)
        self.assertEqual(captured.get("device"), scale.device)
        self.assertEqual(out.shape, (256, 8))

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
    def test_cuda_scale_stays_on_gpu(self):
        scale = torch.zeros(130, 6, dtype=torch.float8_e4m3fn, device="cuda")
        out = swizzle_blockscale(scale)
        self.assertEqual(out.device, scale.device)


if __name__ == "__main__":
    unittest.main()
