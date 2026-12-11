"""CPU checks for a disk reload of a host PLE table that took the early read.

Review finding r4892476296 claimed that after an early-read startup, a later
``update_weights_from_disk`` could report the adopted table's old rows as
already read and leave the new checkpoint's rows out of the table, because
``_ADOPTED``/``_COVERED`` stay set. This file exercises the supported reload
path itself -- ``WeightUpdater.update_weights_from_disk`` →
``DefaultModelLoader.Source.init_new`` → the disk source iterator -- over real
safetensors shards whose payloads are replaced in place at the same existing
path (an A→B→A roundtrip plus a third payload), with the direct-fill switch on
so coverage reused from startup would actually skip the re-read.

What the wiring guarantees, and what these tests pin: ``Source.init_new`` does
not capture the startup-attached ``ple_direct_fill``, so a reload's host-RAM
run has no filler, never asks ``already_read``, and hands every PLE file to the
CPU reader, whose fresh tensors the model's placement copies into the very
adopted mapping. The mapping itself is neither reset nor unmapped by the
reload, and a checkpoint whose layers repacked their scales is still rejected
before a byte moves. Only the FastSafetensors GPU-side reader (a CUDA library
with no CPU here) and the runtime-config bag the loader reads its
disable-mmap/prefetch flags from are stood in; the source, the host-RAM
partitioning, the coverage gate, the planning, the reading and the placement
are the real ones.
"""

import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_loader import loader as loader_module
from sglang.srt.model_loader import ple_direct_reader
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import safetensors_weights_iterator
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from test_ple_early_read import (
    EARLY_ENV,
    PADDING_ROWS,
    SCALE_KEY,
    _fp8_bytes,
    _model_tree,
    _raw,
    _shard_key,
    _write_shard,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
# The fixture tree is layer 0 of the raw (non-VL) spelling load_weights accepts.
_PRE = "model.layers.0.ple.ple_embedding"
_NUM_SYNC_SHARDS = 5
_TARGET_BULK = "model-00002.safetensors"
# Same five shards, same shapes, every payload: a reload swaps bytes only.
_SHARD_FILES = (
    "model-early-00001.safetensors",
    "model-early-00009.safetensors",
    "model-early-00010.safetensors",
)
_CONFIG = {
    "architectures": ["Qwen4ExpForConditionalGeneration"],
    "model_type": "qwen4_exp",
    "text_config": {"ple_layer_ids": [0], "split_ngram_parts": _NUM_SYNC_SHARDS},
}


class PleEarlyReadDiskReloadTestCase(CustomTestCase):
    """A model whose adopted table is reloaded from disk, in place, repeatedly."""

    def setUp(self):
        ple_direct_reader.reset_early_read()
        self._dirs = []

    def tearDown(self):
        ple_direct_reader.reset_early_read()
        for path in self._dirs:
            shutil.rmtree(path, ignore_errors=True)

    def _adopted_model(self, shard_rows=4, dim=6):
        """A qualified early-read startup whose table the model has adopted."""
        self._shard_rows = shard_rows
        self._dim = dim
        self.folder = self._dir()
        # Checkpoint A sits where the model is loaded from; B and C are staged
        # beside it and copied over A's shard files when a reload swaps payloads.
        self._payloads = {}
        for name, seed in (("A", 101), ("B", 202), ("C", 303)):
            # B and C are written beside the model and copied over A's shard
            # files on reload; A is written where the model is loaded from.
            dir_for_payload = self.folder if name == "A" else self._dir()
            self._payloads[name] = self._write_payload(dir_for_payload, seed=seed)
        # The launch that qualifies for the early read, then the claim that
        # makes the model's pinned table the read's one mapping.
        self.assertTrue(
            ple_direct_reader.start_early_read_from_server_args(
                SimpleNamespace(
                    model_path=self.folder,
                    ple_offload_embedding=True,
                    load_format="fastsafetensors",
                    tp_size=1,
                    pp_size=1,
                ),
                dict(EARLY_ENV),
            )
        )
        adopted = ple_direct_reader.claim_early_table(
            self._table_shape(), torch.float8_e4m3fn
        )
        self.assertIsNotNone(adopted, str(ple_direct_reader._EARLY_READER))
        self._buf, raw = adopted
        self.table = raw.view(torch.float8_e4m3fn).view(*self._table_shape())
        # The allocation the startup read adopted, as captured BEFORE the model
        # takes it: the reload checks write into this and only this.
        self._adopted_base = ple_direct_reader._ADOPTED.base
        self._adopted_mapping = ple_direct_reader._ADOPTED.mapping
        root = _model_tree(self.table.shape[0], _NUM_SYNC_SHARDS, self.table)
        # The two config marks load_weights consults besides the shard split;
        # the fixture's namespace carries no more of the model config than this.
        root.config.tie_word_embeddings = False
        root.config.encoder_only = False
        root.language_model_only = False
        # What load_model_utils copies off ServerArgs for an offloaded table:
        # with these, the model's own host_ram_key_hints property routes the PLE
        # files off FastSafetensors, as it does in a real launch, and the
        # filler's TP1 gate can be snapshotted where the group is patched.
        root.config.text_config.ple_offload_embedding = True
        root.config.text_config.ple_layer_ids = [0]
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        ):
            filler = root.ple_direct_fill
            filler._supported()  # snapshot the TP1 gate outside the patch
        self.model = root
        self.assertTrue(ple_direct_reader.early_read_adopted())
        # The startup's own completion handoff: the host-RAM run takes it at its
        # entry, and a reload reaches the same memoised call from its placement.
        self.assertTrue(ple_direct_reader.finish_early_read())
        self.assertEqual(
            self.table.view(torch.uint8).numpy().tobytes(),
            self._expected_bytes(self._payloads["A"]),
            "the startup read filled the adopted table",
        )
        # One updater, one model config, across every reload: the persistent
        # engine lifetime, not a fresh one per update.
        self.updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=ModelConfig(model_path=self.folder, dtype="bfloat16"),
            custom_weight_loaders={},
            get_model=lambda: self.model,
            update_model_fields=lambda model, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: SimpleNamespace(
                server_args=SimpleNamespace(weight_cache_mode="off")
            ),
        )

    def _registered_table(self):
        """The pinned table as the model holds it NOW, through its own module map."""
        for _name, module in self.model.named_modules():
            if isinstance(module, qwen4_exp.Qwen4ExpPinnedHostEmbedding):
                return module.weight.data
        self.fail("the model no longer registers a pinned host table")

    def _dir(self):
        path = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(path)
        return path

    def _table_shape(self):
        # Five shards of `shard_rows` rows, the last one a single row, plus the
        # padding tail the table holds beyond the checkpoint.
        return (4 * self._shard_rows + 1 + PADDING_ROWS, self._dim)

    def _write_payload(self, folder, seed):
        """One complete checkpoint payload: three row shards, a scale, a bulk file."""
        tensors = {
            idx: _fp8_bytes(1 if idx == 4 else self._shard_rows, self._dim, seed + idx)
            for idx in range(_NUM_SYNC_SHARDS)
        }
        scale = torch.tensor([2.5], dtype=torch.bfloat16)
        _write_shard(folder, _SHARD_FILES[0], {_shard_key(_PRE, 0): tensors[0]})
        _write_shard(
            folder,
            _SHARD_FILES[1],
            {
                _shard_key(_PRE, 1): tensors[1],
                _shard_key(_PRE, 2): tensors[2],
                SCALE_KEY: scale,
            },
        )
        _write_shard(
            folder,
            _SHARD_FILES[2],
            {_shard_key(_PRE, 3): tensors[3], _shard_key(_PRE, 4): tensors[4]},
        )
        _write_shard(folder, _TARGET_BULK, {_TARGET_BULK: torch.ones(2, 2)})
        # The index and config the early plan, the qualified-launch gate and
        # ModelConfig read, naming the same files in every payload.
        weight_map = {}
        for name in _SHARD_FILES + (_TARGET_BULK,):
            header, _ = ple_direct_reader.read_header(os.path.join(folder, name))
            weight_map.update({key: name for key in header if key != "__metadata__"})
        with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f)
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump(_CONFIG, f)
        # The payload's shard bytes, kept so a reload can write them over the
        # model's own files at the same existing paths.
        tensors["__files__"] = {
            name: open(os.path.join(folder, name), "rb").read() for name in _SHARD_FILES
        }
        return tensors

    def _expected_bytes(self, tensors):
        return b"".join(
            _raw(tensors[i]) for i in range(_NUM_SYNC_SHARDS)
        ) + b"\x00" * (PADDING_ROWS * self._dim)

    def _swap_payload(self, payload):
        """Replace the model's own shards in place: same paths, same shapes, new bytes."""
        for name, blob in self._payloads[payload]["__files__"].items():
            with open(os.path.join(self.folder, name), "wb") as f:
                f.write(blob)

    def _reload(self, payload):
        """``update_weights_from_disk`` against the same path, on the real wiring.

        Returns (host-reader calls, FastSafetensors files, ok, message): the
        payload's shards are moved over the model's own first, so the only
        difference the engine can see is bytes.
        """
        self._swap_payload(payload)
        opened, gpu_reads = [], []

        def cpu_spy(paths, **kwargs):
            opened.append(sorted(os.path.basename(p) for p in paths))
            return safetensors_weights_iterator(paths, disable_mmap=True)

        def fast_iterator(paths, **kwargs):
            for path in sorted(paths):
                gpu_reads.append(os.path.basename(path))
                yield from safetensors_weights_iterator([path], disable_mmap=True)

        # The runtime-config bag a real launch publishes, as far as the loader
        # reads it: the reader flags and nothing else.
        flags = SimpleNamespace(
            weight_loader_disable_mmap=True,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
            weight_loader_drop_cache_after_load=False,
            model_checksum=None,
        )
        spies = [
            mock.patch.object(loader_module, "safetensors_weights_iterator", cpu_spy),
            mock.patch.object(
                loader_module,
                "buffered_multi_thread_safetensors_weights_iterator",
                cpu_spy,
            ),
            mock.patch.object(
                loader_module, "fastsafetensors_weights_iterator", fast_iterator
            ),
            mock.patch.object(loader_module, "get_model", lambda: flags),
            mock.patch.object(loader_module, "get_server_args", lambda: None),
            # On purpose: were the reload's source to carry the startup filler,
            # startup coverage would take the hand-over path and be visible.
            mock.patch.dict(os.environ, {"SGLANG_PLE_DIRECT_FILL": "1"}),
        ]
        for spy in spies:
            spy.start()
        try:
            ok, message = self.updater.update_weights_from_disk(
                self.folder, load_format="fastsafetensors"
            )
        finally:
            for spy in reversed(spies):
                spy.stop()
        return opened, gpu_reads, ok, message

    def test_reload_rereads_the_adopted_table_at_the_same_path(self):
        self._adopted_model()
        for payload in ("B", "A", "C", "A"):
            with self.subTest(payload=payload):
                opened, gpu_reads, ok, message = self._reload(payload)
                self.assertTrue(ok, message)
                self.assertEqual(
                    opened,
                    [sorted(_SHARD_FILES)],
                    "every PLE file went back to the CPU reader: startup "
                    "coverage did not hand the new rows over unread",
                )
                self.assertEqual(gpu_reads, [_TARGET_BULK])
                # The model's OWN registered weight, re-fetched by module name:
                # bytes and storage address checked against the allocation the
                # startup adopted, so a reload that wrote the old allocation and
                # then rebound the parameter cannot pass for one that kept it.
                registered = self._registered_table()
                self.assertEqual(
                    registered.view(torch.uint8).numpy().tobytes(),
                    self._expected_bytes(self._payloads[payload]),
                    "the model's table holds the bytes of the payload it just reloaded",
                )
                self.assertEqual(
                    registered.untyped_storage().data_ptr(),
                    self._adopted_base,
                    "the reload wrote the mapping the startup adopted, in the "
                    "parameter the model still registers",
                )
                self.assertEqual(registered.shape, self._table_shape())
                self.assertIs(
                    ple_direct_reader._ADOPTED.mapping,
                    self._adopted_mapping,
                    "the adopted mapping object is still the one the reader holds",
                )
        # The adopted table is still the model's own, and still readable, after
        # the roundtrip: no reset, no unmap, no second mapping.
        self.assertTrue(ple_direct_reader.early_read_adopted())
        self.assertIsNotNone(ple_direct_reader._ADOPTED.mapping)

    def test_the_startup_filler_does_treat_swapped_rows_as_covered(self):
        """The finding's premise, held to: coverage IS stale for the filler the
        startup attaches -- which is exactly why the reload attaches none."""
        self._adopted_model()
        self._swap_payload("B")
        # The reason the reload above cannot hit that stale answer: the source
        # it builds carries no filler, so the host-RAM run has no hand-over path.
        source = DefaultModelLoader.Source.init_new(
            self.updater.model_config, self.model
        )
        self.assertIsNone(
            source.ple_direct_fill,
            "the reload's source keeps the pure reader contract",
        )
        with mock.patch.dict(os.environ, {"SGLANG_PLE_DIRECT_FILL": "1"}):
            for name in _SHARD_FILES:
                path = os.path.join(self.folder, name)
                planned = ple_direct_reader.plan_shard(
                    path, self.model._ple_direct_destination
                )
                self.assertIsNotNone(planned, name)
                rows, _residual = planned
                self.assertTrue(
                    ple_direct_reader.already_read(path, rows),
                    "%s: coverage checks path, range and destination only" % name,
                )
        # And a hand-over on that answer is what leaves the OLD rows in place:
        # the bytes on disk changed, the table's do not, unless someone reads.
        self.assertNotEqual(
            self.table.view(torch.uint8).numpy().tobytes(),
            self._expected_bytes(self._payloads["B"]),
        )
        # The reload that follows reads them, which is the whole difference
        # (the gate snapshot patch stays on so a source that DID carry the
        # filler answers the gate instead of failing it).
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        ):
            opened, _gpu_reads, ok, message = self._reload("B")
        self.assertTrue(ok, message)
        self.assertEqual(opened, [sorted(_SHARD_FILES)])
        self.assertEqual(
            self.table.view(torch.uint8).numpy().tobytes(),
            self._expected_bytes(self._payloads["B"]),
        )


    def test_a_packed_layer_still_rejects_the_reload(self):
        """The real gate, not a stand-in: a layer holding the packed marker the
        SM12x Penny selector sets is refused by the quant method that sets it."""
        self._adopted_model()
        before = self.table.view(torch.uint8).numpy().tobytes()
        module = torch.nn.Module()
        # The method instance the NVFP4 MoE path creates, as a loaded layer
        # holds it, and the marker its own post-load hook raises.
        module.quant_method = ModelOptNvFp4FusedMoEMethod.__new__(
            ModelOptNvFp4FusedMoEMethod
        )
        module._sm12x_nvfp4_scales_packed = True
        self.model.model.layers.append(module)
        opened, gpu_reads, ok, message = self._reload("B")
        self.assertFalse(ok)
        self.assertIn("expert block scales are packed", message)
        self.assertEqual(
            (opened, gpu_reads),
            ([], []),
            "the rejection preceded BOTH readers: no file was opened at all",
        )
        self.assertEqual(
            self._registered_table().view(torch.uint8).numpy().tobytes(),
            before,
            "a rejected update leaves the adopted table exactly as it was",
        )


if __name__ == "__main__":
    unittest.main()
