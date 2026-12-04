"""Unit tests for key-hint safetensors shard selection for MTP draft loading
(3.2 candidate), the CPU-reader route for host-RAM (offloaded PLE n-gram) weights
under FastSafetensors, and the upstream NVFP4 scale swizzle device backport."""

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
    partition_safetensors_files_by_key_hints,
    safetensors_weights_iterator,
)
from sglang.srt.models.qwen4_exp import (
    PLE_HOST_RAM_KEY_HINTS,
    Qwen4ExpForConditionalGeneration,
)
from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP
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


# The hints the model itself declares, matched against the keys it reads.
PLE_HINTS = PLE_HOST_RAM_KEY_HINTS
PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
PLE_TABLE_KEY = (
    "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_7.weight"
)
PLE_SHARD0_KEY = PLE_PREFIX + "shard_0.weight"
PLE_SCALE_KEY = PLE_PREFIX + "weight_scale"
PREPARED_SCALE_KEY = (
    "model.language_model.layers.5.ple.ple_embedding.ngram_embedding.weight_scale"
)
EXPERT1_KEY = "model.language_model.layers.1.mlp.experts.0.down_proj.weight"
EXPERT2_KEY = "model.language_model.layers.2.mlp.experts.0.down_proj.weight"
EXPERT3_KEY = "model.language_model.layers.3.mlp.experts.0.down_proj.weight"
EXPERT4_KEY = "model.language_model.layers.5.mlp.experts.0.down_proj.weight"
# The reader entry points the loader may pick, by the name it calls them.
BUFFERED = "buffered_multi_thread_safetensors_weights_iterator"
SERIAL = "safetensors_weights_iterator"
FAST = "fastsafetensors_weights_iterator"


def _ple_checkpoint(folder):
    """A Flash-Next checkpoint with an offloaded n-gram table in five shards
    whose names, count, order and storage dtype carry no meaning whatsoever.

    There is no index file at all, so only the shard headers can decide, and
    sorted order interleaves the readers. The last shard is what an NVMe prepared
    snapshot makes of the table: its 2-byte scale next to unrelated expert
    weights, with no rows to place in RAM.
    """
    return [
        _write_shard(folder, "part-a.safetensors", {EXPERT1_KEY: torch.ones(2)}),
        _write_shard(
            folder,
            "part-b.safetensors",
            {
                PLE_TABLE_KEY: torch.ones(2, 2).to(torch.float8_e4m3fn),
                PLE_SCALE_KEY: torch.ones(1),
            },
        ),
        _write_shard(
            folder,
            "part-c.safetensors",
            {PLE_SHARD0_KEY: torch.ones(2, 2) * 3, EXPERT2_KEY: torch.ones(2) * 4},
        ),
        _write_shard(folder, "part-d.safetensors", {EXPERT3_KEY: torch.ones(2) * 5}),
        _write_shard(
            folder,
            "part-e.safetensors",
            {PREPARED_SCALE_KEY: torch.ones(1), EXPERT4_KEY: torch.ones(2) * 6},
        ),
    ]


class TestPartitionSafetensorsFilesByKeyHints(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_runs_keep_order_and_take_mixed_shards_whole(self):
        files = _ple_checkpoint(self.folder)

        self.assertEqual(
            partition_safetensors_files_by_key_hints(files, PLE_HINTS),
            [(False, [files[0]]), (True, [files[1], files[2]]), (False, files[3:])],
        )

        # The mixed shard goes to the CPU reader whole, so its unrelated expert
        # weight arrives there rather than being read twice or lost, and the
        # scale-only shard of a prepared snapshot stays with the GPU reader.
        weights = dict(safetensors_weights_iterator([files[1], files[2]]))
        self.assertEqual(
            set(weights), {PLE_TABLE_KEY, PLE_SCALE_KEY, PLE_SHARD0_KEY, EXPERT2_KEY}
        )
        self.assertTrue(torch.equal(weights[EXPERT2_KEY], torch.ones(2) * 4))
        self.assertEqual(weights[PLE_TABLE_KEY].dtype, torch.float8_e4m3fn)

    def test_no_hint_key_matches_is_one_run_for_the_gpu_reader(self):
        files = _ple_checkpoint(self.folder)

        self.assertEqual(
            partition_safetensors_files_by_key_hints(files, ("visual.",)),
            [(False, files)],
        )

    def test_unreadable_header_names_the_file_instead_of_guessing(self):
        files = _ple_checkpoint(self.folder)
        corrupt = os.path.join(self.folder, "part-z.safetensors")
        with open(corrupt, "w") as f:
            f.write("not a safetensors file")

        with self.assertRaises(RuntimeError) as ctx:
            partition_safetensors_files_by_key_hints(files + [corrupt], PLE_HINTS)

        # A flaky header must not become a different routing decision per rank.
        self.assertIn(corrupt, str(ctx.exception))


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

    def _load_config(self, load_format="auto", extra_config=None):
        from sglang.srt.configs.load_config import LoadConfig

        return LoadConfig(
            load_format=load_format, model_loader_extra_config=extra_config or {}
        )

    def _model_config(self, architectures):
        return SimpleNamespace(
            model_path=self.folder,
            revision=None,
            hf_config=SimpleNamespace(
                architectures=architectures, num_nextn_predict_layers=0
            ),
        )

    def _run_iterator(
        self,
        source,
        opened,
        load_format="auto",
        extra_config=None,
        disable_mmap=False,
        drop_cache=False,
    ):
        """Run the loader's dispatch, recording the readers it used, in order.

        ``opened`` collects ``(reader, files)`` per call; ``self.reader_kwargs``
        keeps the keyword arguments of the last call to each reader.
        """
        real_iterator = loader_module.safetensors_weights_iterator
        self.reader_kwargs = {}

        def cpu_spy(name):
            def spy(paths, **kwargs):
                opened.append((name, list(paths)))
                self.reader_kwargs[name] = dict(kwargs)
                kwargs.pop("max_workers", None)
                return real_iterator(paths, **kwargs)

            return spy

        def fastsafetensors_spy(paths, **kwargs):
            # Stand in for the GPU path with the same keys and values, read here
            # on CPU, so a file the loader kept on that route still arrives.
            opened.append((FAST, list(paths)))
            self.reader_kwargs[FAST] = kwargs
            return iter(list(real_iterator(paths, disable_mmap=True)))

        fake_bag = SimpleNamespace(
            weight_loader_disable_mmap=disable_mmap,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=0,
            weight_loader_drop_cache_after_load=drop_cache,
        )
        with mock.patch.object(
            loader_module, "safetensors_weights_iterator", cpu_spy(SERIAL)
        ), mock.patch.object(
            loader_module,
            "buffered_multi_thread_safetensors_weights_iterator",
            cpu_spy(BUFFERED),
        ), mock.patch.object(
            loader_module, "fastsafetensors_weights_iterator", fastsafetensors_spy
        ), mock.patch.object(
            loader_module, "get_model", lambda: fake_bag
        ), mock.patch.object(
            loader_module, "get_server_args", lambda: None
        ):
            return dict(
                loader_module.DefaultModelLoader(
                    self._load_config(load_format, extra_config)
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

    def test_source_init_new_reads_host_ram_key_attr(self):
        model_config = SimpleNamespace(model_path=self.folder, revision=None)
        hinted = SimpleNamespace(host_ram_key_hints=["ngram_embedding"])

        source = DefaultModelLoader.Source.init_new(model_config, hinted)
        self.assertEqual(source.host_ram_key_hints, ("ngram_embedding",))
        self.assertIsNone(
            DefaultModelLoader.Source.init_new(
                model_config, SimpleNamespace(load_key_hints=["mtp"])
            ).host_ram_key_hints
        )

    def test_draft_class_declares_hints_and_siblings_do_not(self):
        from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP

        # The instantiating draft provides the positive scope signal...
        self.assertEqual(Qwen4ExpForCausalLMMTP.load_key_hints, ("mtp",))
        # ...while the sibling MTP/27B-DFlash drafts and other loaders' models
        # keep the current full-shard behavior.
        self.assertFalse(hasattr(Qwen3_5ForCausalLMMTP, "load_key_hints"))
        self.assertFalse(hasattr(DFlashDraftModel, "load_key_hints"))
        self.assertFalse(hasattr(DFlash2DraftModel, "load_key_hints"))
        # The draft has no PLE layer and inherits no host-RAM route either, so
        # target and draft keep their separate file sets.
        self.assertFalse(hasattr(Qwen4ExpForCausalLMMTP, "host_ram_key_hints"))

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

        self.assertEqual(opened, [(BUFFERED, [files[0], files[1]])])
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

        self.assertEqual(opened, [(BUFFERED, [files[1]])])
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

    def _host_ram_source(self):
        return DefaultModelLoader.Source(
            model_or_path=self.folder,
            revision=None,
            model_config=self._model_config(["Qwen4ExpForConditionalGeneration"]),
            host_ram_key_hints=PLE_HINTS,
        )

    def test_fastsafetensors_routes_table_shards_to_the_parallel_cpu_reader(self):
        files = _ple_checkpoint(self.folder)
        opened = []
        info_calls = []

        with mock.patch.object(
            loader_module.logger, "info", lambda *a, **k: info_calls.append(a)
        ):
            weights = self._run_iterator(
                self._host_ram_source(),
                opened,
                load_format="fastsafetensors",
                disable_mmap=True,
                drop_cache=True,
            )
        # The route is announced, so an operator can see which reader took which
        # file without timing the launch.
        self.assertTrue(
            any("CPU safetensors reader" in str(call) for call in info_calls),
            info_calls,
        )

        # Incoming order survives: files that want the same reader in a row are
        # one call, and a lone scale is no reason to move GiB of experts.
        self.assertEqual(
            opened,
            [(FAST, [files[0]]), (BUFFERED, [files[1], files[2]]), (FAST, files[3:])],
        )
        # The routed files get the ordinary CPU reader with the ordinary flags,
        # and no prefetch pass on top of a reader that scans each file once.
        self.assertEqual(
            self.reader_kwargs[BUFFERED],
            {
                "max_workers": DefaultModelLoader.DEFAULT_NUM_THREADS,
                "disable_mmap": True,
                "prefetch": False,
                "prefetch_num_threads": 0,
                "drop_cache_after_load": True,
            },
        )
        # Every key arrives exactly once, mixed weights of a table shard
        # included, so no payload is read by both readers.
        self.assertEqual(
            set(weights),
            {
                PLE_TABLE_KEY,
                PLE_SCALE_KEY,
                PLE_SHARD0_KEY,
                PREPARED_SCALE_KEY,
                EXPERT1_KEY,
                EXPERT2_KEY,
                EXPERT3_KEY,
                EXPERT4_KEY,
            },
        )
        self.assertTrue(torch.equal(weights[EXPERT2_KEY], torch.ones(2) * 4))
        self.assertTrue(torch.equal(weights[EXPERT4_KEY], torch.ones(2) * 6))
        self.assertEqual(weights[PLE_TABLE_KEY].dtype, torch.float8_e4m3fn)

    def test_routed_files_follow_the_cpu_reader_settings(self):
        _ple_checkpoint(self.folder)
        for extra_config, expected in (
            ({"enable_multithread_load": False}, SERIAL),
            ({"num_threads": 3}, BUFFERED),
        ):
            with self.subTest(**extra_config):
                opened = []

                self._run_iterator(
                    self._host_ram_source(),
                    opened,
                    load_format="fastsafetensors",
                    extra_config=extra_config,
                )

                self.assertEqual(opened[1][0], expected)
                if expected == BUFFERED:
                    self.assertEqual(self.reader_kwargs[BUFFERED]["max_workers"], 3)

    def test_fastsafetensors_with_eager_gpu_ple_stays_on_the_gpu_reader(self):
        # The local NVMe prepared snapshot: same load format, table not
        # offloaded, so nothing is moved and the prepared scale-only shard is
        # read where its expert weights are.
        files = _ple_checkpoint(self.folder)
        opened = []

        self._run_iterator(
            DefaultModelLoader.Source(
                model_or_path=self.folder,
                revision=None,
                model_config=self._model_config(["Qwen4ExpForConditionalGeneration"]),
            ),
            opened,
            load_format="fastsafetensors",
        )

        self.assertEqual(opened, [(FAST, files)])

    def test_the_ordinary_safetensors_route_ignores_the_hints(self):
        # Normal mmap selection never reaches the FastSafetensors branch, with
        # or without a model that offloads its n-gram table.
        files = _ple_checkpoint(self.folder)
        opened = []

        self._run_iterator(self._host_ram_source(), opened)

        self.assertEqual(opened, [(BUFFERED, files)])

    def _ple_hints(self, ple_layer_ids, ple_offload_embedding):
        model = SimpleNamespace(
            config=SimpleNamespace(
                text_config=SimpleNamespace(
                    ple_layer_ids=ple_layer_ids,
                    ple_offload_embedding=ple_offload_embedding,
                )
            )
        )
        return Qwen4ExpForConditionalGeneration.host_ram_key_hints.fget(model)

    def test_hints_only_when_the_table_actually_lands_in_ram(self):
        self.assertEqual(self._ple_hints([5], True), PLE_HINTS)
        # A GPU-resident scale next to unrelated weights is no reason to move
        # the shard, so the hint names table rows only.
        self.assertTrue(all("shard_" in hint for hint in PLE_HINTS))
        # Eager GPU PLE keeps the table on device: no re-routing.
        self.assertEqual(self._ple_hints([5], False), ())
        # No PLE layer means no n-gram table to route.
        self.assertEqual(self._ple_hints([], True), ())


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
