"""CPU checks for the experimental direct fill of the Flash-Next RAM PLE table
(SGLANG_PLE_DIRECT_FILL prototype): byte-exact placement of pure same-dtype
shards with real Orca-shaped headers (``__metadata__``, raw
``model.language_model.*`` checkpoint naming against a normally constructed
module map), unaligned ranges, reject rules, the global TP1 gate, the stock
reader fallback (declined files and failed/partial direct I/O, including a
mid-file short read), and the loader dispatch seam including buffered-then-
direct destination ordering with real mutations."""

import errno
import json
import os
import re
import shutil
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import safetensors.torch
import torch
from torch import nn

from sglang.srt.model_loader import loader as loader_module
from sglang.srt.model_loader import ple_direct_reader
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import safetensors_weights_iterator
from sglang.srt.models import qwen4_exp
from sglang.srt.models.qwen4_exp import (
    PLE_HOST_RAM_KEY_HINTS,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPinnedHostEmbedding,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Real checkpoints name the backbone under language_model while the
# instantiated modules are model.layers.*; the fixtures use the raw spelling.
CKPT_PREFIX = "model.language_model.layers.0.ple.ple_embedding"
MOD_PREFIX = "model.layers.0.ple.ple_embedding"
FAST = "fastsafetensors_weights_iterator"
SERIAL = "safetensors_weights_iterator"
BUFFERED = "buffered_multi_thread_safetensors_weights_iterator"
ORCA_METADATA = {"format": "pt"}


def _fp8_bytes(rows, dim, seed):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(-128, 127, (rows * dim,), dtype=torch.int8, generator=g)
        .view(torch.float8_e4m3fn)
        .reshape(rows, dim)
    )


def _shard_key(prefix, idx):
    return f"{prefix}.ngram_embedding.shard_{idx}.weight"


def _shard_rows(key, shard_size):
    return int(re.search(r"shard_(\d+)\.weight$", key).group(1)) * shard_size


def _write_shard(folder, name, tensors):
    path = os.path.join(folder, name)
    safetensors.torch.save_file(tensors, path, metadata=ORCA_METADATA)
    return path


def _raw_safetensors(path, header, payload=b""):
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(payload)
    return path


def _data_start(path):
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
    return 8 + size


def _supports_direct(folder):
    if not hasattr(os, "O_DIRECT"):
        return False
    probe = os.path.join(folder, ".probe")
    with open(probe, "wb") as f:
        f.write(b"x" * 8192)
    try:
        fd = os.open(probe, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        return False
    try:
        import mmap as _mmap

        mm = memoryview(_mmap.mmap(-1, 4096))
        try:
            return os.preadv(fd, [mm[:4096]], 0) == 4096
        finally:
            mm.release()
    except OSError:
        return False
    finally:
        os.close(fd)
        os.unlink(probe)


def _model_tree(rows, dim, num_sync_shards, table):
    """A Qwen4Exp root carrying one ple.ple_embedding.ngram_embedding chain,
    built through normal module registration so _ple_direct_tables sees the
    real named_modules() paths (no injected cache)."""
    root = Qwen4ExpForConditionalGeneration.__new__(
        Qwen4ExpForConditionalGeneration
    )
    nn.Module.__init__(root)
    # Orca-shaped: quantization is declared on the outer (HF) config only;
    # the filler must not need anything injected on the model's text config.
    root.config = SimpleNamespace(
        text_config=SimpleNamespace(split_ngram_parts=num_sync_shards),
    )
    model = nn.Module()
    root.add_module("model", model)
    layers = nn.ModuleList()
    model.add_module("layers", layers)
    layer = nn.Module()
    layers.append(layer)
    ple = nn.Module()
    layer.add_module("ple", ple)
    ple_embedding = Qwen4ExpNGramEmbedding.__new__(Qwen4ExpNGramEmbedding)
    nn.Module.__init__(ple_embedding)
    ple.add_module("ple_embedding", ple_embedding)
    ngram = Qwen4ExpPinnedHostEmbedding.__new__(Qwen4ExpPinnedHostEmbedding)
    nn.Module.__init__(ngram)
    ngram.register_parameter("weight", nn.Parameter(table, requires_grad=False))
    ngram.org_vocab_size = rows
    ngram.shard_indices = SimpleNamespace(
        org_vocab_start_index=0, org_vocab_end_index=rows
    )
    ple_embedding.add_module("ngram_embedding", ngram)
    return root, ngram


class TestPleDirectReader(CustomTestCase):
    def setUp(self):
        self._dirs = []
        self._dir = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
        self._dirs.append(self._dir)
        self._direct_ok = _supports_direct(self._dir)

    def tearDown(self):
        for path in self._dirs:
            shutil.rmtree(path, ignore_errors=True)

    def _pure_fixture(self, folder):
        """Two small fp8 row tensors with checkpoint naming and the real Orca
        __metadata__ entry, so no data offset is a multiple of the direct-I/O
        alignment."""
        keys = {
            _shard_key(CKPT_PREFIX, 0): _fp8_bytes(3, 5, 1),
            _shard_key(CKPT_PREFIX, 1): _fp8_bytes(130, 5, 2),
        }
        return _write_shard(folder, "pure.safetensors", keys), keys

    def _table_and_place(self, keys):
        rows = sum(t.shape[0] for t in keys.values())
        dim = next(iter(keys.values())).shape[1]
        table = torch.zeros(rows, dim, dtype=torch.uint8).view(torch.float8_e4m3fn)
        placed = {}
        offset = 0
        for name, tensor in keys.items():
            placed[name] = (offset, tensor)
            offset += tensor.shape[0]

        def destination_for(key, dtype, shape):
            if key not in placed:
                return None
            start, tensor = placed[key]
            self.assertEqual(tensor.shape, tuple(shape))
            self.assertEqual(tensor.dtype, dtype)
            return table[start : start + shape[0]]

        return table, destination_for, placed

    def _check_bytes(self, table, placed, keys):
        for name, tensor in keys.items():
            start, _ = placed[name]
            n = tensor.shape[0]
            self.assertTrue(
                torch.equal(
                    table[start : start + n].view(torch.uint8),
                    tensor.view(torch.uint8),
                ),
                name,
            )

    def test_pure_shard_with_orca_metadata_fills_byte_exactly(self):
        if not self._direct_ok:
            self.skipTest("filesystem does not support O_DIRECT")
        path, keys = self._pure_fixture(self._dir)
        header, _ = ple_direct_reader.read_header(path)
        self.assertEqual(header["__metadata__"], ORCA_METADATA)  # real shape
        table, place, placed = self._table_and_place(keys)
        stats = {}
        entries = ple_direct_reader.fill_shard(path, place, stats)
        self.assertIsNotNone(entries)
        self.assertEqual(sorted(key for key, _ in entries), sorted(keys))
        self._check_bytes(table, placed, keys)
        self.assertEqual(stats["files"], 1)
        # The yielded tensors ARE the table rows, so downstream accounting
        # reads through the destination storage, not a copy.
        for key, view in entries:
            self.assertEqual(view.data_ptr(), table[placed[key][0]].data_ptr())

    def test_unaligned_ranges_are_read_exactly(self):
        path, keys = self._pure_fixture(self._dir)
        data_start = _data_start(path)
        header, _ = ple_direct_reader.read_header(path)
        unaligned = [
            key
            for key, entry in header.items()
            if key != "__metadata__"
            and (data_start + entry["data_offsets"][0])
            % ple_direct_reader._ALIGNMENT
        ]
        self.assertEqual(sorted(unaligned), sorted(keys))  # all unaligned here
        table, place, placed = self._table_and_place(keys)
        self.assertIsNotNone(ple_direct_reader.fill_shard(path, place))
        self._check_bytes(table, placed, keys)

    def test_mixed_shard_with_metadata_is_declined_whole(self):
        _, keys = self._pure_fixture(self._dir)
        mixed = _write_shard(
            self._dir,
            "mixed.safetensors",
            {
                **keys,
                f"{CKPT_PREFIX}.ngram_embedding.weight_scale": torch.ones(
                    1, dtype=torch.bfloat16
                ),
            },
        )
        table, place, _ = self._table_and_place(keys)
        self.assertIsNone(ple_direct_reader.fill_shard(mixed, place))
        self.assertEqual(int(table.view(torch.uint8).sum()), 0)

    def test_dtype_mismatch_is_declined(self):
        keys = {_shard_key(CKPT_PREFIX, 0): _fp8_bytes(2, 4, 3)}
        path = _write_shard(self._dir, "fp8.safetensors", keys)
        table = torch.zeros(2, 4, dtype=torch.bfloat16)
        self.assertIsNone(ple_direct_reader.fill_shard(path, lambda k, d, s: table))

    def test_bad_headers_decline_like_a_mixed_file(self):
        def place(key, dtype, shape):
            return None

        # A file shorter than the length prefix.
        stub = os.path.join(self._dir, "tiny.safetensors")
        with open(stub, "wb") as f:
            f.write(b"\x10\x00")
        self.assertIsNone(ple_direct_reader.plan_direct_fill(stub, place))
        # A header cut short at EOF.
        truncated = _raw_safetensors(
            os.path.join(self._dir, "trunc.safetensors"),
            {
                _shard_key(CKPT_PREFIX, 0): {
                    "dtype": "F8_E4M3",
                    "shape": [1, 1],
                    "data_offsets": [0, 1],
                }
            },
            b"\x01",
        )
        with open(truncated, "r+b") as f:
            f.truncate(_data_start(truncated) + 1)
        self.assertIsNone(ple_direct_reader.plan_direct_fill(truncated, place))
        # An unhashable dtype value is a bad tensor, not a TypeError.
        weird = _raw_safetensors(
            os.path.join(self._dir, "weird.safetensors"),
            {
                _shard_key(CKPT_PREFIX, 0): {
                    "dtype": ["F8_E4M3"],
                    "shape": [1, 1],
                    "data_offsets": [0, 1],
                }
            },
            b"\x01",
        )
        self.assertIsNone(ple_direct_reader.plan_direct_fill(weird, place))
        # Metadata that is not a string map is not a valid file.
        bad_meta = _raw_safetensors(
            os.path.join(self._dir, "badmeta.safetensors"),
            {
                "__metadata__": {"format": ["pt"]},
                _shard_key(CKPT_PREFIX, 0): {
                    "dtype": "F8_E4M3",
                    "shape": [1, 1],
                    "data_offsets": [0, 1],
                },
            },
            b"\x01",
        )
        self.assertIsNone(ple_direct_reader.plan_direct_fill(bad_meta, place))

    def test_no_o_direct_platform_fails_a_selected_file(self):
        path, keys = self._pure_fixture(self._dir)
        table, place, _ = self._table_and_place(keys)
        with mock.patch.object(ple_direct_reader, "_O_DIRECT", None):
            with self.assertRaisesRegex(RuntimeError, path):
                ple_direct_reader.fill_shard(path, place)
        self.assertEqual(int(table.view(torch.uint8).sum()), 0)

    def test_partial_preadv_reads_are_accumulated(self):
        if not self._direct_ok:
            self.skipTest("filesystem does not support O_DIRECT")
        big = _fp8_bytes(300_000, 40, 7)  # 11.4 MiB: crosses chunk edges
        path = _write_shard(
            self._dir, "big.safetensors", {_shard_key(CKPT_PREFIX, 0): big}
        )
        table = torch.zeros(300_000, 40, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        real_preadv = os.preadv

        def thirded_preadv(fd, buffers, offset):
            count = len(buffers[0])
            keep = max(512, count // 3 // 512 * 512)  # stay block-aligned
            return real_preadv(fd, [buffers[0][:keep]], offset)

        with mock.patch("os.preadv", side_effect=thirded_preadv):
            entries = ple_direct_reader.fill_shard(
                path,
                lambda key, dtype, shape: table if key.endswith(".weight") else None,
            )
        self.assertIsNotNone(entries)  # short positive calls, no decline
        self.assertTrue(torch.equal(table.view(torch.uint8), big.view(torch.uint8)))

    def test_bf16_same_dtype_rows_decline(self):
        path = _write_shard(
            self._dir,
            "bf16.safetensors",
            {_shard_key(CKPT_PREFIX, 0): torch.ones(4, 6, dtype=torch.bfloat16)},
        )
        table = torch.zeros(4, 6, dtype=torch.bfloat16)
        self.assertIsNone(
            ple_direct_reader.fill_shard(
                path, lambda key, dtype, shape: table if key else None
            )
        )

    def test_setup_io_failures_raise_with_file_context(self):
        path, keys = self._pure_fixture(self._dir)
        table, place, _ = self._table_and_place(keys)
        plan = ple_direct_reader.plan_direct_fill(path, place)
        self.assertIsNotNone(plan)
        with mock.patch(
            "os.path.getsize", side_effect=OSError(errno.ENOENT, "gone")
        ):
            # A selected direct load that cannot even be set up fails with
            # the file named; it does not fall back.
            with self.assertRaisesRegex(OSError, path):
                ple_direct_reader.direct_fill(path, plan)
        with mock.patch(
            "mmap.mmap", side_effect=OSError(errno.ENOMEM, "no bounce")
        ):
            with self.assertRaisesRegex(OSError, path):
                ple_direct_reader.direct_fill(path, plan)
        # None of the failures wrote through the error path.
        self.assertEqual(int(table.view(torch.uint8).sum()), 0)

    def test_mid_file_failure_raises_with_file_context(self):
        if not self._direct_ok:
            self.skipTest("filesystem does not support O_DIRECT")
        tensors = {
            _shard_key(CKPT_PREFIX, 0): _fp8_bytes(4096, 64, 5),
            _shard_key(CKPT_PREFIX, 1): _fp8_bytes(4096, 64, 6),
        }
        path = _write_shard(self._dir, "many.safetensors", tensors)
        table = torch.zeros(8192, 64, dtype=torch.uint8).view(torch.float8_e4m3fn)
        real_preadv = os.preadv
        state = {"n": 0}

        def flaky_preadv(fd, buffers, offset):
            state["n"] += 1
            if state["n"] >= 2:  # break mid-file, after the first range
                raise OSError(errno.EIO, "simulated mid-file failure")
            return real_preadv(fd, buffers, offset)

        def place(key, dtype, shape):
            row0 = _shard_rows(key, 4096)
            return table[row0 : row0 + shape[0]]

        with mock.patch("os.preadv", side_effect=flaky_preadv):
            with self.assertRaisesRegex(OSError, path):
                ple_direct_reader.fill_shard(path, place)
        # No views are yielded and no buffered retry is attempted: the second
        # tensor's rows are still the untouched zeros.
        self.assertEqual(int(table[4096:].view(torch.uint8).sum()), 0)

class TestPleRowPlacement(CustomTestCase):
    """Placement canonicalizes checkpoint names exactly like load_weights."""

    def setUp(self):
        patcher = mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _stub(self, rows, dim, tp_start, tp_end, num_sync_shards=4):
        table = torch.zeros(rows, dim, dtype=torch.uint8).view(torch.float8_e4m3fn)
        root, ngram = _model_tree(rows, dim, num_sync_shards, table)
        # Narrow the rank window on the constructed embedding only.
        ngram.shard_indices = SimpleNamespace(
            org_vocab_start_index=tp_start, org_vocab_end_index=tp_end
        )
        return root, table

    def _call(self, root, prefix, shard_idx, rows=2, dim=4):
        return root._ple_direct_destination(
            _shard_key(prefix, shard_idx), torch.float8_e4m3fn, (rows, dim)
        )

    def test_checkpoint_named_key_maps_to_its_shard_rows(self):
        root, table = self._stub(rows=8, dim=4, tp_start=0, tp_end=8)
        view = self._call(root, CKPT_PREFIX, 3)
        self.assertIsNotNone(view)
        # shard 3 of 4 (8 rows) starts at row 6; map built from named_modules.
        self.assertTrue(
            torch.equal(view.view(torch.uint8), table[6:8].view(torch.uint8))
        )

    def test_mtp_and_foreign_and_partial_window_keys_decline(self):
        root, _ = self._stub(rows=8, dim=4, tp_start=0, tp_end=8)
        self.assertIsNotNone(self._call(root, MOD_PREFIX, 3))  # already canonical
        self.assertIsNone(
            self._call(root, CKPT_PREFIX.replace(".layers", ".mtp.layers"), 0)
        )
        self.assertIsNone(
            root._ple_direct_destination(
                f"{CKPT_PREFIX}.ngram_embedding.weight_scale", torch.float32, (1,)
            )
        )
        narrow, _ = self._stub(rows=8, dim=4, tp_start=0, tp_end=6)
        self.assertIsNone(self._call(narrow, CKPT_PREFIX, 3))  # crosses the edge
        self.assertIsNotNone(self._call(narrow, CKPT_PREFIX, 2))  # contained

    def test_global_tp2_declines_even_with_tp1_embedding(self):
        root, _ = self._stub(rows=8, dim=4, tp_start=0, tp_end=8)
        path = _raw_safetensors(
            os.path.join(tempfile.gettempdir(), "ple_tp2_shard.safetensors"),
            {
                _shard_key(CKPT_PREFIX, 0): {
                    "dtype": "F8_E4M3",
                    "shape": [2, 4],
                    "data_offsets": [0, 8],
                }
            },
            bytes(8),
        )
        self.addCleanup(os.unlink, path)
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=2)
        ):
            filler = root.ple_direct_fill
            # The embedding window is TP1-shaped (attention DP), yet the
            # global TP2 run must keep the file on the stock readers.
            self.assertFalse(filler.classify(path))
            self.assertIsNone(filler.fill(path))


class TestLoaderDispatch(CustomTestCase):
    """Only the host-RAM run can take the direct route; everything else is
    exactly the reader call the loader made before."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name
        self.table = torch.zeros(16, 4, dtype=torch.uint8).view(torch.float8_e4m3fn)
        self.pure = _write_shard(
            self.folder,
            "model-plefp8-00001.safetensors",
            {
                _shard_key(CKPT_PREFIX, 0): _fp8_bytes(4, 4, 21),
                _shard_key(CKPT_PREFIX, 1): _fp8_bytes(4, 4, 22),
            },
        )
        self.mixed = _write_shard(
            self.folder,
            "model-plefp8-00009.safetensors",
            {
                _shard_key(CKPT_PREFIX, 2): _fp8_bytes(4, 4, 23),
                f"{CKPT_PREFIX}.ngram_embedding.weight_scale": torch.ones(
                    1, dtype=torch.bfloat16
                ),
            },
        )
        self.bulk = _write_shard(
            self.folder, "model-00002.safetensors", {"layers.0.w": torch.ones(2)}
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _tree_filler(self, events=None):
        root, _ = _model_tree(rows=16, dim=4, num_sync_shards=4, table=self.table)
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        ):
            filler = root.ple_direct_fill
            filler._supported()  # snapshot the lightweight gate state
        if events is None:
            return filler

        class Recorder:
            def classify(self, path):
                result = filler.classify(path)
                events.append(("classify", os.path.basename(path), result))
                return result

            def fill(self, path):
                events.append(("fill_start", os.path.basename(path)))
                result = filler.fill(path)
                events.append(("fill_done", os.path.basename(path), result is not None))
                return result

        return Recorder()

    def _model_config(self, folder):
        return SimpleNamespace(
            model_path=folder,
            revision=None,
            hf_config=SimpleNamespace(
                architectures=["Qwen4ExpForConditionalGeneration"],
                num_nextn_predict_layers=0,
            ),
        )

    def _run(self, filler, env, folder=None, consume=True, via_init_new=False):
        opened = []

        def cpu_spy(name):
            def spy(paths, **kwargs):
                opened.append((name, list(paths)))
                return safetensors_weights_iterator(paths, disable_mmap=True)

            return spy

        def fast_spy(paths, **kwargs):
            opened.append((FAST, list(paths)))
            return iter(list(safetensors_weights_iterator(paths, disable_mmap=True)))

        folder = folder or self.folder
        model_config = self._model_config(folder)
        if via_init_new:
            # The online-reload contract: the generic factory, with the
            # maintained model's hints but no startup attachment.
            source = DefaultModelLoader.Source.init_new(
                model_config,
                SimpleNamespace(host_ram_key_hints=PLE_HOST_RAM_KEY_HINTS),
            )
        else:
            source = DefaultModelLoader.Source(
                model_or_path=folder,
                revision=None,
                model_config=model_config,
                host_ram_key_hints=PLE_HOST_RAM_KEY_HINTS,
                ple_direct_fill=filler,
            )
        from sglang.srt.configs.load_config import LoadConfig

        load_config = LoadConfig(
            load_format="fastsafetensors", model_loader_extra_config={}
        )
        fake_bag = SimpleNamespace(
            weight_loader_disable_mmap=False,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=0,
            weight_loader_drop_cache_after_load=False,
        )
        patches = [
            mock.patch.dict(os.environ, {"SGLANG_PLE_DIRECT_FILL": env}),
            mock.patch.object(loader_module, "safetensors_weights_iterator", cpu_spy(SERIAL)),
            mock.patch.object(
                loader_module,
                "buffered_multi_thread_safetensors_weights_iterator",
                cpu_spy(BUFFERED),
            ),
            mock.patch.object(
                loader_module, "fastsafetensors_weights_iterator", fast_spy
            ),
            mock.patch.object(loader_module, "get_model", lambda: fake_bag),
            mock.patch.object(loader_module, "get_server_args", lambda: None),
        ]
        for patcher in patches:
            patcher.start()

        def stop():
            for patcher in reversed(patches):
                patcher.stop()

        iterator = DefaultModelLoader(load_config)._get_weights_iterator(source)
        if consume:
            try:
                result = dict(iterator)
            finally:
                stop()
            return opened, result
        # Lazy consumption stays under the spies; the caller stops them.
        return opened, (iterator, stop)

    def test_flag_off_keeps_the_single_cpu_reader_call(self):
        opened, weights = self._run(self._tree_filler(), env="0")
        self.assertEqual(
            opened,
            [(FAST, [self.bulk]), (BUFFERED, sorted([self.mixed, self.pure]))],
        )
        self.assertEqual(len(weights), 5)

    def test_flag_on_fills_pure_shards_and_buffers_the_mixed_one(self):
        opened, weights = self._run(self._tree_filler(), env="1")
        # The pure shard was consumed without a reader call; the mixed file
        # still goes to the CPU reader alone, and the bulk run is untouched.
        self.assertEqual(opened, [(FAST, [self.bulk]), (BUFFERED, [self.mixed])])
        # The direct keys keep the checkpoint key and arrive with the
        # destination storage as payload, holding the file bytes.
        key = _shard_key(CKPT_PREFIX, 0)
        got = weights[key]
        self.assertEqual(got.data_ptr(), self.table.data_ptr())
        expected = safetensors.torch.load_file(self.pure)[key]
        self.assertTrue(
            torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
        )
        self.assertIn(f"{CKPT_PREFIX}.ngram_embedding.weight_scale", weights)

    def test_startup_paths_carry_the_filler_and_generic_sources_do_not(self):
        root = _model_tree(rows=16, dim=4, num_sync_shards=4, table=self.table)[0]
        loader = DefaultModelLoader(
            __import__(
                "sglang.srt.configs.load_config", fromlist=["LoadConfig"]
            ).LoadConfig(load_format="fastsafetensors")
        )
        source = DefaultModelLoader.Source.init_new(self._model_config(self.folder), root)
        self.assertIsNone(source.ple_direct_fill)  # the reload contract
        attached = loader._attach_ple_direct_fill(source, root)
        self.assertIs(attached.ple_direct_fill, source.ple_direct_fill)
        self.assertIsInstance(attached.ple_direct_fill, qwen4_exp._PleDirectFiller)
        # The resolved-source startup commit path attaches too; secondaries
        # are left to the model.
        with mock.patch.object(loader_module, "get_server_args", lambda: None):
            resolved = loader.resolve_model_weights(
                self._model_config(self.folder), root
            )
        self.assertIsInstance(
            resolved[0].source.ple_direct_fill, qwen4_exp._PleDirectFiller
        )

    def test_reload_source_with_flag_on_leaves_the_table_untouched(self):
        # An update_weights_from_disk reload (fresh Source.init_new, name
        # filter applied after iterator production) must not direct-fill a
        # PLE parameter the filter excluded.
        self.table.view(torch.uint8).fill_(7)
        opened, weights = self._run(None, env="1", via_init_new=True)
        self.assertEqual(
            opened,
            [(FAST, [self.bulk]), (BUFFERED, sorted([self.pure, self.mixed]))],
        )
        self.assertIn(_shard_key(CKPT_PREFIX, 0), weights)
        # Nothing was applied and nothing was written directly: the excluded
        # table keeps its prior contents.
        self.assertEqual(int((self.table.view(torch.uint8) != 7).sum()), 0)

    def test_selected_direct_failure_propagates_from_the_iterator(self):
        # A selected pure shard that breaks mid-read raises out of weight
        # iteration with the file named; no buffered retry is attempted.
        if not _supports_direct(self.folder):
            self.skipTest("filesystem does not support O_DIRECT")
        real_preadv = os.preadv
        state = {"n": 0}

        def flaky_preadv(fd, buffers, offset):
            state["n"] += 1
            if state["n"] >= 2:
                raise OSError(errno.EIO, "simulated mid-file failure")
            return real_preadv(fd, buffers, offset)

        opened, (iterator, stop) = self._run(
            self._tree_filler(), env="1", consume=False
        )
        try:
            with mock.patch("os.preadv", side_effect=flaky_preadv):
                with self.assertRaisesRegex(
                    OSError, re.escape(self.pure)
                ):
                    for _ in iterator:
                        pass
        finally:
            stop()
        # The failing pure file was never re-queued behind the buffered run:
        # the CPU reader never saw it.
        for _, paths in opened:
            self.assertNotIn(self.pure, paths)

    def test_declined_shard_goes_to_the_cpu_reader(self):
        opened, _ = self._run(
            SimpleNamespace(classify=lambda path: False, fill=lambda path: None),
            env="1",
        )
        self.assertEqual(
            opened,
            [(FAST, [self.bulk]), (BUFFERED, sorted([self.mixed, self.pure]))],
        )

    def test_buffered_file_is_applied_before_a_later_direct_overlap(self):
        # Two host files whose tensors share the destination rows (same shard
        # index): the mixed one must be read buffered AND APPLIED before the
        # pure one is direct-filled, so the last file stays the last writer,
        # exactly as with two stock reads. Real mutations on the shared table.
        folder = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
        self.addCleanup(shutil.rmtree, folder, True)
        a = _write_shard(
            folder,
            "model-plefp8-00001.safetensors",
            {
                _shard_key(CKPT_PREFIX, 1): _fp8_bytes(4, 4, 31),
                f"{CKPT_PREFIX}.ngram_embedding.weight_scale": torch.ones(
                    1, dtype=torch.bfloat16
                ),
            },
        )
        b = _write_shard(
            folder,
            "model-plefp8-00002.safetensors",
            {_shard_key(CKPT_PREFIX, 1): _fp8_bytes(4, 4, 32)},
        )
        events = []
        filler = self._tree_filler(events)
        opened, (iterator, stop) = self._run(
            filler, env="1", folder=folder, consume=False
        )
        try:
            # Apply like the placement code does: whole tensor onto its shard
            # rows (a self-copy for direct destination views).
            for name, tensor in iterator:
                match = re.search(r"shard_(\d+)\.weight$", name)
                if match:
                    row0 = int(match.group(1)) * 4
                    self.table[row0 : row0 + tensor.shape[0]] = tensor
                events.append(("apply", name))
        finally:
            stop()
        self.assertEqual(opened, [(BUFFERED, [a])])
        key = _shard_key(CKPT_PREFIX, 1)
        fill_start = events.index(("fill_start", os.path.basename(b)))
        apply_indexes = [i for i, ev in enumerate(events) if ev == ("apply", key)]
        # The buffered shard-1 copy from A happened BEFORE B's direct write.
        self.assertTrue(any(i < fill_start for i in apply_indexes), events)
        # B is the last writer of the shared rows.
        expected = safetensors.torch.load_file(b)[key]
        self.assertTrue(
            torch.equal(
                self.table[4:8].view(torch.uint8), expected.view(torch.uint8)
            )
        )


if __name__ == "__main__":
    unittest.main()
