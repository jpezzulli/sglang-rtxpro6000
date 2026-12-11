"""CPU checks for the opt-in early in-process read of the Flash-Next RAM PLE
table (``SGLANG_PLE_EARLY_READ``, ported from Hyperburst v6 normal).

The seam the port runs through: plan derivation from the checkpoint index and
real ``safetensors`` headers over several files (byte-exact source ranges, a mixed
file whose rows are read and whose unrelated weights are left out of the read),
the gates a qualified launch actually presents (``--ple-offload-embedding`` on
ServerArgs over a config.json that carries no such field, fastsafetensors, TP1,
PP1), the claim handover that does NOT wait so the rows stream beside the target
weights, the completion barrier at the first consumption of a row, the fit and
failure rules that protect the single mapping, and what the loader's host-RAM
iterator then does: one payload read of every n-gram row, the residual scale read
by name, and -- with the switch off -- exactly the reader call it made before.
"""

import errno
import json
import os
import shutil
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import safetensors.torch
import torch

from sglang.srt.configs.load_config import LoadConfig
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

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
# Real checkpoints name the backbone under language_model while the
# instantiated modules are model.layers.*; the fixtures use the raw spelling.
CKPT_PREFIX = "model.language_model.layers.0.ple.ple_embedding"
OTHER_PREFIX = "model.language_model.layers.1.ple.ple_embedding"
SCALE_KEY = f"{CKPT_PREFIX}.ngram_embedding.weight_scale"
_ARCH = "Qwen4ExpForConditionalGeneration"
ORCA_METADATA = {"format": "pt"}
# Rows the checkpoint does not hold: the table's padded vocabulary tail.
PADDING_ROWS = 3
EARLY_ENV = {
    "SGLANG_PLE_EARLY_READ": "1",
    # The page-cache route runs everywhere; the O_DIRECT route has its own test.
    "SGLANG_PLE_EARLY_DIRECT": "0",
}
# The qualified Flash-Next launch: ple-backend.sh's --ple-offload-embedding, the
# fastsafetensors recipe, and one rank.
LAUNCH = dict(
    ple_offload_embedding=True, load_format="fastsafetensors", tp_size=1, pp_size=1
)


def _fp8_bytes(rows, dim, seed):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(-128, 127, (rows * dim,), dtype=torch.int8, generator=g)
        .view(torch.float8_e4m3fn)
        .reshape(rows, dim)
    )


def _shard_key(prefix, idx):
    return f"{prefix}.ngram_embedding.shard_{idx}.weight"


def _write_shard(folder, name, tensors):
    path = os.path.join(folder, name)
    safetensors.torch.save_file(tensors, path, metadata=ORCA_METADATA)
    return path


def _raw(tensor):
    return tensor.view(torch.uint8).numpy().tobytes()


def _read_range(path, start, nbytes):
    with open(path, "rb") as f:
        f.seek(start)
        return f.read(nbytes)


def _header_offset(path, key):
    """(file offset, byte count) of one tensor, straight from its own header."""
    header, data_start = ple_direct_reader.read_header(path)
    start, end = header[key]["data_offsets"]
    return data_start + start, end - start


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


def _model_tree(rows, num_sync_shards, table):
    """A Qwen4Exp root with one ple.ple_embedding.ngram_embedding chain, built
    through normal module registration (no injected caches), holding ``table``
    as its pinned host weight."""
    from torch import nn

    root = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    nn.Module.__init__(root)
    # Orca-shaped: the shard count lives on the text config, so the filler must
    # not need anything else injected.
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
    return root


class EarlyCheckpoint:
    """A Flash-Next-shaped checkpoint: five n-gram shards over three files --
    one of them holding a BF16 scale next to FP8 rows, like real Orca's 00009 --
    plus a bulk file with no PLE key. With the default geometry the checkpoint's
    shard rows are 4 and a model that splits its 20-row table into five parts
    agrees with them; the same table split into seven parts does not."""

    def __init__(self, folder, shard_rows=4, dim=6, short_last=1, short_index=4):
        self.folder = folder
        self.dim = dim
        self.shard_rows = shard_rows
        self.tensors = {
            idx: _fp8_bytes(
                short_last if idx == short_index else shard_rows, dim, 11 + idx
            )
            for idx in range(5)
        }
        self.scale = torch.tensor([2.5], dtype=torch.bfloat16)
        self.pure_a = _write_shard(
            folder,
            "model-early-00001.safetensors",
            {_shard_key(CKPT_PREFIX, 0): self.tensors[0]},
        )
        self.mixed = _write_shard(
            folder,
            "model-early-00009.safetensors",
            {
                _shard_key(CKPT_PREFIX, 1): self.tensors[1],
                _shard_key(CKPT_PREFIX, 2): self.tensors[2],
                SCALE_KEY: self.scale,
            },
        )
        self.pure_b = _write_shard(
            folder,
            "model-early-00010.safetensors",
            {
                _shard_key(CKPT_PREFIX, 3): self.tensors[3],
                _shard_key(CKPT_PREFIX, 4): self.tensors[4],
            },
        )
        self.bulk = _write_shard(
            folder, "model-00002.safetensors", {"model.layers.0.w": torch.ones(2, 2)}
        )
        weight_map = {}
        for path in (self.pure_a, self.mixed, self.pure_b, self.bulk):
            header, _ = ple_direct_reader.read_header(path)
            weight_map.update(
                {key: os.path.basename(path) for key in header if key != "__metadata__"}
            )
        self.index = os.path.join(folder, "model.safetensors.index.json")
        self.weight_map = weight_map
        self._write_index(weight_map)
        self.config = os.path.join(folder, "config.json")
        # The real Orca shape: the markers are the architecture and the PLE
        # layers; the offload decision comes from --ple-offload-embedding, not
        # from this file.
        self._write_config({"ple_layer_ids": [2]})

    def _write_index(self, weight_map):
        with open(self.index, "w") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f)

    def _write_config(self, text_config, architectures=(_ARCH,)):
        with open(self.config, "w") as f:
            json.dump(
                {"architectures": list(architectures), "text_config": text_config}, f
            )

    @property
    def rows(self):
        return sum(t.shape[0] for t in self.tensors.values())

    @property
    def table_rows(self):
        return self.rows + PADDING_ROWS

    def table_shape(self, rows=None, dim=None):
        return (
            self.table_rows if rows is None else rows,
            self.dim if dim is None else dim,
        )

    def expected_bytes(self):
        """Table bytes a successful read must produce, padding tail included."""
        out = b"".join(_raw(self.tensors[i]) for i in sorted(self.tensors))
        return out + b"\x00" * (PADDING_ROWS * self.dim)

    def placed(self):
        """key -> (realpath, file offset, byte count, destination row)."""
        _, files = ple_direct_reader._early_plan(self.folder)
        return {
            key: (path, file_start, nbytes, row)
            for path, entries in files.items()
            for key, file_start, nbytes, row in entries
        }


class PleEarlyTestCase(CustomTestCase):
    def setUp(self):
        ple_direct_reader.reset_early_read()
        self._dirs = []

    def tearDown(self):
        ple_direct_reader.reset_early_read()
        for path in self._dirs:
            shutil.rmtree(path, ignore_errors=True)

    def _checkpoint(self, **kwargs):
        # Next to the test, like the direct-fill fixture: the selected direct
        # read needs a filesystem that takes O_DIRECT where a test asks for it.
        folder = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(folder)
        return EarlyCheckpoint(folder, **kwargs)

    def _args(self, ckpt, **overrides):
        return SimpleNamespace(model_path=ckpt.folder, **dict(LAUNCH, **overrides))

    def _start(self, ckpt, environ=None, **overrides):
        env = dict(EARLY_ENV, **(environ or {}))
        self.assertTrue(
            ple_direct_reader.start_early_read_from_server_args(
                self._args(ckpt, **overrides), env
            )
        )

    def _claim(self, ckpt, shape=None, dtype=torch.float8_e4m3fn):
        adopted = ple_direct_reader.claim_early_table(
            shape or ckpt.table_shape(), dtype
        )
        self.assertIsNotNone(adopted, str(ple_direct_reader._ADOPTED))
        buf, raw = adopted
        self.addCleanup(_close, buf)
        return raw, buf

    def _table(self, ckpt, num_sync_shards):
        """(table, filler) where the model's pinned table IS the early mapping."""
        raw, _ = self._claim(ckpt)
        table = raw.view(torch.float8_e4m3fn).view(ckpt.table_rows, ckpt.dim)
        root = _model_tree(table.shape[0], num_sync_shards, table)
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        ):
            filler = root.ple_direct_fill
            filler._supported()  # snapshot the gate outside the patch
        return table, filler


def _close(buf):
    if buf is None:
        return
    try:
        buf.close()
    except (BufferError, ValueError):
        pass


class TestEarlyPlan(PleEarlyTestCase):
    def test_plan_selects_rows_by_logical_key(self):
        ckpt = self._checkpoint()
        table, files = ple_direct_reader._early_plan(ckpt.folder)
        self.assertEqual(table["prefix"], CKPT_PREFIX)
        self.assertEqual(table["shards"], 5)
        self.assertEqual(table["shard_rows"], ckpt.shard_rows)
        self.assertEqual(table["rows"], ckpt.rows)
        self.assertEqual(table["dim"], ckpt.dim)
        self.assertEqual(table["dtype"], torch.float8_e4m3fn)
        self.assertEqual(table["bytes"], ckpt.rows * ckpt.dim)
        self.assertGreater(table["map_bytes"], table["bytes"])
        placed = ckpt.placed()
        self.assertEqual(
            sorted(placed), sorted(_shard_key(CKPT_PREFIX, i) for i in range(5))
        )
        for idx, tensor in ckpt.tensors.items():
            path, file_start, nbytes, row = placed[_shard_key(CKPT_PREFIX, idx)]
            self.assertEqual(nbytes, tensor.numel())
            self.assertEqual(row, idx * ckpt.shard_rows)
            self.assertEqual(_read_range(path, file_start, nbytes), _raw(tensor), idx)

    def test_ranges_match_the_header_offsets_of_every_file(self):
        ckpt = self._checkpoint()
        placed = ckpt.placed()
        sources = {
            os.path.realpath(p): p for p in (ckpt.pure_a, ckpt.mixed, ckpt.pure_b)
        }
        for key, (path, file_start, nbytes, _) in placed.items():
            source = sources[path]
            self.assertEqual((file_start, nbytes), _header_offset(source, key), key)
        _, files = ple_direct_reader._early_plan(ckpt.folder)
        self.assertNotIn(
            os.path.realpath(ckpt.bulk), files, "no n-gram key, no read at all"
        )
        unaligned = [
            key
            for key, (_, file_start, _, _) in placed.items()
            if file_start % ple_direct_reader._ALIGNMENT
        ]
        self.assertEqual(len(unaligned), 5, "every range here is off-alignment")

    def test_mixed_file_is_planned_whole_and_split_by_key(self):
        ckpt = self._checkpoint()
        _, files = ple_direct_reader._early_plan(ckpt.folder)
        mixed = os.path.realpath(ckpt.mixed)
        self.assertEqual(
            sorted(key for key, _, _, _ in files[mixed]),
            [_shard_key(CKPT_PREFIX, 1), _shard_key(CKPT_PREFIX, 2)],
        )
        scale_off, scale_n = _header_offset(ckpt.mixed, SCALE_KEY)
        self.assertNotIn(
            (scale_off, scale_n),
            [(f, n) for _, f, n, _ in files[mixed]],
            "the plan reads the rows, not the scale beside them",
        )
        rows, residual = ple_direct_reader.plan_shard(
            ckpt.mixed,
            lambda key, dtype, shape: (
                torch.zeros(shape, dtype=torch.float8_e4m3fn)
                if key.startswith(CKPT_PREFIX)
                else None
            ),
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(residual, [SCALE_KEY])

    def test_a_table_that_is_not_one_uniform_shard_set_refuses(self):
        ckpt = self._checkpoint()
        full = ckpt.weight_map

        def refuse(weight_map, reason):
            with open(ckpt.index, "w") as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f)
            with self.subTest(reason=reason):
                with self.assertRaises(ple_direct_reader.EarlyReadError):
                    ple_direct_reader._early_plan(ckpt.folder)

        def without(key):
            return {k: v for k, v in full.items() if k != key}

        refuse(without(_shard_key(CKPT_PREFIX, 0)), "no shard 0")
        refuse(without(_shard_key(CKPT_PREFIX, 2)), "a hole between shards")
        refuse(without(_shard_key(CKPT_PREFIX, 3)), "a gap where the short shard was")
        refuse(
            dict(
                full, **{_shard_key(OTHER_PREFIX, 0): "model-early-00001.safetensors"}
            ),
            "two n-gram tables",
        )
        refuse({"model.layers.0.w": "model-00002.safetensors"}, "no n-gram keys")
        refuse(
            dict(full, **{_shard_key(CKPT_PREFIX, 1): "../escape.safetensors"}),
            "a shard file outside the model directory",
        )
        refuse(
            dict(full, **{_shard_key(CKPT_PREFIX, 1): "/abs/other.safetensors"}),
            "an absolute shard path",
        )
        with open(ckpt.index, "w") as f:
            f.write("{not json")
        with self.assertRaises(ple_direct_reader.EarlyReadError):
            ple_direct_reader._early_plan(ckpt.folder)

    def test_a_short_shard_that_is_not_the_last_refuses(self):
        # The read writes rows at index * shard_rows, so only the last shard of
        # the set may hold fewer rows than the others.
        ckpt = self._checkpoint(short_last=1, short_index=3)
        with self.assertRaises(ple_direct_reader.EarlyReadError):
            ple_direct_reader._early_plan(ckpt.folder)

    def test_a_shard_shorter_than_its_header_claims_refuses(self):
        ckpt = self._checkpoint()
        with open(ckpt.pure_b, "r+b") as f:
            f.truncate(os.path.getsize(ckpt.pure_b) - 8)
        with self.assertRaises(ple_direct_reader.EarlyReadError):
            ple_direct_reader._early_plan(ckpt.folder)


class TestEarlyGates(PleEarlyTestCase):
    def test_the_qualified_launch_shape_starts_the_read(self):
        ckpt = self._checkpoint()
        with open(ckpt.config) as f:
            self.assertNotIn("ple_offload_embedding", json.load(f)["text_config"])
        self._start(ckpt)  # --ple-offload-embedding + fastsafetensors + TP1 + PP1
        self.assertIsInstance(
            ple_direct_reader._EARLY_READER, ple_direct_reader.EarlyPleReader
        )

    def test_every_other_launch_refuses(self):
        ckpt = self._checkpoint()
        for overrides, why in (
            ({"ple_offload_embedding": False}, "the flag is off"),
            ({"ple_offload_embedding": None}, "the flag was never resolved"),
            ({"load_format": "safetensors"}, "a route with no host-RAM branch"),
            ({"load_format": "auto"}, "an unresolved load format"),
            ({"tp_size": 2}, "a sharded table"),
            ({"pp_size": 4}, "a stage that may not own the table"),
        ):
            with self.subTest(reason=why):
                self.assertFalse(
                    ple_direct_reader.start_early_read_from_server_args(
                        self._args(ckpt, **overrides), EARLY_ENV
                    )
                )
                self.assertIsNone(ple_direct_reader._EARLY_READER)
        for text_config, architectures, why in (
            ({}, ("Qwen4ExpForConditionalGeneration",), "no PLE layers"),
            (
                {"ple_layer_ids": [2]},
                ("Qwen3VLForConditionalGeneration",),
                "not Flash-Next",
            ),
            ({"ple_layer_ids": [2]}, (), "no architecture at all"),
        ):
            ckpt._write_config(text_config, architectures)
            with self.subTest(reason=why):
                self.assertFalse(
                    ple_direct_reader.start_early_read_from_server_args(
                        self._args(ckpt), EARLY_ENV
                    )
                )
        with self.subTest(reason="a model id that is not a local directory"):
            self.assertFalse(
                ple_direct_reader.start_early_read_from_server_args(
                    SimpleNamespace(model_path="/does/not/exist", **dict(LAUNCH)),
                    EARLY_ENV,
                )
            )
        with self.subTest(reason="the switch itself"):
            self.assertFalse(
                ple_direct_reader.start_early_read_from_server_args(
                    self._args(ckpt), {}
                )
            )
        self.assertIsNone(
            ple_direct_reader.claim_early_table((4, 4), torch.float8_e4m3fn)
        )
        self.assertFalse(ple_direct_reader.early_read_adopted())


class TestEarlyClaim(PleEarlyTestCase):
    def test_the_claim_does_not_wait_for_the_read(self):
        ckpt = self._checkpoint()
        hold, release = threading.Event(), threading.Event()
        real = ple_direct_reader.EarlyPleReader._read_file

        def blocked(self, path, entries):
            hold.set()
            release.wait(5)
            return real(self, path, entries)

        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_read_file", blocked):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            raw, buf = self._claim(ckpt)
            self.assertTrue(hold.wait(10), "the read should still be running")
            # The claim handed over the read's own mapping, and only one mapping
            # exists: the table IS the thing the thread is filling.
            self.assertIs(buf, reader.mapping)
            self.assertEqual(raw.untyped_storage().data_ptr(), reader.base)
            self.assertTrue(ple_direct_reader.early_read_adopted())
            plan = _plan_of(ckpt, raw, ckpt.pure_a, [0])
            self.assertFalse(
                reader.covered(ckpt.pure_a, plan),
                "a row still arriving is not coverage, and nothing waited for it",
            )
            release.set()
            self.assertTrue(ple_direct_reader.finish_early_read())
            self.assertTrue(ple_direct_reader.already_read(ckpt.pure_a, plan))
        self.assertEqual(raw.numpy().tobytes(), ckpt.expected_bytes())

    def test_the_completion_barrier_waits_once(self):
        ckpt = self._checkpoint()
        self._start(ckpt)
        raw, buf = self._claim(ckpt)
        self.assertTrue(ple_direct_reader.finish_early_read())
        self.assertTrue(ple_direct_reader.finish_early_read(timeout_s=0.0))
        self.assertEqual(raw.numpy().tobytes(), ckpt.expected_bytes())
        # One read hands its table over once, to the model that fits it: a second
        # table (a draft's, say) takes nothing and allocates its own.
        self.assertIsNone(
            ple_direct_reader.claim_early_table(ckpt.table_shape(), torch.float8_e4m3fn)
        )

    def test_a_shard_that_breaks_mid_read_leaves_the_rows_uncovered(self):
        ckpt = self._checkpoint()
        hold, release = threading.Event(), threading.Event()
        real = ple_direct_reader.EarlyPleReader._read_file

        def read_shard(reader, path, entries):
            if path == ckpt.pure_b:
                hold.set()
                if not release.wait(10):
                    raise AssertionError("the test did not release the shard reader")
            return real(reader, path, entries)

        with mock.patch.object(
            ple_direct_reader.EarlyPleReader, "_read_file", read_shard
        ):
            self._start(ckpt)
            try:
                raw, buf = self._claim(ckpt)
                self.assertTrue(hold.wait(10))
                with open(ckpt.pure_b, "r+b") as f:
                    f.truncate(os.path.getsize(ckpt.pure_b) - 8)
            finally:
                release.set()
            self.assertFalse(ple_direct_reader.finish_early_read())
        self.assertFalse(
            ple_direct_reader.already_read(
                ckpt.pure_b, _plan_of(ckpt, raw, ckpt.pure_b, [3, 4])
            ),
            "the file the read did not finish is not coverage",
        )
        self.assertEqual(
            raw[: ckpt.tensors[0].numel()].numpy().tobytes(), _raw(ckpt.tensors[0])
        )

    def test_a_table_the_read_does_not_fit_refuses_and_releases_the_mapping(self):
        ckpt = self._checkpoint()
        for shape, dtype, why in (
            ((ckpt.table_rows, ckpt.dim), torch.bfloat16, "another storage dtype"),
            ((ckpt.rows - 1, ckpt.dim), torch.float8_e4m3fn, "too few rows"),
            ((ckpt.table_rows, ckpt.dim * 2), torch.float8_e4m3fn, "another row width"),
            ((ckpt.table_rows * ckpt.dim,), torch.float8_e4m3fn, "a flat table"),
        ):
            with self.subTest(reason=why):
                self._start(ckpt)
                reader = ple_direct_reader._EARLY_READER
                mapping = reader.mapping
                self.assertIsNone(ple_direct_reader.claim_early_table(shape, dtype))
                self.assertFalse(ple_direct_reader.early_read_adopted())
                self.assertIsNone(reader.mapping, "the one mapping was released")
                self.assertRaises(ValueError, len, mapping)

    def test_an_inflight_timeout_is_loud_and_keeps_one_mapping(self):
        ckpt = self._checkpoint()
        hold, release = threading.Event(), threading.Event()
        real = ple_direct_reader._pread_into

        def slow(view, fd, dst, src, length):
            hold.set()
            release.wait(5)
            return real(view, fd, dst, src, length)

        with mock.patch.object(ple_direct_reader, "_pread_into", slow):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            raw, buf = self._claim(ckpt)
            self.assertTrue(hold.wait(10))
            with self.assertRaises(RuntimeError):
                ple_direct_reader.finish_early_read(timeout_s=0.05)
            # No second table was mapped to fall back on: the model's table is
            # still the one mapping the read owns.
            self.assertIs(buf, reader.mapping)
            self.assertEqual(raw.untyped_storage().data_ptr(), reader.base)
            release.set()

    def test_the_pinned_allocation_registers_the_adopted_mapping(self):
        ckpt = self._checkpoint()
        self._start(ckpt)
        cudart = mock.Mock()
        cudart.cudaHostRegister.return_value = 0
        cudart.cudaHostUnregister.return_value = 0
        with mock.patch.object(torch.cuda, "cudart", lambda: cudart), mock.patch.object(
            qwen4_exp, "_pinned_host_device_ptr", lambda ptr: ptr
        ):
            weight, device_ptr = qwen4_exp._allocate_pinned_table(
                ckpt.table_shape(), torch.float8_e4m3fn
            )
        self.assertEqual(tuple(weight.shape), ckpt.table_shape())
        self.assertEqual(device_ptr, weight.data_ptr())
        self.assertTrue(weight.is_contiguous())
        (ptr, size, flags), _ = cudart.cudaHostRegister.call_args
        self.assertEqual(ptr, weight.data_ptr())
        self.assertEqual(size, weight.numel())
        self.assertEqual(flags, qwen4_exp._CUDA_HOST_REGISTER_PORTABLE_MAPPED)
        self.assertTrue(ple_direct_reader.finish_early_read())
        self.assertEqual(
            weight.view(torch.uint8).numpy().tobytes(), ckpt.expected_bytes()
        )

    def test_a_failed_registration_releases_the_adopted_mapping_once(self):
        ckpt = self._checkpoint()
        self._start(ckpt)
        reader = ple_direct_reader._EARLY_READER
        mapping = reader.mapping
        cudart = mock.Mock()
        cudart.cudaHostRegister.return_value = 7  # not cudaSuccess
        cudart.cudaHostUnregister.return_value = 0
        with mock.patch.object(torch.cuda, "cudart", lambda: cudart):
            with self.assertRaises(Exception):
                qwen4_exp._allocate_pinned_table(
                    ckpt.table_shape(), torch.float8_e4m3fn
                )
        self.assertTrue(cudart.cudaHostRegister.call_args)
        self.assertFalse(ple_direct_reader.early_read_adopted())
        self.assertIsNone(reader.mapping)
        self.assertRaises(ValueError, len, mapping)
        self.assertIn("registration failed", str(reader.info["reason"]))

    def test_the_direct_route_fills_the_same_bytes(self):
        folder = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(folder)
        if not _supports_direct(folder):
            self.skipTest("filesystem does not support O_DIRECT")
        ckpt = EarlyCheckpoint(folder, shard_rows=3, dim=7)
        self._start(ckpt, environ={"SGLANG_PLE_EARLY_DIRECT": "1"})
        raw, _ = self._claim(ckpt)
        self.assertTrue(ple_direct_reader.finish_early_read())
        self.assertEqual(raw.numpy().tobytes(), ckpt.expected_bytes())


class TestEarlySkipInLoadPath(PleEarlyTestCase):
    """The loader's host-RAM branch, with a table the early read already filled."""

    def _host_run(self, ckpt, filler, files, env=""):
        opened = []

        def cpu_spy(paths, **kwargs):
            opened.append([os.path.basename(p) for p in paths])
            return safetensors_weights_iterator(paths, disable_mmap=True)

        source = DefaultModelLoader.Source(
            model_or_path=ckpt.folder,
            revision=None,
            model_config=SimpleNamespace(
                model_path=ckpt.folder,
                revision=None,
                hf_config=SimpleNamespace(
                    architectures=["Qwen4ExpForConditionalGeneration"],
                    num_nextn_predict_layers=0,
                ),
            ),
            host_ram_key_hints=PLE_HOST_RAM_KEY_HINTS,
            ple_direct_fill=filler,
        )
        loader = DefaultModelLoader(
            LoadConfig(load_format="fastsafetensors", model_loader_extra_config={})
        )
        with mock.patch.object(
            loader_module, "safetensors_weights_iterator", cpu_spy
        ), mock.patch.dict(os.environ, {"SGLANG_PLE_DIRECT_FILL": env}):
            weights = dict(
                loader._host_ram_weights_iterator(
                    files, source, use_multithread=False, disable_mmap=True
                )
            )
        return opened, weights

    def _tree(self, ckpt, num_sync_shards=5):
        table = torch.zeros(ckpt.table_rows, ckpt.dim, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        root = _model_tree(table.shape[0], num_sync_shards, table)
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        ):
            filler = root.ple_direct_fill
            filler._supported()
        return table, filler

    def test_every_row_is_read_once_and_the_residual_scale_survives(self):
        ckpt = self._checkpoint()
        self._start(ckpt)
        # A model whose pinned table IS the early mapping: the same five row
        # tensors at the same destinations, and the mixed shard's scale still
        # sitting in that shard.
        raw, _ = self._claim(ckpt)
        adopted = raw.view(torch.float8_e4m3fn).view(ckpt.table_rows, ckpt.dim)
        root = _model_tree(adopted.shape[0], 5, adopted)
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        ):
            filler = root.ple_direct_fill
            filler._supported()
        with mock.patch.object(
            ple_direct_reader,
            "direct_fill",
            side_effect=AssertionError("a PLE row was read a second time"),
        ):
            opened, weights = self._host_run(
                ckpt, filler, [ckpt.pure_a, ckpt.mixed, ckpt.pure_b]
            )
        self.assertEqual(opened, [], "the CPU reader was not called for any of them")
        for idx, tensor in ckpt.tensors.items():
            key = _shard_key(CKPT_PREFIX, idx)
            self.assertIn(key, weights)
            self.assertEqual(_raw(weights[key]), _raw(tensor), key)
            self.assertEqual(
                weights[key].untyped_storage().data_ptr(),
                ple_direct_reader._ADOPTED.base,
                "%s came out of the early read, not a second payload read" % key,
            )
        self.assertEqual(weights[SCALE_KEY].dtype, torch.bfloat16)
        self.assertAlmostEqual(weights[SCALE_KEY].item(), 2.5, places=6)
        self.assertNotEqual(
            weights[SCALE_KEY].untyped_storage().data_ptr(),
            ple_direct_reader._ADOPTED.base,
            "the residual scale is a weight of its own, read by name",
        )
        self.assertEqual(
            adopted.view(torch.uint8).numpy().tobytes(), ckpt.expected_bytes()
        )
        self.assertEqual(
            sum(len(ranges) for ranges in ple_direct_reader._COVERED.values()),
            5,
            "one placed range per n-gram row tensor",
        )

    def test_an_uncovered_mixed_shard_still_goes_to_the_cpu_reader(self):
        ckpt = self._checkpoint()
        table, filler = self._tree(ckpt)
        with mock.patch.object(
            ple_direct_reader, "direct_fill", wraps=ple_direct_reader.direct_fill
        ) as fills:
            opened, weights = self._host_run(
                ckpt, filler, [ckpt.pure_a, ckpt.mixed], env="1"
            )
        self.assertEqual(opened, [["model-early-00009.safetensors"]])
        self.assertEqual(fills.call_count, 1, "the pure shard was direct-filled")
        self.assertEqual(
            table[: ckpt.tensors[0].shape[0]].view(torch.uint8).numpy().tobytes(),
            _raw(ckpt.tensors[0]),
            "the pure shard landed in the table as it always did",
        )
        self.assertEqual(
            table[ckpt.shard_rows : 2 * ckpt.shard_rows]
            .view(torch.uint8)
            .numpy()
            .tobytes(),
            b"\x00" * (ckpt.shard_rows * ckpt.dim),
            "an uncovered mixed shard arrives as reader tensors, not as table rows",
        )
        self.assertEqual(weights[SCALE_KEY].item(), 2.5)

    def test_rows_the_model_places_elsewhere_are_the_cpu_readers(self):
        ckpt = self._checkpoint()
        self._start(ckpt)
        raw, _ = self._claim(ckpt)
        # A model that splits its 20-row table into seven parts places shards 3
        # and 4 at rows 9 and 12; the checkpoint's own shard rows wrote those
        # bytes at rows 12 and 16. Different destination, so with the early
        # switch alone the file is not ours at all: no direct read is invented.
        root = _model_tree(
            ckpt.table_rows,
            7,
            raw.view(torch.float8_e4m3fn).view(ckpt.table_rows, ckpt.dim),
        )
        with mock.patch.object(
            qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
        ):
            filler = root.ple_direct_fill
            filler._supported()
        with mock.patch.object(
            ple_direct_reader,
            "direct_fill",
            side_effect=AssertionError("a direct read the operator never asked for"),
        ):
            self.assertFalse(filler.classify(ckpt.pure_b))
            self.assertIsNone(filler.fill(ckpt.pure_b))
        opened, weights = self._host_run(
            ckpt, filler, [ckpt.pure_a, ckpt.mixed, ckpt.pure_b]
        )
        # Shard 0 sits at row 0 in either layout, so that file was handed over;
        # the two whose rows the model would place elsewhere went to the CPU
        # reader together, in one call, with no direct read invented for them.
        self.assertEqual(
            opened,
            [
                [
                    "model-early-00009.safetensors",
                    "model-early-00010.safetensors",
                ]
            ],
            "uncovered files stay with the reader the load format picked",
        )
        self.assertEqual(
            _raw(weights[_shard_key(CKPT_PREFIX, 1)]), _raw(ckpt.tensors[1])
        )
        self.assertEqual(weights[SCALE_KEY].item(), 2.5)

    def test_a_second_table_is_not_the_adopted_one(self):
        ckpt = self._checkpoint()
        self._start(ckpt)
        adopted = (
            self._claim(ckpt)[0]
            .view(torch.float8_e4m3fn)
            .view(ckpt.table_rows, ckpt.dim)
        )
        foreign, foreign_filler = self._tree(ckpt)
        with mock.patch.object(
            ple_direct_reader,
            "direct_fill",
            side_effect=AssertionError("a direct read the operator never asked for"),
        ):
            # The coverage proof is per-table: rows placed in the adopted mapping
            # are not coverage for a second table, and the early switch alone does
            # not authorize reading them again directly.
            self.assertFalse(foreign_filler.classify(ckpt.pure_a))
        self.assertTrue(
            ple_direct_reader.finish_early_read()
            and not ple_direct_reader.already_read(
                ckpt.pure_b, _plan_of(ckpt, foreign, ckpt.pure_b, [3, 4])
            )
        )
        self.assertEqual(
            adopted.view(torch.uint8).numpy().tobytes(), ckpt.expected_bytes()
        )
        # Ask for the direct fill as well and the second table gets its own read.
        spy = mock.patch.object(
            ple_direct_reader, "direct_fill", wraps=ple_direct_reader.direct_fill
        )
        with mock.patch.dict(os.environ, {"SGLANG_PLE_DIRECT_FILL": "1"}):
            with spy as fills:
                self.assertTrue(foreign_filler.classify(ckpt.pure_a))
                self.assertIsNotNone(foreign_filler.fill(ckpt.pure_a))
        self.assertEqual(fills.call_count, 1, "the file the early read is not ours for")
        self.assertEqual(
            foreign[: ckpt.tensors[0].shape[0]].view(torch.uint8).numpy().tobytes(),
            _raw(ckpt.tensors[0]),
        )

    def test_a_broken_early_worker_invents_no_direct_read(self):
        ckpt = self._checkpoint()
        gate = threading.Event()
        real_read_file = ple_direct_reader.EarlyPleReader._read_file

        def broken(self, path, entries):
            # Hold the read open until the table has been claimed, then break:
            # the mapping is the model's table now, and it has no rows in it.
            gate.wait(10)
            raise OSError(errno.EIO, "simulated device failure")

        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_read_file", broken):
            self._start(ckpt)
            raw, _ = self._claim(ckpt)
            _, filler = self._tree(ckpt)
            gate.set()
            with mock.patch.object(
                ple_direct_reader,
                "direct_fill",
                side_effect=AssertionError("O_DIRECT on a run that never asked for it"),
            ):
                opened, weights = self._host_run(
                    ckpt, filler, [ckpt.pure_a, ckpt.mixed, ckpt.pure_b]
                )
        self.assertEqual(
            opened,
            [
                [
                    "model-early-00001.safetensors",
                    "model-early-00009.safetensors",
                    "model-early-00010.safetensors",
                ]
            ],
            "one CPU-reader call over every host file, as before the early read",
        )
        self.assertEqual(
            _raw(weights[_shard_key(CKPT_PREFIX, 0)]), _raw(ckpt.tensors[0])
        )
        self.assertEqual(weights[SCALE_KEY].item(), 2.5)
        self.assertEqual(raw.numpy().tobytes(), b"\x00" * raw.numel())

    def test_the_run_entry_handoff_precedes_a_declined_file(self):
        ckpt = self._checkpoint()
        hold, release = threading.Event(), threading.Event()
        order = []
        real_read_file = ple_direct_reader.EarlyPleReader._read_file

        def blocked(self, path, entries):
            order.append("reading")
            hold.set()
            release.wait(5)
            result = real_read_file(self, path, entries)
            order.append("read")
            return result

        def cpu_spy(paths, **kwargs):
            order.append("cpu_reader")
            return safetensors_weights_iterator(paths, disable_mmap=True)

        table, filler = self._tree(ckpt)
        source = DefaultModelLoader.Source(
            model_or_path=ckpt.folder,
            revision=None,
            model_config=SimpleNamespace(
                model_path=ckpt.folder,
                revision=None,
                hf_config=SimpleNamespace(
                    architectures=["Qwen4ExpForConditionalGeneration"],
                    num_nextn_predict_layers=0,
                ),
            ),
            host_ram_key_hints=PLE_HOST_RAM_KEY_HINTS,
            ple_direct_fill=filler,
        )
        loader = DefaultModelLoader(
            LoadConfig(load_format="fastsafetensors", model_loader_extra_config={})
        )
        spies = [
            mock.patch.object(ple_direct_reader.EarlyPleReader, "_read_file", blocked),
            mock.patch.object(loader_module, "safetensors_weights_iterator", cpu_spy),
        ]
        for spy in spies:
            spy.start()
        try:
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            raw, buf = self._claim(ckpt)
            self.assertTrue(hold.wait(10))
            # The run's first file holds no n-gram row, so it is declined without
            # any coverage question: reading it still may not overwrite rows that
            # are on their way, so the handoff comes first.
            threading.Timer(0.2, release.set).start()
            weights = dict(
                loader._host_ram_weights_iterator(
                    [ckpt.bulk, ckpt.pure_a],
                    source,
                    use_multithread=False,
                    disable_mmap=True,
                )
            )
        finally:
            release.set()
            for spy in reversed(spies):
                spy.stop()
        self.assertEqual(order[0], "reading")
        self.assertEqual(order[-2:], ["read", "cpu_reader"], order)
        self.assertTrue(ple_direct_reader.early_read_adopted())
        self.assertIs(reader, ple_direct_reader._ADOPTED)
        self.assertEqual(raw.numpy().tobytes(), ckpt.expected_bytes())

    def test_a_timeout_stays_a_failure_on_the_next_handoff(self):
        ckpt = self._checkpoint()
        hold, release = threading.Event(), threading.Event()
        real_read_file = ple_direct_reader.EarlyPleReader._read_file

        def blocked(self, path, entries):
            hold.set()
            release.wait(5)
            return real_read_file(self, path, entries)

        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_read_file", blocked):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            self._claim(ckpt)
            self.assertTrue(hold.wait(10))
            for attempt in (1, 2):
                with self.subTest(attempt=attempt):
                    with self.assertRaises(RuntimeError):
                        ple_direct_reader.finish_early_read(timeout_s=0.05)
            release.set()
            self.assertTrue(ple_direct_reader.finish_early_read())
            self.assertTrue(reader.info["ok"])

    def test_switch_off_leaves_the_stock_reader_call_alone(self):
        ckpt = self._checkpoint()
        self.assertFalse(
            ple_direct_reader.start_early_read_from_server_args(self._args(ckpt), {})
        )
        self.assertFalse(ple_direct_reader.early_read_adopted())
        table, filler = self._tree(ckpt)
        opened, weights = self._host_run(
            ckpt, filler, [ckpt.pure_a, ckpt.mixed, ckpt.pure_b]
        )
        self.assertEqual(
            opened,
            [
                [
                    "model-early-00001.safetensors",
                    "model-early-00009.safetensors",
                    "model-early-00010.safetensors",
                ]
            ],
            "one CPU-reader call, the mixed file read whole, as before",
        )
        self.assertEqual(len(weights), 6)
        self.assertEqual(
            table.view(torch.uint8).numpy().tobytes(), b"\x00" * table.numel()
        )


def _plan_of(ckpt, table, path, idxs):
    """The filler-shaped plan for one file, against ``table``'s own rows."""
    header, data_start = ple_direct_reader.read_header(path)
    # Rows, not bytes: a claimed mapping arrives as the flat table bytes.
    table = table.view(torch.float8_e4m3fn).view(table.numel() // ckpt.dim, ckpt.dim)
    out = []
    for idx in idxs:
        key = _shard_key(CKPT_PREFIX, idx)
        start, end = header[key]["data_offsets"]
        rows = ckpt.tensors[idx].shape[0]
        out.append(
            (
                key,
                data_start + start,
                end - start,
                table[idx * ckpt.shard_rows : idx * ckpt.shard_rows + rows],
            )
        )
    return out


if __name__ == "__main__":
    unittest.main()
