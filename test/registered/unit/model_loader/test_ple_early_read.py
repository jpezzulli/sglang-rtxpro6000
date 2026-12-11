"""CPU checks for the opt-in early in-process read of the Flash-Next RAM PLE
table (``SGLANG_PLE_EARLY_READ``, ported from Hyperburst v6 normal).

The seam the port runs through: plan derivation from the checkpoint index and
real ``safetensors`` headers over several files (byte-exact source ranges, a mixed
file whose rows are read and whose unrelated weights are left out of the read),
the gates a qualified launch actually presents (``--ple-offload-embedding`` on
ServerArgs over a config.json that carries no such field, fastsafetensors, TP1,
PP1), the plan and mapping being made on the read's own thread so the scheduler
entry returns while the index and the shard headers are still being read, the
claim handover that waits for that much only -- and takes the table unregistered,
so the rows keep streaming and the pages are not pinned mid-fill -- the completion
barrier at the first consumption of a row, the registration of an adopted table in
the model's post-load hook (one, at the exact table size, alias published to both
gather paths, and a mapping that is somebody's live tensor never unmapped under
it), the fit and failure rules that protect the single mapping, and what
the loader's host-RAM iterator then does: one payload read of every n-gram row,
the residual scale read by name, and -- with the switch off -- exactly the reader
call it made before.

The read is checked as the donor wrote it: one shared list of small extents over
unaligned multi-shard ranges, sorted by (file, offset), with the range-level
coverage proof kept above it, plus each shard read its own way -- direct extents
bounced and memcpy'd, a shard on the page cache pread straight into the mapping --
and the short-read/EOF, refusal and descriptor rules that go with them.
"""

import errno
import json
import mmap
import os
import shutil
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import safetensors.torch
import torch

from sglang.kernels.ops import qwen4_ple as qwen4_ple_module
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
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
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PORTABLE_MAPPED = 0x01 | 0x02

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


def _model_tree(rows, num_sync_shards, table, ngram=None):
    """A Qwen4Exp root with one ple.ple_embedding.ngram_embedding chain, built
    through normal module registration (no injected caches), holding ``table``
    as its pinned host weight. ``ngram`` passes a constructed embedding (whose
    weight is that table) instead of a bare stand-in."""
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
    if ngram is None:
        ngram = Qwen4ExpPinnedHostEmbedding.__new__(Qwen4ExpPinnedHostEmbedding)
        nn.Module.__init__(ngram)
        ngram.register_parameter("weight", nn.Parameter(table, requires_grad=False))
        ngram.org_vocab_size = rows
        ngram.shard_indices = SimpleNamespace(
            org_vocab_start_index=0, org_vocab_end_index=rows
        )
    ple_embedding.add_module("ngram_embedding", ngram)
    return root


class RecordingCudart:
    """The registration surface of the model-device thread, recorded."""

    def __init__(self, result=0, error=None, on_register=None):
        self.calls = []
        self.unregistered = []
        self.registered_bytes = None
        self._result = result
        self._error = error
        self._on_register = on_register

    def cudaHostRegister(self, ptr, nbytes, flags):
        self.calls.append((int(ptr), int(nbytes), int(flags)))
        # What the table holds at the moment the pin is taken.
        self.registered_bytes = (
            None if self._on_register is None else self._on_register()
        )
        if self._error is not None:
            raise self._error
        return self._result

    def cudaHostUnregister(self, ptr):
        self.unregistered.append(int(ptr))
        return 0


class FailingUnregisterCudart(RecordingCudart):
    """Registers, then refuses to undo it: CUDA may still hold the pages."""

    def cudaHostUnregister(self, ptr):
        self.unregistered.append(int(ptr))
        return 17


class KernelLaunches:
    """Records Triton-style ``kernel[(grid,)](*args, **kwargs)`` launches."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((tuple(grid), args, kwargs))

        return launch


# The WSL2 shape: cudaHostGetDevicePointer answers with an address that is not
# the host address, so a gather that used the host address would read garbage.
ALIAS_OFFSET = 0x2000_0000


@contextmanager
def _single_rank():
    """``VocabParallelEmbedding`` reads the TP topology; pin one rank."""
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        with get_parallel().override(
            tp_rank=0, tp_size=1, attn_tp_rank=0, attn_tp_size=1
        ):
            yield
    finally:
        override.restore()


def _meta_template(rows, dim):
    """The meta table the PLE layer hands the pinned wrapper (issue #39928)."""
    with torch.device("meta"):
        template = VocabParallelEmbedding(
            rows, dim, params_dtype=torch.float8_e4m3fn, output_dtype=torch.bfloat16
        )
    # The layer keeps the scale off the meta context, on the real device.
    template.register_buffer(
        "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
    )
    return template


def _gated_open_source(basenames, hold=None, release=None, error=None, order=None):
    """A patch for ``EarlyPleReader._open_source`` that stalls one shard's reads.

    The workers take extents off one shared cursor, so the per-file handle a test
    can hold up or break is the shard source: every extent of a named file waits
    for ``release`` (or raises ``error``) before it lands anywhere.
    """
    real = ple_direct_reader.EarlyPleReader._open_source

    def patch(reader, path):
        source = real(reader, path)
        if os.path.basename(path) in basenames:
            original = source.read_extent

            def gated(sink, dst, src, length):
                if order is not None:
                    order.append("reading")
                if hold is not None:
                    hold.set()
                if release is not None and not release.wait(10):
                    raise AssertionError("the test never released the shard")
                if error is not None:
                    raise error
                result = original(sink, dst, src, length)
                if order is not None:
                    order.append("read")
                return result

            source.read_extent = gated
        return source

    return patch


@contextmanager
def _tracked_mappings():
    """Every mapping made while the context is open, with the size it was made at.

    The port may make exactly one table mapping, and a read that was declined,
    aborted or timed out must not have mapped anything else.
    """
    created = []
    real = mmap.mmap

    def recording(*args, **kwargs):
        buf = real(*args, **kwargs)
        created.append((buf, len(buf)))
        return buf

    with mock.patch.object(ple_direct_reader.mmap, "mmap", recording):
        yield created


def _mapping_of_size(created, size):
    hits = [buf for buf, made in created if made == size]
    assert len(hits) == 1, [(m, b.closed) for b, m in created]
    return hits[0]


def _table_map_size(ckpt):
    return ple_direct_reader._early_plan(ckpt.folder)[0]["map_bytes"]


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
        del qwen4_exp._PINNED_TABLE_BUFFERS[:]
        self._dirs = []

    def tearDown(self):
        ple_direct_reader.reset_early_read()
        del qwen4_exp._PINNED_TABLE_BUFFERS[:]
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


def _addr(buf):
    """Base address of a mapping, the way the reader takes it."""
    return ple_direct_reader._buffer_addr(buf)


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
        gate = _gated_open_source(
            {"model-early-00009.safetensors"}, hold=hold, release=release
        )
        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate):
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
        gate = _gated_open_source(
            {os.path.basename(ckpt.pure_b)}, hold=hold, release=release
        )
        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate):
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

    def test_a_cancelled_read_settles_its_workers_and_releases_the_mapping(self):
        ckpt = self._checkpoint()
        hold, release = threading.Event(), threading.Event()
        gate = _gated_open_source(
            {"model-early-00009.safetensors"}, hold=hold, release=release
        )
        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate):
            with _tracked_mappings() as created:
                self._start(ckpt)
                reader = ple_direct_reader._EARLY_READER
                self.assertTrue(hold.wait(10))
                mapping = reader.mapping
                # The worker is inside one extent read; the cancellation is taken
                # between extents, so the give-up opens the gate and settles.
                threading.Timer(0.2, release.set).start()
                reader.abort("the launch gave up on it")
        self.assertFalse(reader.info["ok"])
        self.assertEqual(reader.info["reason"], "the launch gave up on it")
        self.assertIsNone(reader.mapping, "the one mapping, released once")
        self.assertRaises(ValueError, len, mapping)
        self.assertEqual(
            len(created), 1, "an aborted read made no second table mapping"
        )
        self.assertIsNone(
            ple_direct_reader.claim_early_table(ckpt.table_shape(), torch.float8_e4m3fn)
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
                with _tracked_mappings() as created:
                    self._start(ckpt)
                    reader = ple_direct_reader._EARLY_READER
                    self.assertIsNone(ple_direct_reader.claim_early_table(shape, dtype))
                self.assertFalse(ple_direct_reader.early_read_adopted())
                self.assertIsNone(reader.mapping, "the one mapping was released")
                mapping = _mapping_of_size(created, _table_map_size(ckpt))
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

    def test_an_adopted_table_is_adopted_without_any_registration(self):
        ckpt = self._checkpoint()
        self._start(ckpt)
        reader = ple_direct_reader._EARLY_READER
        cudart = RecordingCudart()
        with mock.patch.object(torch.cuda, "cudart", lambda: cudart), mock.patch.object(
            qwen4_exp, "_pinned_host_device_ptr", lambda ptr: ptr + ALIAS_OFFSET
        ):
            table, device_ptr, buf = qwen4_exp._allocate_pinned_table(
                ckpt.table_shape(), torch.float8_e4m3fn
            )
        self.assertIsNone(device_ptr, "a table that is not locked has no alias yet")
        self.assertEqual(cudart.calls, [], "nothing was page-locked at adoption")
        self.assertIs(buf, reader.mapping, "the table IS the read's one mapping")
        self.assertEqual(table.data_ptr(), reader.base)
        self.assertEqual(tuple(table.shape), ckpt.table_shape())
        self.assertTrue(table.is_contiguous())
        # The registration is what the post-load hook takes; the barrier in front
        # of it still completes the read, and the rows arrive either way.
        self.assertTrue(ple_direct_reader.finish_early_read())
        self.assertEqual(cudart.calls, [])
        self.assertEqual(
            table.view(torch.uint8).numpy().tobytes(), ckpt.expected_bytes()
        )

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


class TestEarlyPlanning(PleEarlyTestCase):
    """The plan and the mapping are made off the startup path, and only they are
    waited for: the scheduler entry returns while the checkpoint index and the
    shard headers are still being read, a claim can take the mapping while the
    payload streams, and a checkpoint that cannot be planned is declined with
    nothing mapped at all.
    """

    def test_the_entry_returns_while_the_plan_is_made(self):
        ckpt = self._checkpoint()
        plan_hold, plan_release = threading.Event(), threading.Event()
        read_hold, read_release = threading.Event(), threading.Event()
        real_plan = ple_direct_reader._early_plan

        def slow_plan(folder):
            plan_hold.set()
            plan_release.wait(5)
            return real_plan(folder)

        gate = _gated_open_source(
            {"model-early-00009.safetensors"}, hold=read_hold, release=read_release
        )
        claimed = []
        with mock.patch.object(
            ple_direct_reader, "_early_plan", slow_plan
        ), mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate):
            # The scheduler entry: no plan read, no table mapped, no waiting.
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            self.assertTrue(
                plan_hold.wait(10), "the plan is made on the read's own thread"
            )
            self.assertIsNone(reader.mapping, "nothing is mapped before the plan")
            waiter = threading.Thread(
                target=lambda: claimed.append(
                    ple_direct_reader.claim_early_table(
                        ckpt.table_shape(), torch.float8_e4m3fn
                    )
                )
            )
            waiter.start()
            waiter.join(0.3)
            self.assertTrue(waiter.is_alive(), "the claim waits for the plan")
            plan_release.set()
            waiter.join(10)
            self.assertFalse(waiter.is_alive())
            # The claim took the mapping, and the payload is still arriving: the
            # claim waited for the metadata and the map, not for the rows.
            self.assertIsNotNone(claimed[0], str(reader.info))
            buf, raw = claimed[0]
            self.assertIs(buf, reader.mapping)
            self.assertFalse(reader.info["ok"], "the rows are still on their way")
            self.assertTrue(read_hold.wait(10))
            read_release.set()
            self.assertTrue(ple_direct_reader.finish_early_read())
        self.assertEqual(raw.numpy().tobytes(), ckpt.expected_bytes())

    def test_a_plan_that_fails_wakes_the_claim_and_maps_nothing(self):
        ckpt = self._checkpoint()
        with _tracked_mappings() as created, mock.patch.object(
            ple_direct_reader,
            "_early_plan",
            side_effect=ple_direct_reader.EarlyReadError("no n-gram shard keys"),
        ):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            started = time.monotonic()
            self.assertIsNone(
                ple_direct_reader.claim_early_table(
                    ckpt.table_shape(), torch.float8_e4m3fn
                )
            )
            self.assertLess(
                time.monotonic() - started, 5, "the decline woke the waiting claim"
            )
        self.assertEqual(created, [], "a declined read maps nothing")
        self.assertFalse(reader.info["ok"])
        self.assertIn("no n-gram shard keys", str(reader.info["reason"]))
        self.assertFalse(ple_direct_reader.finish_early_read())

    def test_a_planning_error_nobody_predicted_still_settles_both_gates(self):
        # RuntimeError is not on the list of things a plan is expected to raise,
        # and a thread that dies before publishing would otherwise leave the
        # claim waiting for its timeout and the abort waiting forever.
        ckpt = self._checkpoint()
        with mock.patch.object(
            ple_direct_reader,
            "_early_plan",
            side_effect=RuntimeError("the index reader broke"),
        ):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            started = time.monotonic()
            self.assertIsNone(
                ple_direct_reader.claim_early_table(
                    ckpt.table_shape(), torch.float8_e4m3fn
                )
            )
            self.assertLess(
                time.monotonic() - started, 5, "the claim was woken, not timed out"
            )
        self.assertFalse(reader.info["ok"])
        self.assertIn("the index reader broke", str(reader.info["reason"]))
        self.assertFalse(ple_direct_reader.finish_early_read())

    def test_a_table_that_cannot_be_mapped_declines_and_closes_its_mapping(self):
        ckpt = self._checkpoint()
        with _tracked_mappings() as created, mock.patch.object(
            ple_direct_reader.torch, "frombuffer", side_effect=MemoryError("no table")
        ):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            started = time.monotonic()
            self.assertIsNone(
                ple_direct_reader.claim_early_table(
                    ckpt.table_shape(), torch.float8_e4m3fn
                )
            )
            self.assertLess(time.monotonic() - started, 5, "the claim was woken")
        self.assertEqual(len(created), 1, "the one mapping the read tried to publish")
        self.assertTrue(created[0][0].closed, "the unmappable table was closed")
        self.assertFalse(reader.info["ok"])
        self.assertIn("MemoryError", str(reader.info["reason"]))
        self.assertFalse(ple_direct_reader.finish_early_read())

    def test_a_plan_that_overruns_the_claim_deadline_fails_the_startup(self):
        # A wedged plan is not an absent one: the claim is failed promptly, the
        # read is cancelled, and nobody waits the worker out or maps the table a
        # second time beside it.
        ckpt = self._checkpoint()
        hold, release = threading.Event(), threading.Event()
        real_plan = ple_direct_reader._early_plan

        def wedged_plan(folder):
            hold.set()
            release.wait(10)
            return real_plan(folder)

        with _tracked_mappings() as created, mock.patch.object(
            ple_direct_reader, "_early_plan", wedged_plan
        ):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            self.assertTrue(hold.wait(10), "the plan is wedged")
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                ple_direct_reader.claim_early_table(
                    ckpt.table_shape(), torch.float8_e4m3fn, timeout_s=0.05
                )
            self.assertLess(
                time.monotonic() - started, 5, "the claim did not wait the worker out"
            )
            self.assertTrue(reader._abort.is_set(), "the wedged read was cancelled")
            self.assertIn("did not publish", str(reader.info["reason"]))
            self.assertFalse(ple_direct_reader.early_read_adopted())
            self.assertIsNone(reader.mapping)
            release.set()
            self.assertTrue(reader._done.wait(10), "the cancelled read settled")
        self.assertEqual(created, [], "no mapping was made, so none was left behind")
        self.assertFalse(reader.info["ok"])
        self.assertIsNone(reader.mapping)
        self.assertFalse(ple_direct_reader.finish_early_read())


class TestEarlyAdoptedRegistration(PleEarlyTestCase):
    """Where the registration of an adopted table goes: the model's post-load
    hook, after the barrier and after every write to the rows, once, at the exact
    table size, and with the alias both gather paths read (issue #64). The CUDA
    runtime is the recording stand-in the allocation suite uses; the device alias
    resolves somewhere deliberately distinct from the host address, as on WSL2.
    """

    def _adopted(self, ckpt, cudart, alias=ALIAS_OFFSET):
        """(root, embedding) whose pinned table is the adopted early mapping.

        The CUDA stand-ins stay patched for the test: the registration these
        tests look for happens in the post-load hook, not during the build.
        """
        self._start(ckpt)
        resolve = alias if callable(alias) else (lambda ptr: ptr + alias)
        for spy in (
            mock.patch.object(torch.cuda, "cudart", lambda: cudart),
            mock.patch.object(qwen4_exp, "_pinned_host_device_ptr", resolve),
        ):
            spy.start()
            self.addCleanup(spy.stop)
        with _single_rank():
            emb = Qwen4ExpPinnedHostEmbedding(_meta_template(*ckpt.table_shape()))
        return _model_tree(ckpt.table_rows, 5, emb.weight, ngram=emb), emb

    def _expected(self, ckpt, weight):
        """Table bytes a completed read must leave, over this table's own rows."""
        tail = (weight.shape[0] - ckpt.table_rows) * ckpt.dim
        return ckpt.expected_bytes() + b"\x00" * max(0, tail)

    def test_the_adopted_table_is_registered_once_at_post_load(self):
        ckpt = self._checkpoint()
        cudart = RecordingCudart()
        root, emb = self._adopted(ckpt, cudart)
        weight = emb.weight
        self.assertEqual(cudart.calls, [], "the model build pinned nothing")
        self.assertIsNone(weight._ple_device_ptr)
        self.assertTrue(weight._ple_ptr_pending)
        self.assertTrue(ple_direct_reader.early_read_adopted())

        root.post_load_weights()

        nbytes = weight.numel() * weight.element_size()
        self.assertEqual(cudart.calls, [(weight.data_ptr(), nbytes, _PORTABLE_MAPPED)])
        self.assertFalse(weight._ple_ptr_pending)
        # The alias is published to both gather paths, and it is the alias rather
        # than the host address the registration was taken at.
        self.assertEqual(weight._ple_device_ptr, weight.data_ptr() + ALIAS_OFFSET)
        self.assertEqual(emb._gather_weight_ptr, weight._ple_device_ptr)
        self.assertEqual(qwen4_exp._PINNED_TABLE_BUFFERS, [emb._ple_host_mapping])
        self.assertFalse(emb._ple_host_mapping.closed)
        self.assertEqual(
            weight.view(torch.uint8).numpy().tobytes(), self._expected(ckpt, weight)
        )

    def test_the_registration_is_idempotent(self):
        ckpt = self._checkpoint()
        cudart = RecordingCudart()
        root, emb = self._adopted(ckpt, cudart)
        root.post_load_weights()
        root.post_load_weights()  # the loader may call the hook twice
        root._register_adopted_ple_tables()
        self.assertEqual(len(cudart.calls), 1)
        self.assertEqual(len(qwen4_exp._PINNED_TABLE_BUFFERS), 1)
        self.assertIsNotNone(emb._gather_weight_ptr)

    def test_a_gather_before_the_registration_fails_closed(self):
        ckpt = self._checkpoint()
        cudart = RecordingCudart()
        _root, emb = self._adopted(ckpt, cudart)
        with mock.patch.object(
            qwen4_exp, "_gather_ple_embedding_from_pinned_kernel", KernelLaunches()
        ):
            with self.assertRaisesRegex(RuntimeError, "before it was page-locked"):
                emb.gather(torch.zeros((2,), dtype=torch.long))
        with self.assertRaisesRegex(RuntimeError, "no usable device alias"):
            qwen4_ple_module.pinned_gather_ptr(emb.weight)
        self.assertEqual(cudart.calls, [])
        ple_direct_reader.finish_early_read()

    def test_a_refilled_table_is_registered_after_the_refill(self):
        # A read that broke leaves the model the same mapping with no rows in it;
        # the ordinary reader refills them, and the pin still waits for that.
        ckpt = self._checkpoint()
        cudart = RecordingCudart(
            on_register=lambda: table.view(torch.uint8).numpy().tobytes()
        )
        table = None
        hold, release = threading.Event(), threading.Event()
        gate = _gated_open_source(
            {os.path.basename(ckpt.pure_b)},
            hold=hold,
            release=release,
            error=OSError(errno.EIO, "simulated device failure"),
        )
        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate):
            root, emb = self._adopted(ckpt, cudart)
            self.assertTrue(hold.wait(10))
            release.set()
            table = emb.weight
            self.assertFalse(ple_direct_reader.finish_early_read())
            self.assertFalse(cudart.calls)
            for idx, tensor in ckpt.tensors.items():
                table[
                    idx * ckpt.shard_rows : idx * ckpt.shard_rows + tensor.shape[0]
                ] = tensor
            root.post_load_weights()
        self.assertEqual(
            cudart.calls,
            [
                (
                    table.data_ptr(),
                    table.numel() * table.element_size(),
                    _PORTABLE_MAPPED,
                )
            ],
        )
        self.assertEqual(
            cudart.registered_bytes,
            self._expected(ckpt, table),
            "pinned after the refill",
        )

    def test_a_registration_that_breaks_leaves_the_table_backed_and_unpinned(self):
        """A failed pin must not unmap a live tensor, and is never retried."""

        def no_alias(_ptr):
            raise RuntimeError("alias resolution failed")

        for case, cudart, alias, unregistered in (
            ("register", RecordingCudart(result=7), ALIAS_OFFSET, []),
            ("alias", RecordingCudart(), no_alias, "ptr"),
            ("unregister", FailingUnregisterCudart(), no_alias, "ptr"),
        ):
            with self.subTest(case=case):
                # One read, one table, one barrier per case: subTests do not get a
                # fresh setUp, so the previous case's hand-off is cleared here.
                ple_direct_reader.reset_early_read()
                del qwen4_exp._PINNED_TABLE_BUFFERS[:]
                ckpt = self._checkpoint()
                root, emb = self._adopted(ckpt, cudart, alias=alias)
                reader = ple_direct_reader._ADOPTED
                self.assertTrue(ple_direct_reader.finish_early_read())
                with self.assertRaises(Exception):
                    root.post_load_weights()
                self.assertEqual(len(cudart.calls), 1, "one registration attempt")
                # The rows are still there for the tensor that holds them, and the
                # mapping was not closed out from under it.
                self.assertFalse(emb._ple_host_mapping.closed)
                self.assertEqual(
                    emb.weight.view(torch.uint8).numpy().tobytes(),
                    self._expected(ckpt, emb.weight),
                )
                if case == "unregister":
                    self.assertIs(
                        reader.mapping,
                        emb._ple_host_mapping,
                        "a registration CUDA may still hold keeps its owner, and "
                        "the reader still owns the read it did not let go of",
                    )
                    self.assertTrue(ple_direct_reader.early_read_adopted())
                else:
                    self.assertIsNone(reader.mapping, "the reader let the table go")
                    self.assertFalse(ple_direct_reader.early_read_adopted())
                    self.assertIn(
                        "registration failed",
                        str(reader.info["reason"]),
                        "the read says it was given up on",
                    )
                # No usable alias, so both gathers still fail closed, and a second
                # post-load does not register the address a second time.
                self.assertIsNone(emb.weight._ple_device_ptr)
                self.assertIsNone(emb._gather_weight_ptr)
                self.assertRaises(
                    RuntimeError, qwen4_ple_module.pinned_gather_ptr, emb.weight
                )
                with mock.patch.object(
                    qwen4_exp,
                    "_gather_ple_embedding_from_pinned_kernel",
                    KernelLaunches(),
                ):
                    self.assertRaises(
                        RuntimeError, emb.gather, torch.zeros((2,), dtype=torch.long)
                    )
                root.post_load_weights()
                self.assertEqual(len(cudart.calls), 1, "the attempt is spent")
                expected = unregistered if unregistered == [] else [cudart.calls[0][0]]
                self.assertEqual(cudart.unregistered, expected)
                self.assertEqual(
                    qwen4_exp._PINNED_TABLE_BUFFERS,
                    [emb._ple_host_mapping] if case == "unregister" else [],
                    "a registration CUDA could not undo keeps its pages; "
                    "an undone one does not",
                )


class TestEarlyExtents(PleEarlyTestCase):
    """The ported read itself: one shared list of small extents over unaligned,
    multi-shard ranges, each shard read its own way, and the short-read/EOF and
    refusal rules it keeps."""

    def test_extents_are_shared_sorted_bounded_and_still_proved_by_range(self):
        ckpt = self._checkpoint(shard_rows=512, dim=16, short_last=512)
        with mock.patch.object(ple_direct_reader, "_CHUNK", 4096):
            self._start(ckpt)
            reader = ple_direct_reader._EARLY_READER
            self.assertTrue(reader.wait_ready())
            extents, covered = reader._extents()
            self.assertTrue(extents)
            self.assertEqual(extents, sorted(extents), "sorted by (file, offset)")
            self.assertLessEqual(max(length for _, _, length, _ in extents), 4096)
            ranges = sum(len(entries) for entries in reader._files.values())
            self.assertEqual(
                len(extents),
                2 * ranges,
                "every row range was cut into exactly two 4 KiB extents",
            )
            self.assertEqual(
                sorted(key for path in covered for key, _, _, _ in covered[path]),
                sorted(_shard_key(CKPT_PREFIX, i) for i in range(5)),
                "coverage is still proved per planned range, not per extent",
            )
            raw, _ = self._claim(ckpt)
            self.assertTrue(ple_direct_reader.finish_early_read())
        self.assertEqual(raw.numpy().tobytes(), ckpt.expected_bytes())
        rows = raw.view(torch.float8_e4m3fn).view(-1, ckpt.dim)
        for idx, tensor in ckpt.tensors.items():
            self.assertEqual(
                rows[idx * ckpt.shard_rows : idx * ckpt.shard_rows + tensor.shape[0]]
                .view(torch.uint8)
                .numpy()
                .tobytes(),
                _raw(tensor),
                idx,
            )

    def test_each_shard_is_read_its_own_way_and_a_short_read_stays_an_error(self):
        # Three shapes of one file: O_DIRECT works, O_DIRECT is refused at the
        # first read, O_DIRECT is refused at the open. Only the first bounces and
        # copies, and in every case the destination holds the checkpoint's bytes
        # -- a file that went to the page cache is never bounced and memcpy'd
        # again, from its refused extent on.
        folder = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(folder)
        if not _supports_direct(folder):
            self.skipTest("filesystem does not support O_DIRECT")
        keys = [f"a.ngram_embedding.shard_{i}.weight" for i in (0, 1)]
        tensors = {key: _fp8_bytes(4, 8, 20 + i) for i, key in enumerate(keys)}
        path = _write_shard(folder, "modes.safetensors", tensors)
        plan = [(key,) + _header_offset(path, key) for key in keys]
        starts = [0]
        for _, _, nbytes in plan[:-1]:
            starts.append(starts[-1] + nbytes)
        payload = b"".join(_raw(tensors[key]) for key, _, _ in plan)
        dest = mmap.mmap(-1, len(payload))
        self.addCleanup(dest.close)
        copies = []
        native = ple_direct_reader._load_memcpy()

        def memcpy(dst, src, length):
            copies.append(length)
            return native(dst, src, length)

        def read_all(source):
            del copies[:]
            sink = ple_direct_reader._ExtentSink(dest, _addr(dest), memcpy)
            try:
                for (key, start, nbytes), dst in zip(plan, starts):
                    source.read_extent(sink, dst, start, nbytes)
            finally:
                sink.close()
            return bytes(memoryview(dest))

        source = ple_direct_reader._ShardSource(path, True)
        self.assertEqual(read_all(source), payload)
        self.assertEqual(copies, [nbytes for _, _, nbytes in plan], "direct copies")
        self.assertFalse(source.fell_back)
        source.close()

        source = ple_direct_reader._ShardSource(path, True)
        real_pread = source._pread
        refused = []

        def refusing(view, start, required):
            if not refused:
                refused.append(start)
                raise OSError(errno.EINVAL, "takes the flag, not the read")
            return real_pread(view, start, required)

        source._pread = refusing
        self.assertEqual(read_all(source), payload)
        self.assertEqual(copies, [], "no memcpy for a file on the page cache")
        self.assertTrue(source.fell_back)
        self.assertFalse(source.direct)
        self.assertEqual(len(refused), 1, "refused once; the settled mode is kept")
        source.close()

        real_open = os.open

        def refusing_open(file, flags, *args):
            if flags & getattr(os, "O_DIRECT", 0):
                raise OSError(errno.EINVAL, "no O_DIRECT here")
            return real_open(file, flags, *args)

        with mock.patch.object(ple_direct_reader.os, "open", refusing_open):
            source = ple_direct_reader._ShardSource(path, True)
        self.assertEqual(read_all(source), payload)
        self.assertEqual(copies, [], "buffered from the first extent")
        self.assertTrue(source.fell_back)
        self.assertFalse(source.direct)
        source.close()

        # The EOF rule is the same one the serial reader keeps: only the aligned
        # tail slop past the end of the file may be missing.
        alignment = ple_direct_reader._ALIGNMENT
        source = ple_direct_reader._ShardSource(path, False)
        offset, nbytes = plan[0][1], plan[0][2]
        with memoryview(bytearray(nbytes + alignment)) as view:
            source._pread(view, offset - (offset % alignment), nbytes)
            window = min(
                len(view), os.path.getsize(path) - (offset - offset % alignment)
            )
            self.assertEqual(
                _read_range(path, offset - offset % alignment, window),
                bytes(view[:window]),
            )
            with self.assertRaises(OSError) as ctx:
                source._pread(view, 0, os.path.getsize(path) + 1)
        self.assertEqual(ctx.exception.errno, errno.EIO)
        source.close()

    def test_a_blocked_buffered_reopen_publishes_one_descriptor_to_every_reader(self):
        # The fallback must not look settled before its descriptor exists. With
        # the buffered reopen held open, a second worker that arrives for another
        # extent of the same file waits for the published pair -- and both extents
        # then land buffered and byte-exact, with no bounce and no copy.
        folder = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(folder)
        keys = [
            "a.ngram_embedding.shard_0.weight",
            "a.ngram_embedding.shard_1.weight",
        ]
        tensors = {key: _fp8_bytes(4, 8, 40 + i) for i, key in enumerate(keys)}
        path = _write_shard(folder, "reopen-race.safetensors", tensors)
        plan = [(key,) + _header_offset(path, key) for key in keys]
        dest = mmap.mmap(-1, sum(nbytes for _, _, nbytes in plan))
        self.addCleanup(dest.close)
        destinations = [0, plan[0][2]]
        source = ple_direct_reader._ShardSource(path, True)
        source._pread = mock.Mock(side_effect=OSError(errno.EINVAL, "no direct read"))
        real_open = os.open
        reopening, unblock = threading.Event(), threading.Event()

        def slow_open(file, flags, *args):
            if not flags & getattr(os, "O_DIRECT", 0):
                reopening.set()
                unblock.wait(5)
            return real_open(file, flags, *args)

        outcomes = {}

        def read(index, name):
            _, start, nbytes = plan[index]
            sink = ple_direct_reader._ExtentSink(dest, _addr(dest), None)
            try:
                source.read_extent(sink, destinations[index], start, nbytes)
                outcomes[name] = None
            except BaseException as exc:
                outcomes[name] = exc
            finally:
                sink.close()

        with mock.patch.object(ple_direct_reader.os, "open", slow_open):
            first = threading.Thread(target=read, args=(0, "first"))
            first.start()
            self.assertTrue(reopening.wait(5), "the buffered reopen is in progress")
            second = threading.Thread(target=read, args=(1, "second"))
            second.start()
            second.join(0.3)
            self.assertTrue(
                second.is_alive(), "no reader passes the gate before the fd exists"
            )
            unblock.set()
            for thread in (first, second):
                thread.join(10)
        self.assertEqual(outcomes, {"first": None, "second": None}, str(outcomes))
        self.assertEqual(
            bytes(memoryview(dest)), b"".join(_raw(tensors[key]) for key in keys)
        )
        self.assertTrue(source.fell_back)
        self.assertFalse(source.direct)
        source.close()

    def test_a_sink_that_cannot_be_built_or_closed_reports_no_coverage(self):
        # Nothing about a broken read may be reported as coverage: the workers
        # fail on the way in (or on the way out) and the answer the loader gets is
        # "no rows", not the precomputed map of what they were going to write.
        class NoSink:
            def __init__(self, *args, **kwargs):
                raise MemoryError("no sink for this worker")

        class LeakySink(ple_direct_reader._ExtentSink):
            def close(self):
                super().close()
                raise RuntimeError("the export came back held")

        for injected, why in ((NoSink, "setup"), (LeakySink, "teardown")):
            with self.subTest(stage=why):
                ple_direct_reader.reset_early_read()
                ckpt = self._checkpoint()
                with mock.patch.object(ple_direct_reader, "_ExtentSink", injected):
                    self._start(ckpt)
                    reader = ple_direct_reader._EARLY_READER
                    raw, _ = self._claim(ckpt)
                    started = time.monotonic()
                    self.assertFalse(ple_direct_reader.finish_early_read())
                    self.assertLess(
                        time.monotonic() - started, 10, "the handoff was answered"
                    )
                    self.assertFalse(
                        ple_direct_reader.already_read(
                            ckpt.pure_a, _plan_of(ckpt, raw, ckpt.pure_a, [0])
                        ),
                        "zero coverage from a read that could not run",
                    )
                self.assertFalse(reader.info["ok"])
                self.assertEqual(ple_direct_reader._COVERED, {})
                self.assertIn(
                    "MemoryError" if why == "setup" else "RuntimeError",
                    str(reader.info["reason"]),
                )
                if why == "setup":
                    self.assertEqual(
                        raw.numpy().tobytes(),
                        b"\x00" * raw.numel(),
                        "an unread table stays the zeros it was mapped as",
                    )
                # A read that could not hand its export back may well have placed
                # every row, and it still vouches for none of them.

    def test_a_settled_direct_shard_reads_its_later_extents_concurrently(self):
        # The first direct read that works settles the probe. After that, extents
        # of the same shard are read side by side rather than one at a time behind
        # a lock that has nothing left to protect: the barrier is the proof, since
        # two reads have to be in flight at once or the wait breaks.
        folder = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(folder)
        if not _supports_direct(folder):
            self.skipTest("filesystem does not support O_DIRECT")
        keys = [f"a.ngram_embedding.shard_{i}.weight" for i in (0, 1, 2)]
        tensors = {key: _fp8_bytes(4, 8, 50 + i) for i, key in enumerate(keys)}
        path = _write_shard(folder, "concurrent.safetensors", tensors)
        plan = [(key,) + _header_offset(path, key) for key in keys]
        destinations, run = [], 0
        for _, _, nbytes in plan:
            destinations.append(run)
            run += nbytes
        dest = mmap.mmap(-1, run)
        self.addCleanup(dest.close)
        source = ple_direct_reader._ShardSource(path, True)
        self.addCleanup(source.close)
        together = threading.Barrier(2, timeout=10)
        in_read = []
        real_pread = source._pread

        def in_flight(view, start, required):
            in_read.append(start)
            if len(in_read) > 1:
                together.wait()
            return real_pread(view, start, required)

        source._pread = in_flight
        memcpy = ple_direct_reader._load_memcpy()
        outcomes = {}

        def read(index, name):
            sink = ple_direct_reader._ExtentSink(dest, _addr(dest), memcpy)
            try:
                _, start, nbytes = plan[index]
                source.read_extent(sink, destinations[index], start, nbytes)
                outcomes[name] = None
            except BaseException as exc:
                outcomes[name] = exc
            finally:
                sink.close()

        read(0, "settling")
        self.assertIsNone(outcomes["settling"])
        self.assertTrue(source.probed and source.direct, "the probe is over")
        self.assertEqual(len(in_read), 1, "the settling extent needed no help")
        later = [
            threading.Thread(target=read, args=(index, name))
            for index, name in ((1, "one"), (2, "two"))
        ]
        for thread in later:
            thread.start()
        for thread in later:
            thread.join(15)
        self.assertEqual(
            [outcomes.get("one"), outcomes.get("two")], [None, None], str(outcomes)
        )
        self.assertEqual(len(in_read), 3, "both later extents entered the read")
        self.assertEqual(
            bytes(memoryview(dest)), b"".join(_raw(tensors[key]) for key in keys)
        )

    def test_a_direct_read_stops_at_known_eof_without_a_redundant_retry(self):
        # The tail slop of the last aligned range is not in the file, and asking
        # for it is not free: at an unaligned offset a direct descriptor answers
        # EINVAL, which is the very code a fallback reads as a refusal. The read
        # stops at the end it already knows -- and a payload that really is short
        # still comes back as a short read.
        folder = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(folder)
        key = "a.ngram_embedding.shard_0.weight"
        path = _write_shard(folder, "eof.safetensors", {key: _fp8_bytes(4, 8, 60)})
        source = ple_direct_reader._ShardSource(path, False)
        self.addCleanup(source.close)
        offset, nbytes = _header_offset(path, key)
        alignment = ple_direct_reader._ALIGNMENT
        lo = offset - offset % alignment
        size = os.path.getsize(path)
        available = size - lo
        real_preadv = os.preadv
        calls = []

        def scripted(fd, views, start):
            calls.append((start, len(views[0])))
            if start == lo:
                # Positive and short: the slop is past the end of the file.
                return real_preadv(fd, views, start)
            raise OSError(errno.EINVAL, "unaligned tail retry")

        view_len = available + alignment
        with mock.patch.object(ple_direct_reader.os, "preadv", scripted):
            with memoryview(bytearray(view_len)) as view:
                source._pread(view, lo, nbytes)
                self.assertEqual(calls, [(lo, view_len)], "one read, no retry")
                window = min(view_len, available)
                self.assertEqual(bytes(view[:window]), _read_range(path, lo, window))
                del calls[:]
                with self.assertRaises(OSError) as short:
                    source._pread(view, 0, size + 1)
        self.assertEqual(short.exception.errno, errno.EIO)
        self.assertEqual(len(calls), 1, "a short payload is not retried either")

    def test_a_failed_buffered_reopen_gives_up_its_direct_descriptor(self):
        # The fallback takes the direct descriptor back whether or not the
        # buffered open works: a startup that cannot read this way must not also
        # leak a descriptor, and the extent it was reading covers nothing.
        folder = tempfile.mkdtemp(dir=TEST_DIR)
        self._dirs.append(folder)
        key = "a.ngram_embedding.shard_0.weight"
        tensors = {key: _fp8_bytes(4, 8, 9)}
        path = _write_shard(folder, "reopen.safetensors", tensors)
        offset, nbytes = _header_offset(path, key)
        dest = mmap.mmap(-1, nbytes)
        self.addCleanup(dest.close)
        real_open = os.open
        direct_fds = []

        def opening(file, flags, *args):
            if not flags & getattr(os, "O_DIRECT", 0):
                raise OSError(errno.EMFILE, "out of file descriptors")
            fd = real_open(file, flags, *args)
            direct_fds.append(fd)
            return fd

        with mock.patch.object(ple_direct_reader.os, "open", opening):
            source = ple_direct_reader._ShardSource(path, True)
            source._pread = mock.Mock(
                side_effect=OSError(errno.EINVAL, "takes the flag, not the read")
            )
            sink = ple_direct_reader._ExtentSink(dest, _addr(dest), None)
            with self.assertRaises(OSError) as ctx:
                source.read_extent(sink, 0, offset, nbytes)
            self.assertEqual(ctx.exception.errno, errno.EMFILE)
            with self.assertRaises(OSError) as again:
                source.read_extent(sink, 0, offset, nbytes)
            self.assertEqual(
                again.exception.errno,
                errno.EMFILE,
                "the next extent reports the same failure rather than reading "
                "direct over a descriptor that is gone",
            )
            sink.close()
        self.addCleanup(source.close)
        self.assertEqual(len(direct_fds), 1)
        with self.assertRaises(OSError):
            os.fstat(direct_fds[0])
        self.assertEqual(bytes(memoryview(dest)), b"\x00" * nbytes, "covers nothing")
        source.close()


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
        hold, release = threading.Event(), threading.Event()
        # Hold the read open until the table has been claimed, then break: the
        # mapping is the model's table now, and it has no rows in it.
        gate = _gated_open_source(
            {
                "model-early-00001.safetensors",
                "model-early-00009.safetensors",
                "model-early-00010.safetensors",
            },
            hold=hold,
            release=release,
            error=OSError(errno.EIO, "simulated device failure"),
        )
        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate):
            self._start(ckpt)
            raw, _ = self._claim(ckpt)
            _, filler = self._tree(ckpt)
            self.assertTrue(hold.wait(10))
            release.set()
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
        gate = _gated_open_source(
            {"model-early-00009.safetensors"},
            hold=hold,
            release=release,
            order=order,
        )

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
            mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate),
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
        gate = _gated_open_source(
            {"model-early-00009.safetensors"}, hold=hold, release=release
        )
        with mock.patch.object(ple_direct_reader.EarlyPleReader, "_open_source", gate):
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
