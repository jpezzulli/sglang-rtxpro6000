# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the bulk serialized-NVFP4 routed-expert loader.

The fixture writes small safetensors checkpoints whose bytes are unique per
(layer, expert, projection, kind, row, column), so a row/column, expert-order,
gate/up, block-scale or scalar-scale mistake - and an accidental replication of
one rank's slice into the other - fails a byte comparison instead of passing by
accident. Both sides start from the same sentinel, and every bulk result is
compared against the placement the real ``FusedMoE.weight_loader`` produces for
the same rank, plus hand-worked checks for the slices that matter most.

Run against a real checkpoint, no server boot needed::

    PENNY_BULK_CHECKPOINT=/models/nvfp4/expert-shard-layer0 \\
        python3 test/registered/unit/model_loader/test_moe_bulk_load.py -v \\
        TestRealCheckpoint
    # this rank's slice at MoE TP2:  PENNY_BULK_TP=2 PENNY_BULK_RANK=1
    # another layer of the same checkpoint: PENNY_BULK_LAYERS=7
    # the padded destination rules:  PENNY_BULK_PADDED=1  (default)
    # on the GPU, so the Triton scatter runs and both paths are timed:
    #                                PENNY_BULK_DEVICE=cuda
    # re-check samples inside the run:  PENNY_BULK_VERIFY=1

Run the class twice, once per rank, against each checkpoint of a release, to
get the byte-for-byte check and the stock-versus-bulk timing the reviewer
needs. On CPU the host scatter runs and no timings should be quoted; on CUDA
the test asserts the Triton scatter actually launched, so a silent fall to the
host path can never masquerade as a GPU result. Pin the host to one math thread
(OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1) when comparing
timings, so the stock pass is not handed extra cores.
"""

import errno
import json
import os
import struct
import tempfile
import threading
import time
import unittest
import zlib
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import safetensors
import safetensors.torch
import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
)
from sglang.srt.model_loader import moe_bulk_loader as bulk
from sglang.srt.model_loader.weight_utils import (
    buffered_multi_thread_safetensors_weights_iterator,
    safetensors_weights_iterator,
)
from sglang.srt.models.qwen4_exp import (
    PLE_HOST_RAM_KEY_HINTS,
    Qwen4ExpForConditionalGeneration,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=45, suite="base-a-test-cpu")

if not torch.cuda.is_available():
    # create_weights swizzles a copy of the block scales, and that helper ends in
    # .cuda(). The swizzle belongs to process_weights_after_loading rather than to
    # placement, so the CPU fixture only needs the destination to exist.
    from sglang.srt.layers.quantization import modelopt_quant

    modelopt_quant.swizzle_blockscale = lambda scale: scale.clone()

HIDDEN, INTERMEDIATE, EXPERTS = 64, 96, 3
GROUP = 16
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
KINDS = ("weight", "weight_scale", "weight_scale_2", "input_scale")
# Destination parameters, in the order a reviewer will want them checked.
PARAMETERS = tuple(f"{prefix}{kind}" for kind in KINDS for prefix in ("w13_", "w2_"))
SENTINEL = 0xA5
# Gate and up input scales may disagree: _load_single_value overwrites the whole
# expert row per key, so the later key in stream order wins in both paths, and
# the plan keeps its own copy of that order.
SCALAR = {
    "weight_scale_2": lambda expert, projection: 1.0
    + expert / 8
    + (0.0, 0.5, 0.25)[PROJECTIONS.index(projection)],
    "input_scale": lambda expert, projection: 2.0 + expert / 16,
}


def pattern(layer, expert, projection, kind, row, column):
    """A byte that depends on every coordinate a placement can get wrong."""
    seed = (
        (layer + 1) * 3
        + (expert + 1) * 31
        + (row + 1) * 7
        + (column + 1) * 11
        + zlib.crc32(projection.encode())
        + zlib.crc32(kind.encode())
    )
    return (seed * 1103515245 + 12345) % 251 + 1


def matrix(layer, expert, projection, kind, rows, columns):
    """A byte tensor whose every byte differs from the ones beside it.

    Vectorized form of :func:`pattern`; ``test_pattern_is_the_documented_bytes``
    keeps the two honest, because a fixture that quietly stopped depending on a
    coordinate would let a wrong placement pass.
    """
    seed = (
        (layer + 1) * 3
        + (expert + 1) * 31
        + zlib.crc32(projection.encode())
        + zlib.crc32(kind.encode())
    )
    rows_, columns_ = torch.arange(rows).unsqueeze(1), torch.arange(columns).unsqueeze(
        0
    )
    seed = seed + (rows_ + 1) * 7 + (columns_ + 1) * 11
    return ((seed * 1103515245 + 12345) % 251 + 1).to(torch.uint8)


def extents(kind, projection, hidden=HIDDEN, intermediate=INTERMEDIATE):
    """(rows, columns) of one expert's checkpoint tensor for this geometry."""
    if projection == "down_proj":
        return (
            (hidden, intermediate // 2)
            if kind == "weight"
            else (hidden, intermediate // GROUP)
        )
    return (
        (intermediate, hidden // 2)
        if kind == "weight"
        else (intermediate, hidden // GROUP)
    )


class QuantConfig:
    """The pieces of ModelOptFp4Config that the loader and method read."""

    is_nvfp4_online = False
    use_per_token_activation = False

    def __init__(self, name="modelopt_fp4", serialized=True, group_size=GROUP):
        self._name = name
        self.is_checkpoint_nvfp4_serialized = serialized
        self.group_size = group_size

    def get_name(self):
        return self._name


def make_layer(
    *,
    tp_size=1,
    tp_rank=0,
    ep_size=1,
    ep_rank=0,
    gated=True,
    trtllm=False,
    cutlass=False,
    padded=False,
    triton_kernels=False,
    shared=False,
    quant=None,
    experts=EXPERTS,
    hidden=HIDDEN,
    intermediate=None,
    layer_id=0,
):
    """A FusedMoE holding this rank's stock expert buffers, minus the mesh.

    ``FusedMoE.__new__`` plus the attributes ``_weight_loader_impl`` reads is
    enough to run production placement without a distributed environment, so
    "matches stock" here means matches the loader that ships. ``intermediate`` is
    the per-partition size, so the default splits the fixture's width across MoE
    TP the way a real layer does, and ``use_padded_loading`` is a cached property
    that the test seeds to stand in for either stock path. No ``moe_dp_*`` is
    seeded on purpose: the shipped FusedMoE keeps expert data parallelism in the
    parallel context, not on the module, and the planner must read it from there.
    """
    if intermediate is None:
        intermediate = INTERMEDIATE // tp_size
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.moe_ep_size, layer.moe_ep_rank = ep_size, ep_rank
    layer.moe_tp_size, layer.moe_tp_rank = tp_size, tp_rank
    layer.num_experts = layer.num_local_experts = experts
    layer._num_global_routed = layer._num_local_routed = experts
    layer._expert_storage_rank = 0
    layer._has_fused_shared = shared
    layer.num_fused_shared_experts = 0
    layer.layer_id = layer_id
    layer.use_triton_kernels = triton_kernels
    layer.use_presharded_weights = False
    layer.use_flashinfer_trtllm_moe = trtllm
    layer.use_flashinfer_mxfp4_moe = False
    layer.use_flashinfer_cutedsl_moe = False
    layer.use_deep_gemm = False
    layer.scheme = None
    layer._pending_fp8_shared_weights = {}
    layer._pending_fp8_shared_scales = {}
    layer.moe_runner_config = SimpleNamespace(
        is_gated=gated,
        activation="silu",
        swiglu_limit=None,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        apply_router_weight_on_input=False,
        extra_kwargs={},
    )
    layer.quant_config = quant = quant or QuantConfig()
    # The two up-proj-first flags are read-only properties of the global backend
    # setting, so the order variants need a subclass rather than an assignment.
    # The name has to keep the "ModelOpt" substring the stock loader dispatches
    # on, and isinstance still sees the real method the planner checks for.
    method_class = type(
        "ModelOptNvFp4FusedMoEMethodForTest",
        (ModelOptNvFp4FusedMoEMethod,),
        {
            name: property(lambda _self: cutlass)
            for name in (
                "enable_flashinfer_cutlass_moe",
                "enable_flashinfer_cutedsl_moe",
                "_is_cutedsl_v2_standard",
            )
        },
    )
    method = method_class.__new__(method_class)
    method.quant_config = quant
    method.enable_flashinfer_trtllm_moe = trtllm
    method._cache_permute_indices = {}
    method.moe_runner_config = layer.moe_runner_config
    layer.quant_method = method
    layer.__dict__["use_padded_loading"] = padded
    method.create_weights(
        layer,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate,
        params_dtype=torch.bfloat16,
        weight_loader=FusedMoE.weight_loader.__get__(layer, FusedMoE),
    )
    return layer


class Model(torch.nn.Module):
    """Qwen4Exp stand-in: expert modules at the real names, no attention."""

    language_model_only = True

    def __init__(self, layers, experts=EXPERTS, quant=None):
        super().__init__()
        # The attributes Qwen4ExpForConditionalGeneration.load_weights reads.
        self.config = SimpleNamespace(
            num_experts=experts,
            encoder_only=False,
            tie_word_embeddings=False,
            hidden_size=HIDDEN,
            vocab_size=8,
        )
        self.start_layer = 0
        self.end_layer = max(layers) + 1 if layers else 1
        # ModuleDict, not ModuleList: a block's parameter names carry its real
        # layer id, so a checkpoint for layer 7 cannot be routed to position 1
        # and the EPLB rows and the destination parameters agree.
        blocks = torch.nn.ModuleDict()
        for index in sorted(layers):
            mlp = torch.nn.Module()
            mlp.add_module("experts", layers[index])
            block = torch.nn.Module()
            block.add_module("mlp", mlp)
            blocks[str(index)] = block
        body = torch.nn.Module()
        body.add_module("layers", blocks)
        self.add_module("model", body)
        # One parameter outside the expert scope, to prove mixed streams survive.
        self.ordinary = torch.nn.Parameter(
            torch.zeros(4, dtype=torch.float32), requires_grad=False
        )
        self.quant_config = quant or QuantConfig()

    def post_load_weights(self):
        """The real hook walks attention, PLE and MTP; the fixture has none of those.

        Expert placement is what these tests compare, and it is complete before
        this hook runs, so standing in for the hook keeps the comparison honest.
        """
        return None

    # load_weights, and the tables it routes with, come from the real model class,
    # so the comparison in place_stock is the shipped stream and not a paraphrase.


# The bulk path routes keys through the model's own tables, so the stand-in has
# to carry the real ones rather than a paraphrase of them.
for _name in (
    "load_weights",
    "_load_qwen4_exp_ple_buffer",
    "_bulk_expert_weight_router",
    "_expert_weight_mappings",
    "_stacked_weight_mapping",
    "_normalize_load_weight_name",
    "_is_fused_expert_checkpoint_weight",
):
    setattr(Model, _name, Qwen4ExpForConditionalGeneration.__dict__[_name])


def expert_key(layer, expert, projection, kind):
    # Checkpointed names carry the language_model prefix and placement names do
    # not, so the fixture keeps the prefix: it proves the plan normalizes names
    # the way the stock stream does.
    return (
        f"model.language_model.layers.{layer}.mlp.experts."
        f"{expert}.{projection}.{kind}"
    )


DEFAULT_GEOMETRY = (EXPERTS, HIDDEN, INTERMEDIATE)


def shard_contents(
    layer_ids=(0, 1),
    *,
    shards=2,
    experts=EXPERTS,
    geometry=None,
    projections=PROJECTIONS,
    skip=(),
    gate_input_scale=None,
):
    """Checkpoint contents, spread over shards in a rotated name order.

    ``geometry`` maps a layer id to its own (experts, hidden, intermediate), so a
    plan cannot be built on the assumption that every layer looks alike.
    """
    files = {
        f"model-{index + 1:05d}-of-{shards:05d}.safetensors": {}
        for index in range(shards)
    }
    names = sorted(files)
    position = 0
    geometries = geometry or {}
    for layer_id in layer_ids:
        count, hidden, intermediate = geometries.get(
            layer_id, (experts, HIDDEN, INTERMEDIATE)
        )
        for expert in range(count):
            for projection in projections:
                for kind in KINDS:
                    if (layer_id, expert, projection, kind) in skip:
                        continue
                    if kind in ("weight_scale_2", "input_scale"):
                        value = SCALAR[kind](expert, projection)
                        if (
                            kind == "input_scale"
                            and gate_input_scale is not None
                            and projection == "gate_proj"
                        ):
                            value = gate_input_scale
                        tensor = torch.tensor([value], dtype=torch.float32).view(())
                    else:
                        rows, columns = extents(kind, projection, hidden, intermediate)
                        tensor = matrix(
                            layer_id, expert, projection, kind, rows, columns
                        )
                        if kind == "weight_scale":
                            tensor = tensor.view(torch.float8_e4m3fn)
                    files[names[position % shards]][
                        expert_key(layer_id, expert, projection, kind)
                    ] = tensor
                    position += 1
    return files


def write_checkpoint(folder, contents):
    paths = []
    for name, tensors in sorted(contents.items()):
        path = os.path.join(folder, name)
        safetensors.torch.save_file(
            {key: value.contiguous() for key, value in tensors.items()}, path
        )
        paths.append(path)
    return tuple(paths)


# A real FP8 n-gram row key, matched by the production host-RAM hint.
PLE_ROW_KEY = (
    "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
)


def fp8_rows(rows=4, columns=8, seed=7):
    """A tiny real PLE row tensor, the dtype and shape plan_shard expects."""
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randint(
            -128, 127, (rows * columns,), dtype=torch.int8, generator=generator
        )
        .view(torch.float8_e4m3fn)
        .reshape(rows, columns)
    )


def reverse_shard_header(path):
    """Rewrite a shard so its header enumerates members in reverse.

    Same 8-byte header length, same data payload, same tensors: only the JSON
    member order changes (padded with spaces back to the original length).
    A plan that reads load order out of the header instead of the iterator's
    contract will not notice, and will place different bytes than the stock
    stream does.
    """
    with open(path, "rb") as stream:
        packed = stream.read(8)
        (length,) = struct.unpack("<Q", packed)
        blob = stream.read(length)
        rest = stream.read()
    header = json.loads(blob)
    flipped = json.dumps(
        dict(reversed(list(header.items()))), separators=(",", ":")
    ).encode()
    flipped += b" " * (length - len(flipped))
    assert len(flipped) == length, "the fixture header cannot be padded back"
    with open(path, "wb") as stream:
        stream.write(packed + flipped + rest)


def reverse_pair_in_the_file(path, first, second):
    """Rewrite a shard so ``second``'s bytes precede ``first``'s in the file.

    safetensors lays tensors out in sorted-name order, so a fixture cannot be
    *written* into the shape another converter produces - colliding scalars whose
    physical order disagrees with their names. Header offsets and the payload swap
    together, at the same header length and the same bytes, so the only thing left
    to argue about is which key the reader that serves this shard hands back last.
    """
    with open(path, "rb") as stream:
        packed = stream.read(8)
        (length,) = struct.unpack("<Q", packed)
        header = json.loads(stream.read(length))
        rest = stream.read()
    base = 8 + length
    a, b = header[first], header[second]
    (a_start, a_end), (b_start, b_end) = a["data_offsets"], b["data_offsets"]
    assert a_end - a_start == b_end - b_start, "the fixture pair must be the same size"
    size = a_end - a_start
    header[first]["data_offsets"] = [b_start, b_end]
    header[second]["data_offsets"] = [a_start, a_end]
    payload = bytearray(rest)
    payload[base - base + a_start : base - base + a_end] = rest[b_start:b_end]
    payload[base - base + b_start : base - base + b_end] = rest[a_start:a_end]
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (length - len(blob))
    assert len(blob) == length, "the fixture header cannot be padded back"
    with open(path, "wb") as stream:
        stream.write(packed + blob + bytes(payload))


def offset_order(path):
    """The key order FastSafetensors would hand back for this shard."""
    with open(path, "rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    return sorted(
        header,
        key=lambda name: (header[name]["data_offsets"][0], name),
    )


def stock_stream(files, key_order=None):
    """The ordinary loader's view of the checkpoint.

    ``key_order`` overrides the visit order of one shard - pass
    :func:`offset_order` to see what a reader that enumerates by physical data
    offset delivers, which is how FastSafetensors orders a file.
    """
    """The ordinary loader's view of the checkpoint: every key, in header order."""
    for path in files:
        with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys() if key_order is None else key_order:
                yield name, handle.get_tensor(name)


def place_stock(model, files, key_order=None):
    """Put every key where the real stock stream puts it, and report the names.

    This drives the model's own ``load_weights``, so "matches stock" covers the
    mapping tables, the stacked loop and the order keys arrive in, not just the
    expert weight loader.
    """
    return model.load_weights(stock_stream(files, key_order))


def byte_view(param):
    """The parameter's bytes as a uint8 tensor view.

    Not ``bytes(bytearray(tensor))``: that walks every element through a Python
    int, which on a real 839 MiB destination is minutes and gigabytes. The view
    is free, ``torch.equal`` compares it on its own device, and mismatches are
    reported with bounded arithmetic (see assertBytesEqual).
    """
    return param.detach().contiguous().view(torch.uint8).flatten()


def paint(layers, value=SENTINEL):
    """Sentinel every destination, so an unwritten region stays visible."""
    for layer in layers:
        for name in PARAMETERS:
            getattr(layer, name).data.view(torch.uint8).fill_(value)


@contextmanager
def parallel(tp_size=1, tp_rank=0, moe_dp_size=1, moe_dp_rank=0):
    # The fields get_parallel() answers with, DP included: FusedMoE itself does
    # not hold moe_dp_*, so this mesh is what the planner must read them from.
    mesh = SimpleNamespace(
        tp_size=tp_size,
        tp_rank=tp_rank,
        moe_ep_size=1,
        moe_ep_rank=0,
        moe_dp_size=moe_dp_size,
        moe_dp_rank=moe_dp_rank,
    )
    with mock.patch.object(bulk, "get_parallel", lambda: mesh):
        yield


def run_bulk(model, files, tp_size=1, tp_rank=0, device="cpu", check=0):
    """Plan and place, exactly as the loader does, and return both artifacts."""
    with parallel(tp_size, tp_rank), mock.patch.object(
        bulk.envs.SGLANG_MOE_BULK_LOAD_CHECK, "get", lambda: check
    ):
        plan = bulk.make_bulk_plan(model, files, torch.device(device))
        loader = bulk.BulkLoader(plan, torch.device(device))
        with loader.load():
            pass
    return plan, loader


class BulkAssertions(unittest.TestCase):
    """Byte comparison with torch.equal and a bounded mismatch report.

    ``assertEqual`` on two byte strings of a real destination costs the report,
    and a Python-level diff costs more than the placement it grades: one count,
    one first offset and sixteen bytes is all the failure may materialize.
    """

    @staticmethod
    def _u8(tensor):
        if tensor.dtype == torch.uint8:
            return tensor.flatten().contiguous()
        return tensor.contiguous().view(torch.uint8).flatten()

    def assertBytesEqual(self, want, got, msg):
        want, got = self._u8(want), self._u8(got)
        if want.shape == got.shape and torch.equal(want, got):
            return
        if want.shape != got.shape:
            raise self.failureException(
                f"{msg}: {want.numel()} bytes wanted, {got.numel()} placed"
            )
        neq = want != got
        count = int(neq.sum())
        first = int(neq.to(torch.uint8).flatten().argmax()) if count else 0
        detail = ", ".join(
            f"[{index}]{want[index].item():#04x}/{got[index].item():#04x}"
            for index in range(first, min(first + 16, want.numel()))
            if bool(neq[index])
        )
        raise self.failureException(
            f"{msg}: {count} of {want.numel()} bytes differ, first at {first}: {detail}"
        )

    def assertOnlyValue(self, tensor, value, msg):
        unique = tensor.to(torch.int32).unique().tolist()
        self.assertEqual([value], unique, f"{msg}: expected {value}, saw {unique}")


def dirty_windows(plan, param_view):
    """Keys whose destination window is no longer pure sentinel.

    Bounded: one sum per window, no diff and no index lists.
    """
    dirty = []
    for item in plan.live:
        window = param_view(item.destination.param)[
            item.region.target : item.region.target + item.region.written
        ]
        if int((window != SENTINEL).sum()):
            dirty.append(item.key)
    return dirty


class TestBulkExpertPlacement(BulkAssertions):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.layer_ids = (0, 1)

    def checkpoint(self, layer_ids=None, **kwargs):
        return write_checkpoint(
            self.folder,
            shard_contents(
                tuple(self.layer_ids if layer_ids is None else layer_ids), **kwargs
            ),
        )

    def layers(self, **kwargs):
        return {index: make_layer(**kwargs) for index in self.layer_ids}

    def check_matches_stock(self, files=None, layer_ids=None, **settings):
        """Same rank, same checkpoint: bulk must land where stock landed."""
        self.layer_ids = tuple(layer_ids or (0, 1))
        files = files or self.checkpoint()
        stock = self.layers(**settings)
        paint(stock.values())
        place_stock(Model(stock), files)
        placed = self.layers(**settings)
        paint(placed.values())
        plan, loader = run_bulk(
            Model(placed),
            files,
            settings.get("tp_size", 1),
            settings.get("tp_rank", 0),
        )
        self.assertTrue(plan.live, "the plan must own expert keys")
        self.assertEqual(len(plan.owned), len(plan.tensors), "one claim per key")
        # Read-side volume and destination-side volume are different numbers: the
        # extents cover every source byte the plan needs, the destinations own
        # exactly the windows the stock loader would write.
        self.assertGreaterEqual(loader.placed, plan.read_bytes)
        self.assertEqual(
            plan.written_bytes,
            sum(item.region.written for item in plan.live),
        )
        tp_size, tp_rank = settings.get("tp_size", 1), settings.get("tp_rank", 0)
        for index in self.layer_ids:
            for name in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(stock[index], name)),
                    byte_view(getattr(placed[index], name)),
                    f"layer {index} {name} at MoE TP{tp_size} rank {tp_rank}",
                )
        return plan

    # --- the bulk path has to reproduce the stock loader exactly -------------

    def test_tp1_matches_stock(self):
        self.check_matches_stock(tp_size=1, tp_rank=0)

    def test_tp2_rank0_matches_stock(self):
        self.check_matches_stock(tp_size=2, tp_rank=0)

    def test_tp2_rank1_matches_stock(self):
        self.check_matches_stock(tp_size=2, tp_rank=1)

    def test_ranks_receive_different_slices(self):
        """A per-rank-only comparison could pass on a replicated slice."""
        files = self.checkpoint((0,))
        views = {}
        for rank in (0, 1):
            layers = {0: make_layer(tp_size=2, tp_rank=rank)}
            paint(layers.values())
            run_bulk(Model(layers), files, 2, rank)
            views[rank] = {
                name: byte_view(getattr(layers[0], name))
                for name in (
                    "w13_weight",
                    "w2_weight",
                    "w13_weight_scale",
                    "w2_weight_scale",
                )
            }
        for name, rank0 in views[0].items():
            self.assertFalse(torch.equal(rank0, views[1][name]), name)
            half = rank0.numel() // 2
            self.assertFalse(
                torch.equal(rank0[:half], views[1][name][:half]),
                f"{name}: first half replicated",
            )

    def test_slices_are_the_checkpoint_own_rows_and_columns(self):
        """Without the stock loader as a crutch: the expected bytes, by hand."""
        files = self.checkpoint((0,))
        rows_per_rank = INTERMEDIATE // 2  # gate/up rows per rank
        packed_per_rank = rows_per_rank // 2  # down_proj columns, two fp4 per byte
        for rank in (0, 1):
            layer = make_layer(tp_size=2, tp_rank=rank)
            paint([layer])
            run_bulk(Model({0: layer}), files, 2, rank)
            for expert in range(EXPERTS):
                # gate occupies the low half of w13 and up the high half: the
                # ordering a wrong start would silently invert.
                for projection, half in (("gate_proj", 0), ("up_proj", 1)):
                    rows, columns = extents("weight", projection)
                    source = matrix(0, expert, projection, "weight", rows, columns)
                    want = source[rank * rows_per_rank : (rank + 1) * rows_per_rank, :]
                    window = layer.w13_weight.data[expert]
                    got = window[half * rows_per_rank : (half + 1) * rows_per_rank, :]
                    self.assertBytesEqual(
                        want,
                        got,
                        f"{projection} rows of expert {expert} at rank {rank}",
                    )
                # down_proj shards columns, so its slice is strided in the
                # checkpoint and plain in the destination.
                rows, columns = extents("weight", "down_proj")
                source = matrix(0, expert, "down_proj", "weight", rows, columns)
                want = source[:, rank * packed_per_rank : (rank + 1) * packed_per_rank]
                got = layer.w2_weight.data[expert]
                self.assertBytesEqual(
                    want,
                    got,
                    f"down columns of expert {expert} at rank {rank}",
                )
                # Each destination holds exactly this rank's window, so the
                # widths have to match: no slack for a slice that read the wrong
                # half and no room for a replication of the other rank's bytes.
                self.assertEqual((HIDDEN, packed_per_rank), tuple(got.shape))

    def test_block_scale_slices_follow_their_weights(self):
        files = self.checkpoint((0,))
        rows_per_rank = INTERMEDIATE // 2
        for rank in (0, 1):
            layer = make_layer(tp_size=2, tp_rank=rank)
            paint([layer])
            run_bulk(Model({0: layer}), files, 2, rank)
            for expert in range(EXPERTS):
                for projection, half in (("gate_proj", 0), ("up_proj", 1)):
                    rows, columns = extents("weight_scale", projection)
                    source = matrix(
                        0, expert, projection, "weight_scale", rows, columns
                    )
                    want = source[rank * rows_per_rank : (rank + 1) * rows_per_rank, :]
                    got = layer.w13_weight_scale.data.view(torch.uint8)[expert]
                    self.assertBytesEqual(
                        want,
                        got[half * rows_per_rank : (half + 1) * rows_per_rank, :],
                        f"{projection} scales of expert {expert} at rank {rank}",
                    )
                rows, columns = extents("weight_scale", "down_proj")
                source = matrix(0, expert, "down_proj", "weight_scale", rows, columns)
                scales_per_rank = columns // 2
                want = source[:, rank * scales_per_rank : (rank + 1) * scales_per_rank]
                got = layer.w2_weight_scale.data.view(torch.uint8)[expert]
                self.assertBytesEqual(
                    want,
                    got[:, :scales_per_rank],
                    f"down scales of expert {expert} at rank {rank}",
                )

    def test_gate_up_order_and_padded_variants_match_stock(self):
        """TRT-LLM's swap, cutlass's up-first order, and a padded destination."""
        files = self.checkpoint((0,))
        for trtllm, cutlass, padded in (
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (False, False, True),
            (True, False, True),
            (False, True, True),
        ):
            for rank in (0, 1):
                with self.subTest(
                    trtllm=trtllm, cutlass=cutlass, padded=padded, rank=rank
                ):
                    self.check_matches_stock(
                        files,
                        (0,),
                        tp_size=2,
                        tp_rank=rank,
                        trtllm=trtllm,
                        cutlass=cutlass,
                        padded=padded or trtllm,
                    )

    def test_padded_tail_is_reset_like_stock(self):
        """The destination half can be wider than the checkpoint's slice."""
        files = self.checkpoint((0,))
        padded = INTERMEDIATE // 4 + 32  # per-partition width, plus a tail
        for rank in (0, 1):
            with self.subTest(rank=rank):
                settings = dict(
                    tp_size=2, tp_rank=rank, padded=True, intermediate=padded
                )
                stock = {0: make_layer(**settings)}
                paint(stock.values())
                place_stock(Model(stock), files)
                other = {0: make_layer(**settings)}
                paint(other.values())
                run_bulk(Model(other), files, 2, rank)
                for name in (
                    "w13_weight",
                    "w2_weight",
                    "w13_weight_scale",
                    "w2_weight_scale",
                ):
                    self.assertBytesEqual(
                        byte_view(getattr(stock[0], name)),
                        byte_view(getattr(other[0], name)),
                        f"padded {name} at rank {rank}",
                    )
                # What narrow_padded_param_and_loaded_weight leaves over: the
                # buffer's shard size minus the checkpoint rows past its window.
                # Each destination has its own shard size, and the stock reset
                # covers everything past the window that made it into the buffer.
                tail = padded - min(padded, INTERMEDIATE - padded * rank)
                if tail:
                    rows = other[0].w13_weight.data.view(
                        EXPERTS, 2, padded, HIDDEN // 2
                    )[:, 0, -tail:]
                    self.assertOnlyValue(rows, 0, f"padded gate tail at rank {rank}")
                down_scale_width = (INTERMEDIATE // GROUP) // 2
                if down_scale_width < padded // GROUP:
                    # The window is wholly past the checkpoint's columns: the
                    # padded path zeroes the whole destination row, even at a
                    # rank that reads nothing but the reset.
                    self.assertOnlyValue(
                        other[0].w2_weight,
                        0,
                        f"down destination past the checkpoint at rank {rank}",
                    )

    def test_a_narrower_unpadded_w2_slice_declines_bulk(self):
        """A w2 slice narrower than an unpadded destination keeps the ordinary path.

        ``_load_w2`` with no padding copies into ``narrow(shard_dim, 0, width)``
        of every row: the destination keeps its full row stride and the columns
        past this rank's slice are left exactly as they were. A bulk region
        sized to the payload would stride the next row into that gap and pack
        the weights, so the planner declines the geometry - weight and block
        scale alike - before a byte is written, and the padded form of the same
        gap (the one case whose tail the plan resets) stays on the bulk path.
        """
        files = self.checkpoint((0,))
        wider = INTERMEDIATE // 2 + 16  # per-partition width past the checkpoint
        for rank in (0, 1):
            with self.subTest(rank=rank):
                layer = make_layer(tp_size=2, tp_rank=rank, intermediate=wider)
                paint([layer])
                with self.assertRaises(bulk.BulkRefused) as refused, parallel(2, rank):
                    bulk.make_bulk_plan(Model({0: layer}), files, torch.device("cpu"))
                self.assertIn("w2_weight", str(refused.exception))
                self.assertIn("narrower", str(refused.exception))
                for name in ("w2_weight", "w2_weight_scale"):
                    self.assertOnlyValue(
                        getattr(layer, name).data.view(torch.uint8),
                        SENTINEL,
                        f"the refused plan wrote rank {rank}'s {name}",
                    )
        # The padded form of the same narrower slice is the supported geometry.
        self.check_matches_stock(
            files, (0,), tp_size=2, tp_rank=0, padded=True, intermediate=wider
        )

    def test_rotated_filenames_and_shard_spread(self):
        """No filename, shard-count or key-order assumption may leak in."""
        results = []
        for shards, rotate in ((2, 0), (3, 7), (5, 1), (1, 0)):
            contents = shard_contents(self.layer_ids, shards=shards)
            if rotate:  # rename so lexicographic order is neither write nor key order
                contents = {
                    f"part-{(index + rotate) % 97:05d}.safetensors": tensors
                    for index, tensors in enumerate(contents.values())
                }
            files = write_checkpoint(self.folder, contents)
            layers = self.layers()
            paint(layers.values())
            run_bulk(Model(layers), files, 1, 0)
            results.append(
                {
                    (index, name): byte_view(getattr(layers[index], name))
                    for index in self.layer_ids
                    for name in PARAMETERS
                }
            )
        for index in range(1, len(results)):
            for key, first in results[0].items():
                self.assertBytesEqual(
                    first,
                    results[index][key],
                    f"shard layout {index} at {key}",
                )

    def test_layers_do_not_have_to_look_alike(self):
        """Shapes come from the header and the destination, not from a constant.

        Layer 0 and layer 1 differ in expert count, hidden size and intermediate
        width, and the checkpoint interleaves their keys across shards.
        """
        geometry = {0: (3, 64, 96), 1: (2, 64, 160)}
        files = write_checkpoint(
            self.folder, shard_contents((0, 1), geometry=geometry, shards=3)
        )
        stock = {
            0: make_layer(experts=3, hidden=64, intermediate=96),
            1: make_layer(experts=2, hidden=64, intermediate=160),
        }
        paint(stock.values())
        place_stock(Model(stock), files)
        placed = {
            0: make_layer(experts=3, hidden=64, intermediate=96),
            1: make_layer(experts=2, hidden=64, intermediate=160),
        }
        paint(placed.values())
        plan, loader = run_bulk(Model(placed), files, 1, 0)
        self.assertGreaterEqual(loader.placed, plan.read_bytes)
        # Each layer kept its own geometry, and the two experts of layer 1 are not
        # the three experts of layer 0 shifted around.
        layer_one = [
            item
            for item in plan.live
            if ".layers.1." in item.key and item.kind == "weight"
        ]
        self.assertEqual(2 * 3, len(layer_one), "two experts, three projections")
        self.assertEqual({item.expert_id for item in layer_one}, {0, 1})
        self.assertEqual(
            {item.destination.param.shape[0] for item in layer_one},
            {2},
            "layer 1 keeps its own expert count",
        )
        for index in (0, 1):
            for name in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(stock[index], name)),
                    byte_view(getattr(placed[index], name)),
                    f"layer {index} {name} with a heterogeneous checkpoint",
                )

    def test_mixed_bulk_and_ordinary_stream(self):
        """Non-expert keys stay in the ordinary stream; owned keys do not."""
        contents = shard_contents((0,))
        dense = {
            "model.language_model.layers.0.attn.q_proj.weight": torch.ones(
                3, dtype=torch.float32
            ),
            # A dense MLP shares key prefixes with the expert stream, and MTP
            # keys name experts too: neither belongs to this plan.
            "model.language_model.layers.0.mlp.gate_up_proj.weight": torch.zeros(
                3, dtype=torch.float32
            ),
            # A layer outside this rank's range keeps the stock skip: the plan
            # leaves the key to the ordinary stream, which drops it, exactly as
            # load_weights does. A shared expert behind its own FusedMoE would
            # land here too: another module's experts are not this plan's.
            "model.language_model.layers.9.mlp.experts.0.gate_proj.weight": torch.zeros(
                3, dtype=torch.float32
            ),
            "lm_head.weight": torch.ones(2, dtype=torch.float32),
            "model.language_model.layers.3.mtp.0.experts.0.gate_proj.weight": torch.ones(
                2, 2, dtype=torch.uint8
            ),
        }
        first = sorted(contents)[0]
        for name, tensor in dense.items():
            contents[first][name] = tensor
        # A stale index entry is what stock tolerates, so the plan must not be
        # built from the index: it is built from the header, which has no such entry.
        files = write_checkpoint(self.folder, contents)
        layers = {0: make_layer()}
        plan, _ = run_bulk(Model(layers), files, 1, 0)
        expert_keys = {
            key for tensors in shard_contents((0,)).values() for key in tensors
        }
        self.assertEqual(expert_keys, set(plan.owned))
        kept = sorted(set().union(*plan.keys_by_file.values()))
        self.assertEqual(sorted(set(dense)), kept)
        yielded = [
            name
            for path in files
            for name, _ in safetensors_weights_iterator(
                [path], keys_by_file=plan.keys_by_file
            )
        ]
        self.assertEqual(kept, sorted(yielded))
        self.assertFalse(set(yielded) & plan.owned)
        # The stock stream itself is what the filtered one replaces: feeding it the
        # whole checkpoint places the dense keys, and feeding it the plan's residue
        # places the same ones and nothing else.
        whole = {0: make_layer()}
        place_stock(Model(whole), files)
        self.assertBytesEqual(
            byte_view(whole[0].w13_weight),
            byte_view(layers[0].w13_weight),
            "mixed stream left the expert bytes to the plan",
        )

    def test_fully_owned_shard_is_never_opened(self):
        contents = shard_contents((0,), shards=2)
        first, second = sorted(contents)
        contents[first].update(contents[second])  # every expert key in one file
        contents[first]["ordinary.weight"] = torch.ones(2, dtype=torch.float32)
        contents[second] = {}
        files = write_checkpoint(self.folder, contents)
        plan, _ = run_bulk(Model({0: make_layer()}), files, 1, 0)
        self.assertEqual([], plan.keys_by_file[files[1]])

        opened = []
        real_safe_open = safetensors.safe_open

        def spy(path, *args, **kwargs):
            opened.append(str(path))
            return real_safe_open(path, *args, **kwargs)

        with mock.patch.object(safetensors, "safe_open", spy):
            list(
                safetensors_weights_iterator(
                    list(files), keys_by_file=plan.keys_by_file
                )
            )
        self.assertEqual([files[0]], opened)

    def test_disable_mmap_reads_whole_shards_and_filters_on_yield(self):
        """The no-mmap routing policy: a filtered buffer cannot seek, so the
        iterator reads the shard whole and only skips on yield. The front door
        refuses this pairing (double traffic), but if the streams ever meet the
        behavior has to be "right", not partial."""
        contents = shard_contents((0,), shards=1)
        contents[sorted(contents)[0]]["ordinary.weight"] = torch.ones(
            2, dtype=torch.float32
        )
        files = write_checkpoint(self.folder, contents)
        plan, _ = run_bulk(Model({0: make_layer()}), files, 1, 0)
        names = [
            name for _, name, _ in [("", n, None) for n in plan.keys_by_file[files[0]]]
        ]
        self.assertTrue(names, "the residue must carry the dense key")
        yielded = [
            name
            for name, _ in safetensors_weights_iterator(
                list(files), disable_mmap=True, keys_by_file=plan.keys_by_file
            )
        ]
        self.assertEqual(names, yielded)
        self.assertFalse(set(yielded) & plan.owned)

    def test_scalar_scales_are_indexed_and_replicated(self):
        files = self.checkpoint((0,))
        layer = make_layer(tp_size=2, tp_rank=1)
        paint([layer])
        run_bulk(Model({0: layer}), files, 2, 1)
        for expert in range(EXPERTS):
            # weight_scale_2 keeps gate and up apart; input_scale is broadcast
            # across the row because that is what _load_single_value does.
            self.assertEqual(
                [
                    SCALAR["weight_scale_2"](expert, "gate_proj"),
                    SCALAR["weight_scale_2"](expert, "up_proj"),
                ],
                layer.w13_weight_scale_2.data[expert].tolist(),
                f"gate/up weight scales of expert {expert}",
            )
            self.assertEqual(
                [SCALAR["input_scale"](expert, "gate_proj")] * 2,
                layer.w13_input_scale.data[expert].tolist(),
                f"input scales of expert {expert}",
            )
            self.assertEqual(
                SCALAR["input_scale"](expert, "down_proj"),
                layer.w2_input_scale.data[expert].item(),
            )

    def test_gate_up_order_moves_the_slots_too(self):
        """Scalar slots follow the shard id and the TRT-LLM swap, nothing else.

        ``load_up_proj_weight_first`` reorders the matrix halves but the stock
        ``_load_per_tensor_weight_scale`` never looks at it, so the slots stay
        gate-first: the bulk path has to copy that quirk, not improve on it.
        """
        files = self.checkpoint((0,))
        for trtllm, cutlass in ((False, False), (True, False), (False, True)):
            with self.subTest(trtllm=trtllm, cutlass=cutlass):
                layer = make_layer(tp_size=1, trtllm=trtllm, cutlass=cutlass)
                paint([layer])
                run_bulk(Model({0: layer}), files, 1, 0)
                order = ("up_proj", "gate_proj") if trtllm else ("gate_proj", "up_proj")
                for expert in range(EXPERTS):
                    self.assertEqual(
                        [SCALAR["weight_scale_2"](expert, name) for name in order],
                        layer.w13_weight_scale_2.data[expert].tolist(),
                        f"slots {order} for expert {expert}",
                    )

    def test_missing_key_is_left_alone_like_stock(self):
        files = write_checkpoint(
            self.folder,
            shard_contents((0,), skip={(0, 1, "up_proj", "weight")}),
        )
        self.check_matches_stock(files, (0,), tp_size=1, tp_rank=0)
        # And the region it would have written stays at the sentinel.
        layers = {0: make_layer()}
        paint(layers.values())
        run_bulk(Model(layers), files, 1, 0)
        up_half = layers[0].w13_weight.data.view(EXPERTS, 2, INTERMEDIATE, HIDDEN // 2)
        self.assertOnlyValue(up_half[1, 1], SENTINEL, "the missing key's half")

    def test_duplicate_input_scale_leaves_the_later_key_winning(self):
        """Gate and up may carry different input scales; stock keeps the last.

        ``_load_single_value`` assigns the whole row per key, so the checkpoint
        order decides the value. The plan cannot write both, and must not guess:
        it demotes the earlier duplicate and ships the later one, which is the
        byte-for-byte stock answer.
        """
        files = write_checkpoint(
            self.folder, shard_contents((0,), gate_input_scale=9.5)
        )
        self.check_matches_stock(files, (0,), tp_size=1, tp_rank=0)
        layers = {0: make_layer()}
        paint(layers.values())
        plan, _ = run_bulk(Model(layers), files, 1, 0)
        # Which half of each colliding pair is the earlier one is stream order
        # (sorted keys), not a guess: read it back from the shards, in order.
        rank = {}
        for shard_index, path in enumerate(files):
            with safetensors.safe_open(path, framework="pt") as handle:
                for position, name in enumerate(handle.keys()):
                    rank[name] = (shard_index, position)
        expected = [
            min(
                (
                    expert_key(0, expert, p, "input_scale")
                    for p in ("gate_proj", "up_proj")
                ),
                key=lambda name: rank[name],
            )
            for expert in range(EXPERTS)
        ]
        dropped = sorted(item.key for item in plan.tensors if not item.live)
        self.assertEqual(
            sorted(expected),
            dropped,
            "only the earlier key of each colliding pair is dropped",
        )
        self.assertEqual(len(plan.live), len(plan.tensors) - len(dropped))

    def test_header_member_order_is_not_the_visit_order(self):
        """Stock visits a shard by sorted key, never by header serialization.

        safe_open sorts keys() and a whole-file load sorts its result, so a
        checkpoint whose JSON happens to enumerate gate_proj after up_proj
        still lands the up_proj input scale last - and only a plan built on
        the same visit order can deduplicate the colliding row to the same
        bytes. This drives the real production iterators, not a paraphrase:
        the buffered multi-thread loader with one worker and the single-
        thread mmap loader, both against the reversed-header shard.
        """
        from sglang.srt.model_loader.weight_utils import (
            buffered_multi_thread_safetensors_weights_iterator,
        )

        files = write_checkpoint(
            self.folder,
            shard_contents((0,), shards=1, gate_input_scale=13.0),
        )
        reverse_shard_header(files[0])
        with safetensors.safe_open(files[0], framework="pt") as handle:
            names = list(handle.keys())
        self.assertEqual(sorted(names), names, "safe_open visits sorted")
        references = []
        for iterator in (
            lambda: buffered_multi_thread_safetensors_weights_iterator(
                list(files), max_workers=1
            ),
            lambda: safetensors_weights_iterator(list(files)),
        ):
            stock = {0: make_layer()}
            paint([stock[0]])
            Model(stock).load_weights(iterator())
            references.append(stock[0])
        self.assertBytesEqual(
            byte_view(references[0].w13_input_scale),
            byte_view(references[1].w13_input_scale),
            "the two stock iterators disagree with each other",
        )
        placed = {0: make_layer()}
        paint([placed[0]])
        plan, _ = run_bulk(Model(placed), files, 1, 0)
        for reference in references:
            for name in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(reference, name)),
                    byte_view(getattr(placed[0], name)),
                    f"{name} against a reversed-header shard",
                )
        # Named out loud, the exact byte the review caught: gate carries 13.0,
        # up carries the fixture's scalar, and sorted visit order lets up win -
        # the bulk plan must demote gate, not the other way around.
        self.assertEqual(
            [[2.0 + expert / 16] * 2 for expert in range(EXPERTS)],
            placed[0].w13_input_scale.data.tolist(),
            "up_proj input scale wins by sorted visit order",
        )
        dropped = sorted(item.key for item in plan.tensors if not item.live)
        self.assertEqual(
            sorted(
                expert_key(0, expert, "gate_proj", "input_scale")
                for expert in range(EXPERTS)
            ),
            dropped,
        )

    def test_moved_checkpoint_is_refused_at_the_reader(self):
        files = self.checkpoint((0,))
        layers = {0: make_layer()}
        model = Model(layers)
        with parallel(1, 0):
            plan = bulk.make_bulk_plan(model, files, torch.device("cpu"))
            loader = bulk.BulkLoader(plan, torch.device("cpu"))
            os.utime(files[0], (0, 0))
            with self.assertRaises(RuntimeError) as caught:
                with loader.load():
                    pass
        message = str(caught.exception)
        self.assertIn("MoE bulk load failed", message)
        self.assertIn("changed after planning", message)
        self.assertIn("refused", loader.error)

    # --- refusals must happen before anything is written --------------------

    def test_unsupported_cases_refuse_without_writing(self):
        files = self.checkpoint((0,))
        nvfp4 = "expert quantization is not serialized ModelOpt NVFP4"
        cases = {
            "expert parallelism must be one": (dict(ep_size=2, ep_rank=1), None),
            "expert data parallelism must be one": (dict(dp_size=2), None),
            "only MoE TP1 and TP2 can be placed in bulk": (dict(tp_size=4), None),
            nvfp4: (dict(), QuantConfig("fp8")),
            nvfp4 + " serialized": (dict(), QuantConfig(serialized=False)),
            nvfp4
            + " method": (
                dict(quant=QuantConfig("fp8")),
                None,
            ),
            "expert loader may transpose checkpoint tensors": (
                dict(triton_kernels=True),
                None,
            ),
            "expert storage is not identity mapped": (dict(shared=True), None),
            "expert locations are not identity mapped": (dict(), "eplb"),
        }
        for reason, (settings, model_quant) in cases.items():
            with self.subTest(reason=reason):
                dp = settings.pop("dp_size", 1)
                if model_quant == "eplb":
                    settings, model_quant = dict(), None
                    remapped = mock.patch.object(
                        bulk,
                        "get_global_expert_location_metadata",
                        lambda: SimpleNamespace(
                            num_logical_experts=EXPERTS + 1,
                            logical_to_all_physical_map_cpu=torch.zeros(
                                1, EXPERTS, EXPERTS, dtype=torch.int64
                            ),
                        ),
                    )
                else:
                    remapped = mock.patch.object(
                        bulk, "get_global_expert_location_metadata", lambda: None
                    )
                tp = settings.get("tp_size", 1)
                layer = make_layer(**settings)
                paint([layer])
                model = Model({0: layer}, quant=model_quant)
                if settings.get("quant") is not None:
                    layer.quant_method.quant_config = settings["quant"]
                with remapped, parallel(tp, 0, moe_dp_size=dp):
                    with self.assertRaises(bulk.BulkRefused) as caught:
                        bulk.make_bulk_plan(model, files, torch.device("cpu"))
                self.assertIn(reason.split(" serial")[0], str(caught.exception))
                self.assertOnlyValue(
                    layer.w13_weight.data.view(torch.uint8),
                    SENTINEL,
                    "a refusal may not write",
                )

    def test_identity_expert_locations_are_accepted(self):
        """EPLB metadata that maps nothing is not a reason to fall back."""
        cpu_map = torch.full((1, EXPERTS, EXPERTS), -1, dtype=torch.int64)
        cpu_map[0, torch.arange(EXPERTS), 0] = torch.arange(EXPERTS)
        files = self.checkpoint((0,))
        layers = {0: make_layer()}
        paint(layers.values())
        with mock.patch.object(
            bulk,
            "get_global_expert_location_metadata",
            lambda: SimpleNamespace(
                num_logical_experts=EXPERTS,
                logical_to_all_physical_map_cpu=cpu_map,
            ),
        ):
            run_bulk(Model(layers), files, 1, 0)
        for name in PARAMETERS:
            view = byte_view(getattr(layers[0], name))
            self.assertGreater(int((view != SENTINEL).sum()), 0, f"{name} untouched")

    def _metadata(self, cpu_map, num_valid=None):
        fields = dict(
            num_logical_experts=cpu_map.shape[1],
            logical_to_all_physical_map_cpu=cpu_map,
        )
        if num_valid is not None:
            fields["logical_to_all_physical_map_num_valid"] = num_valid
        return mock.patch.object(
            bulk,
            "get_global_expert_location_metadata",
            lambda: SimpleNamespace(**fields),
        )

    def test_eplb_identity_is_proved_at_the_real_layer_ids(self):
        """Identity at layer 0 and layer 7 means identity at both, not one."""
        self.layer_ids = (0, 7)
        files = self.checkpoint()
        layers = {i: make_layer(layer_id=i) for i in self.layer_ids}
        paint(layers.values())
        cpu_map = torch.full((8, EXPERTS, 2), -1, dtype=torch.int64)
        for layer_id in self.layer_ids:
            cpu_map[layer_id, torch.arange(EXPERTS), 0] = torch.arange(EXPERTS)
        num_valid = torch.ones(8, EXPERTS, dtype=torch.int64)
        with self._metadata(cpu_map, num_valid):
            plan, _ = run_bulk(Model(layers), files, 1, 0)
        self.assertEqual(2, plan.modules)
        self.assertTrue(plan.live)

    def test_remapped_later_layer_refuses(self):
        """A layer-0 identity does not excuse a remapped layer 1.

        The stock loader asks ``logical_to_all_physical(self.layer_id,
        expert_id)`` per layer; the review's map
        ``[[[0,-1],[1,-1]],[[1,-1],[0,-1]]]`` is exactly this trap, and the
        plan must refuse before writing rather than place one layer's experts
        where another layer's copy would have put them.
        """
        files = self.checkpoint()
        layers = {i: make_layer(layer_id=i) for i in self.layer_ids}
        paint(layers.values())
        cpu_map = torch.full((2, EXPERTS, 2), -1, dtype=torch.int64)
        cpu_map[0, torch.arange(EXPERTS), 0] = torch.arange(EXPERTS)
        cpu_map[1, torch.arange(EXPERTS), 0] = (torch.arange(EXPERTS) + 1) % EXPERTS
        with self._metadata(cpu_map), parallel(1, 0):
            with self.assertRaises(bulk.BulkRefused) as caught:
                bulk.make_bulk_plan(Model(layers), files, torch.device("cpu"))
        self.assertIn("expert locations are not identity mapped", str(caught.exception))
        for layer in layers.values():
            self.assertOnlyValue(
                layer.w13_weight.data.view(torch.uint8),
                SENTINEL,
                "a refusal may not write",
            )

    def test_ambiguous_expert_locations_refuse(self):
        """One logical expert with two physical homes is not identity either."""
        files = self.checkpoint((0,))
        layers = {0: make_layer()}
        paint(layers.values())
        cpu_map = torch.full((1, EXPERTS, 2), -1, dtype=torch.int64)
        cpu_map[0, torch.arange(EXPERTS), 0] = torch.arange(EXPERTS)
        cpu_map[0, 0, 1] = EXPERTS  # a replica of expert 0 elsewhere
        num_valid = (cpu_map >= 0).sum(-1)  # the authoritative count agrees
        with self._metadata(cpu_map, num_valid), parallel(1, 0):
            with self.assertRaises(bulk.BulkRefused) as caught:
                bulk.make_bulk_plan(Model(layers), files, torch.device("cpu"))
        self.assertIn("expert locations are not identity mapped", str(caught.exception))
        self.assertOnlyValue(
            layers[0].w13_weight.data.view(torch.uint8),
            SENTINEL,
            "a refusal may not write",
        )

    def test_fused_checkpoint_keys_refuse(self):
        contents = shard_contents((0,))
        for tensors in contents.values():
            tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"] = (
                torch.zeros(2, 2, 4, dtype=torch.uint8)
            )
        files = write_checkpoint(self.folder, contents)
        with parallel(1, 0):
            with self.assertRaises(bulk.BulkRefused) as caught:
                bulk.make_bulk_plan(
                    Model({0: make_layer()}), files, torch.device("cpu")
                )
        self.assertIn("stacks expert tensors", str(caught.exception))

    def test_model_without_expert_routing_refuses(self):
        """The 27B FP8 / DFlash2 profile is out of scope, and says so."""
        files = self.checkpoint((0,))
        unquantized = torch.nn.Module()
        no_count = Model({0: make_layer()})
        no_count.config.num_experts = None
        for model, reason in (
            (unquantized, "does not route its expert weights"),
            (no_count, "model declares no expert count"),
        ):
            with self.subTest(reason=reason):
                with parallel(1, 0):
                    with self.assertRaises(bulk.BulkRefused) as caught:
                        bulk.make_bulk_plan(model, files, torch.device("cpu"))
                self.assertIn(reason, str(caught.exception))

    def test_reader_settings_are_validated(self):
        files = self.checkpoint((0,))
        settings = mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD_BLOCK_MB, "get", lambda: 0
        )
        with parallel(1, 0), settings:
            with self.assertRaises(bulk.BulkRefused) as caught:
                bulk.make_bulk_plan(
                    Model({0: make_layer()}), files, torch.device("cpu")
                )
        self.assertIn("invalid bulk reader settings", str(caught.exception))

    def test_tensor_wider_than_a_block_is_split_not_refused(self):
        """A weight bigger than one block is many aligned reads of one region.

        The extents cut on row boundaries, so every descriptor still describes
        whole rows, and the placement is byte-identical anyway.
        """
        # experts, hidden, intermediate: a 16 MiB matrix, over the 1 MiB block
        files = write_checkpoint(
            self.folder, shard_contents((0,), geometry={0: (2, 4096, 8192)})
        )
        layer = make_layer(experts=2, hidden=4096, intermediate=8192)
        paint([layer])
        stock = make_layer(experts=2, hidden=4096, intermediate=8192)
        paint([stock])
        place_stock(Model({0: stock}), files)
        with parallel(1, 0), mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD_BLOCK_MB, "get", lambda: 1
        ):
            plan = bulk.make_bulk_plan(
                Model({0: layer}, experts=2), files, torch.device("cpu")
            )
            loader = bulk.BulkLoader(plan, torch.device("cpu"))
            with loader.load():
                pass
        self.assertGreater(
            len(plan.extents), plan.tensors_placed // 12, "the matrices split apart"
        )
        for extent in plan.extents:
            self.assertLessEqual(extent.physical, (1 << 20) + 2 * bulk.ALIGNMENT)
        for name in PARAMETERS:
            self.assertBytesEqual(
                byte_view(getattr(stock, name)),
                byte_view(getattr(layer, name)),
                f"oversized {name} split across blocks",
            )

    def test_rows_wider_than_a_block_refuse(self):
        """One checkpoint row must fit in one staging slot to be scattered."""
        files = self.checkpoint((0,))
        layer = make_layer()
        paint([layer])
        with parallel(1, 0), mock.patch.object(bulk, "MIB", 1), mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD_BLOCK_MB, "get", lambda: 24
        ):
            with self.assertRaises(bulk.BulkRefused) as caught:
                bulk.make_bulk_plan(Model({0: layer}), files, torch.device("cpu"))
        self.assertIn("wider than one block", str(caught.exception))
        self.assertOnlyValue(
            layer.w13_weight.data.view(torch.uint8),
            SENTINEL,
            "a refusal may not write",
        )

    def test_failure_after_partial_placement_is_loud(self):
        files = self.checkpoint(shards=4)
        layers = self.layers()
        paint(layers.values())
        model = Model(layers)
        real_preadv = os.preadv
        calls = []

        def flaky(handle, buffers, offset):
            calls.append(offset)
            # Fail exactly once, once a few extents are already in flight: the
            # abort must be loud, and everything that did read must still have
            # been placed before the raise, not left to the page of luck.
            if len(calls) == max(2, len(plan.extents) // 2) and len(calls) < len(
                plan.extents
            ):
                raise OSError(5, "simulated device reset")
            return real_preadv(handle, buffers, offset)

        with parallel(1, 0):
            plan = bulk.make_bulk_plan(model, files, torch.device("cpu"))
            loader = bulk.BulkLoader(plan, torch.device("cpu"))
            with mock.patch.object(bulk.os, "preadv", flaky):
                with self.assertRaises(RuntimeError) as caught:
                    with loader.load():
                        pass
        self.assertIn("MoE bulk load failed", str(caught.exception))
        self.assertIn("OSError", loader.error)
        self.assertLess(loader.placed, plan.read_bytes)
        self.assertGreater(loader.placed, 0, "completed extents must still be placed")

    def test_scatter_launches_are_counted_not_booleaned(self):
        """The manager must report the launches the scatter performed.

        On CPU the host scatter answers 0; on CUDA the Triton path answers one
        launch per destination group. A reviewer reading ``loader.launches``
        has to see that second number when the kernel ran, and the slot has to
        be recycled by event presence either way, not by the truthiness of a
        count.
        """
        files = self.checkpoint()
        layers = self.layers()
        paint(layers.values())
        real_scatter = bulk._Slot.scatter

        def counting(self, extent, views, parameters):
            real_scatter(self, extent, views, parameters)
            self.event = SimpleNamespace(query=lambda: True, synchronize=lambda: None)
            return len(extent.groups)

        with parallel(1, 0):
            plan = bulk.make_bulk_plan(Model(layers), files, torch.device("cpu"))
            loader = bulk.BulkLoader(plan, torch.device("cpu"))
            with mock.patch.object(bulk._Slot, "scatter", counting):
                with loader.load():
                    pass
        self.assertEqual(loader.launches, sum(len(e.groups) for e in plan.extents))
        self.assertEqual(loader.transfers, len(plan.extents))
        # The bytes still landed: counting is not a substitute for placing.
        for index in self.layer_ids:
            for name in PARAMETERS:
                view = byte_view(getattr(layers[index], name))
                self.assertGreater(int((view != SENTINEL).sum()), 0, name)
        # The point of raising: some destination is dirty and must not be quietly
        # re-read by the ordinary loader as if nothing had been written.
        dirty = dirty_windows(plan, byte_view)
        self.assertTrue(dirty, "a partial placement should leave evidence")

    def test_short_reads_are_resumed(self):
        """A direct request may deliver less than it was asked for.

        The reader loop keeps going from where the kernel stopped; one extent is
        not one syscall, it is one *completed* extent.
        """
        files = self.checkpoint()
        layers = self.layers()
        paint(layers.values())
        stock = self.layers()
        paint(stock.values())
        place_stock(Model(stock), files)
        real_preadv = os.preadv

        def stingy(handle, buffers, offset):
            capped = [memoryview(buffer[:4096]) for buffer in buffers]
            return real_preadv(handle, capped, offset)

        with parallel(1, 0):
            plan = bulk.make_bulk_plan(Model(layers), files, torch.device("cpu"))
            loader = bulk.BulkLoader(plan, torch.device("cpu"))
            with mock.patch.object(bulk.os, "preadv", stingy):
                with loader.load():
                    pass
        # One request per 4 KiB of every extent, not one request per extent.
        self.assertGreater(loader.requests, len(plan.extents))
        for index in self.layer_ids:
            for name in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(stock[index], name)),
                    byte_view(getattr(layers[index], name)),
                    f"{name} after short reads at layer {index}",
                )

    def test_verification_compares_placed_bytes(self):
        files = self.checkpoint()
        layers = self.layers()
        paint(layers.values())
        with self.assertLogs(bulk.logger, level="INFO") as captured:
            plan, loader = run_bulk(Model(layers), files, 1, 0, check=3)
        self.assertEqual(3, loader.verified)
        # A sample means some, not all, and the byte comparison still holds.
        self.assertLess(loader.verified, len(plan.live))
        self.assertGreaterEqual(loader.placed, plan.read_bytes)
        # The report line rides after the checks: it quotes the sample count,
        # so a report logged before verification could not know it.
        self.assertTrue(
            any(
                "re-checked 3 slices" in line and "MoE bulk load:" in line
                for line in captured.output
            ),
            captured.output,
        )

    def test_verification_catches_a_moved_destination(self):
        """The check pass must fail when a placed window stops matching stock."""
        files = self.checkpoint()
        layers = self.layers()
        paint(layers.values())
        plan, loader = run_bulk(Model(layers), files, 2, 1)
        item = plan.live[0]
        view = byte_view(item.destination.param)
        view[item.region.target] = (int(view[item.region.target]) ^ 0xFF) & 0xFF
        with self.assertRaises(RuntimeError) as caught:
            loader._check_one(item)
        self.assertIn(item.key, str(caught.exception))

    def test_refusal_is_reported_once_with_a_reason(self):
        with self.assertLogs(bulk.logger, level="INFO") as captured:
            bulk.log_bulk_refusal("tp4 is not supported")
        self.assertTrue(
            any(
                "MoE bulk load:" in line and "refused: tp4" in line
                for line in captured.output
            ),
            captured.output,
        )

    def test_pattern_is_the_documented_bytes(self):
        """The vectorized fixture is the scalar pattern, not a weaker stand-in."""
        tensor = matrix(1, 2, "up_proj", "weight_scale", 5, 7)
        for row in range(5):
            for column in range(7):
                self.assertEqual(
                    pattern(1, 2, "up_proj", "weight_scale", row, column),
                    int(tensor[row, column]),
                )
        # The pattern has to move with every coordinate a placement can confuse.
        self.assertNotEqual(int(tensor[0, 0]), int(tensor[1, 0]))
        self.assertNotEqual(int(tensor[0, 0]), int(tensor[0, 1]))
        self.assertNotEqual(
            int(tensor[0, 0]), int(matrix(1, 3, "up_proj", "weight_scale", 5, 7)[0, 0])
        )
        self.assertNotEqual(
            int(tensor[0, 0]),
            int(matrix(1, 2, "gate_proj", "weight_scale", 5, 7)[0, 0]),
        )
        self.assertNotEqual(
            int(tensor[0, 0]), int(matrix(1, 2, "up_proj", "weight", 5, 7)[0, 0])
        )

    def test_host_scatter_applies_its_descriptors(self):
        """The Triton kernel and the host scatter have to agree, byte for byte.

        Only one of them runs on a given machine - the kernel on CUDA where
        Triton is available, the host scatter everywhere else - and this box has
        no driver. So the arithmetic the kernel performs is reproduced here from
        its source: destination row ``i`` takes ``row_bytes`` from source row
        ``i`` at ``i * row_stride``, and a zero descriptor resets a padded tail
        with no source at all.
        """
        staging = (
            torch.arange(1, 1 + 4096, dtype=torch.int64).remainder(251).to(torch.uint8)
        )
        # (region, expected destination bytes as (offset, tensor) pairs)
        flat = bulk.Region(64, 128, 128, 128, 1, 16, 128, 128)
        strided = bulk.Region(0, 3 * 24 + 48, 24, 24, 3, 128, 64, 3 * 64)
        broadcast = bulk.Region(8, 8, 8, 0, 4, 512, 8, 4 * 8)
        padded = bulk.Region(
            96, 2 * 32, 32, 32, 2, 768, 56, 2 * 56, reset=(768 + 32, 24, 56, 2)
        )
        whole_reset = bulk.Region(
            0, 0, 40, 40, 0, 1024, 40, 3 * 40, reset=(1024, 40, 40, 3)
        )
        for name, region, rows in (
            ("flat", flat, 1),
            ("strided", strided, 3),
            ("broadcast", broadcast, 4),
            ("padded", padded, 2),
            ("whole reset", whole_reset, 1),
        ):
            with self.subTest(region=name):
                words = []
                for descriptor in region.descriptors(0, rows, 0):
                    words.extend(descriptor)
                view = torch.full((2048,), SENTINEL, dtype=torch.uint8)
                bulk._scatter_host(staging, view, words, 0, len(words) // bulk._WORDS)
                expected = torch.full((2048,), SENTINEL, dtype=torch.uint8)
                if region.read:
                    for row in range(rows):
                        source = region.source + row * region.row_stride
                        target = region.target + row * region.target_stride
                        expected[target : target + region.row_bytes] = staging[
                            source : source + region.row_bytes
                        ]
                if region.reset and region.reset[3]:
                    target, width, stride, count = region.reset
                    for row in range(count):
                        expected[
                            target + stride * row : target + stride * row + width
                        ] = 0
                self.assertBytesEqual(
                    expected,
                    view,
                    f"scatter of a {name} region",
                )
                # What the plan claims it wrote must be what the scatter wrote:
                # the destination window of every descriptor matches.
                self.assertFalse(
                    torch.equal(
                        view[region.target : region.target + region.written],
                        torch.full((region.written,), SENTINEL, dtype=torch.uint8),
                    ),
                    f"{name} wrote nothing inside its window",
                )

    def test_plan_reports_what_it_claims(self):
        files = self.checkpoint()
        plan, loader = run_bulk(Model(self.layers()), files, 2, 1)
        self.assertEqual(len(plan.live), plan.tensors_placed)
        self.assertEqual(plan.modules, len(self.layer_ids))
        self.assertIn("expert tensors", plan.describe())
        self.assertIn("aligned", plan.describe())
        keys = [item.key for item in plan.tensors]
        self.assertEqual(len(keys), len(set(keys)), "one tensor load per key")
        # One extent read covers many keys: the plan is only worth having if it
        # coalesces, so live keys must outnumber extents... unless extents cut
        # wide regions; either way the report says what really happened.
        self.assertGreater(plan.keys_per_read(), 1.0)
        # Every expert key is either owned or left for the ordinary loader.
        all_keys = {
            key
            for tensors in shard_contents(self.layer_ids).values()
            for key in tensors
        }
        left = set().union(*plan.keys_by_file.values())
        self.assertEqual(all_keys, plan.owned | left)
        self.assertFalse(plan.owned & left)
        # The physical read covers the logical payload plus at most a page of
        # rounding on each side of every extent, and the descriptor table rides
        # inside the same transfer.
        logical = sum(extent.logical for extent in plan.extents)
        self.assertLessEqual(
            logical, plan.read_bytes + sum(bulk.ALIGNMENT for _ in plan.live)
        )
        self.assertLessEqual(
            plan.physical_bytes,
            logical + 2 * bulk.ALIGNMENT * len(plan.extents),
        )
        self.assertEqual(loader.placed, logical)
        for extent in plan.extents:
            self.assertEqual(
                len({index for index, _, _, _ in extent.groups}),
                len(extent.groups),
                "one group per destination parameter",
            )
            self.assertTrue(extent.groups, "an extent without a group places nothing")


class TestPlanCache(BulkAssertions):
    """A cached scatter plan has to be the plan the header pass would have made.

    The cache exists to skip the header pass, so every test here is about what
    may not be skipped: the checkpoint's own identity, the destination geometry,
    and the reader settings the extents were sized against.
    """

    layer_ids = (0, 1)

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.cache = tempfile.mkdtemp()
        self.files = write_checkpoint(
            self.folder, shard_contents(self.layer_ids, shards=2)
        )
        patcher = mock.patch.dict(
            os.environ, {"SGLANG_MOE_BULK_PLAN_CACHE_DIR": self.cache}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def layers(self, **settings):
        return {
            index: make_layer(layer_id=index, **settings) for index in self.layer_ids
        }

    def plan(self, model=None, check=0, key_order="sorted", host_hints=(), **settings):
        with parallel(
            settings.pop("tp_size", 1), settings.pop("tp_rank", 0)
        ), mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD_CHECK, "get", lambda: check
        ):
            return bulk.make_bulk_plan(
                model if model is not None else Model(self.layers()),
                self.files,
                torch.device("cpu"),
                key_order=key_order,
                host_ram_hints=host_hints,
            )

    def add_key(self, path, name, tensor):
        """Rewrite one shard to carry one more tensor (a different identity)."""
        with safetensors.safe_open(path, framework="pt") as handle:
            keep = {key: handle.get_tensor(key) for key in handle.keys()}
        keep[name] = tensor
        safetensors.torch.save_file(keep, path)

    def cached(self):
        return sorted(name for name in os.listdir(self.cache) if name.endswith(".bin"))

    def cache_file(self):
        return os.path.join(self.cache, self.cached()[0])

    def corrupt(self, change):
        """Rewrite the cached blob through one function, and give it back."""
        with open(self.cache_file(), "rb") as stream:
            blob = stream.read()
        with open(self.cache_file(), "wb") as stream:
            stream.write(change(blob))
        return blob

    def test_miss_writes_once_and_the_next_boot_reads_it(self):
        fresh = self.plan()
        self.assertEqual(b"HBBULK03", open(self.cache_file(), "rb").read(8))
        self.assertFalse(fresh.cached)
        self.assertEqual(1, len(self.cached()))
        hit = self.plan()
        self.assertTrue(hit.cached)
        # What the reader is built from, and what the ordinary loader is left.
        self.assertEqual(fresh.keys_by_file, hit.keys_by_file)
        self.assertEqual(fresh.extents, hit.extents)
        self.assertEqual(fresh.slot_bytes, hit.slot_bytes)
        self.assertEqual(fresh.threads, hit.threads)
        self.assertEqual(
            (fresh.placed, fresh.modules, fresh.read_bytes, fresh.written_bytes),
            (hit.placed, hit.modules, hit.read_bytes, hit.written_bytes),
        )
        self.assertEqual(fresh.kinds, hit.kinds)
        self.assertIn("cached plan", hit.describe())

    def test_a_hit_places_what_the_header_pass_placed(self):
        fresh = self.plan()
        stock = self.layers()
        paint(stock.values())
        place_stock(Model(stock), self.files)
        placed = self.layers()
        paint(placed.values())
        cached = self.plan(Model(placed))
        self.assertTrue(cached.cached)
        loader = bulk.BulkLoader(cached, torch.device("cpu"))
        with loader.load():
            pass
        self.assertGreaterEqual(loader.placed, fresh.read_bytes)
        for index in self.layer_ids:
            for name in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(stock[index], name)),
                    byte_view(getattr(placed[index], name)),
                    f"layer {index} {name} from the cached plan",
                )

    def test_a_moved_checkpoint_is_not_a_hit(self):
        self.plan()
        os.utime(self.files[0], (0, 0))
        self.assertFalse(self.plan().cached)
        self.assertEqual(2, len(self.cached()))

    def test_a_different_destination_geometry_is_not_a_hit(self):
        self.plan()
        # A padded destination is a different window over the same checkpoint.
        self.assertFalse(self.plan(Model(self.layers(padded=True))).cached)
        # Same key, refused on validation: the plan is rebuilt and replaces the
        # entry that was sized for the geometry this model does not have.
        self.assertEqual(1, len(self.cached()))

    def test_a_different_reader_setting_is_not_a_hit(self):
        self.plan()
        with mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD_BLOCK_MB, "get", lambda: 8
        ):
            self.assertFalse(self.plan().cached)
        self.assertEqual(2, len(self.cached()))

    def test_a_flipped_descriptor_bit_is_a_miss_not_a_wrong_weight(self):
        """The checksum covers the bytes the worker writes through.

        A cached descriptor is a destination address, so one lost bit there is a
        wrong weight rather than a wrong number: the file has to be refused whole.
        """
        fresh = self.plan()
        meta_length = struct.unpack_from("<Q", self.corrupt(lambda blob: blob)[8:16])[0]
        # Past the header (8 + 12) and the metadata: inside the descriptor tables.
        inside = 20 + meta_length + 2
        flipped = self.corrupt(
            lambda blob: blob[:inside]
            + bytes([blob[inside] ^ 0x01])
            + blob[inside + 1 :]
        )
        self.assertEqual(len(flipped), os.path.getsize(self.cache_file()))
        with self.assertLogs(bulk.logger, level="INFO") as logged:
            hit = self.plan()
        self.assertFalse(hit.cached, "a corrupt plan was trusted")
        self.assertEqual(list(fresh.extents), list(hit.extents))
        self.assertTrue(
            any("checksum" in line for line in logged.output), logged.output
        )
        # The trusted writer replaced it, so the next boot is a hit again.
        self.assertTrue(self.plan().cached)

    def test_a_truncated_cache_is_a_miss(self):
        fresh = self.plan()
        blob = self.corrupt(lambda data: data[: len(data) // 2])
        self.assertLess(len(blob) // 2, len(blob))
        hit = self.plan()
        self.assertFalse(hit.cached, "an incomplete plan was trusted")
        self.assertEqual(list(fresh.extents), list(hit.extents))
        self.assertTrue(self.plan().cached)

    def test_an_unreadable_cache_is_a_miss(self):
        self.plan()
        os.chmod(self.cache_file(), 0)
        try:
            with self.assertLogs(bulk.logger, level="INFO") as logged:
                hit = self.plan()
        finally:
            os.chmod(self.cache_file(), 0o600)
        self.assertFalse(hit.cached, "an unreadable plan was trusted")
        self.assertTrue(
            any("unreadable" in line for line in logged.output), logged.output
        )
        self.assertTrue(self.plan().cached)

    def test_a_plan_for_the_other_reader_is_not_a_hit(self):
        self.plan()
        self.assertEqual(1, len(self.cached()))
        # Same checkpoint, same settings, another reader: the order that decides a
        # colliding expert scalar is different, so the entry cannot be reused.
        self.assertFalse(self.plan(key_order="data_offset").cached)
        self.assertEqual(2, len(self.cached()))
        self.assertTrue(self.plan().cached)
        self.assertTrue(self.plan(key_order="data_offset").cached)

    def test_the_check_pass_neither_writes_nor_reads_a_cache(self):
        # The check re-places sampled keys, which needs the per-tensor records a
        # cached plan does not carry, so a qualification run stays on the header
        # pass and leaves no cache behind to be mistaken for one.
        self.assertFalse(self.plan(check=1).cached)
        self.assertEqual([], self.cached())

    def test_a_pre_fix_cached_plan_is_not_a_hit(self):
        """v2 descriptors predate both declines, so the schema boundary stops them.

        A v2 file was written before the mixed host-RAM shard and the narrower
        unpadded w2 slice could refuse a plan, and nothing inside it records
        either: the bumped magic and version reject the whole representation
        before a cached descriptor is trusted, so the guards are not bypassable
        by an old file.
        """
        self.plan()
        self.corrupt(lambda blob: b"HBBULK02" + blob[8:])
        self.assertFalse(self.plan().cached, "a plan from before the guards ran")
        self.assertEqual(1, len(self.cached()), "the rebuilt plan replaced the entry")
        self.assertTrue(self.plan().cached)

    def test_the_host_ram_guard_outranks_a_cache_hit(self):
        """A cached entry cannot certify a classification it was not keyed on.

        Every shard of this fixture holds expert keys, so a hint present in a
        shard's header declines the plan. The hint set is part of the cache
        identity: an entry written without the hints is a miss for a call with
        them, the header pass runs, and its guard refuses - the cached plan for
        the other classification is never trusted, and leaves no entry behind.
        """
        self.add_key(self.files[0], PLE_ROW_KEY, fp8_rows())
        with self.assertRaises(bulk.BulkRefused) as refused:
            self.plan(key_order="data_offset", host_hints=PLE_HOST_RAM_KEY_HINTS)
        self.assertIn("mixes host-RAM keys and expert keys", str(refused.exception))
        self.assertEqual([], self.cached(), "a refused plan leaves no cache")
        self.plan(key_order="data_offset")
        self.assertTrue(self.plan(key_order="data_offset").cached)
        with self.assertRaises(bulk.BulkRefused):
            self.plan(key_order="data_offset", host_hints=PLE_HOST_RAM_KEY_HINTS)
        self.assertEqual(1, len(self.cached()), "the refusal wrote a second entry")

    def test_a_honoured_hit_enumerates_no_shard_headers(self):
        """The hints in the identity are the decline's whole certificate.

        A shard the hint classifies but that holds no expert key is not an
        affected shard, and the cold pass proved that from its header. The hit
        for the same hints and the same shard identities cannot re-check more
        than that certificate says, so it opens no header at all - which is the
        point of the cache.
        """
        extra = os.path.join(self.folder, "model-00003-of-00003.safetensors")
        safetensors.torch.save_file(
            {PLE_ROW_KEY: fp8_rows(), "lm_head.weight": torch.ones(2)}, extra
        )
        self.files = self.files + (extra,)
        self.assertTrue(
            self.plan(key_order="data_offset", host_hints=PLE_HOST_RAM_KEY_HINTS).live,
            "the expert shards stayed on the plan",
        )
        calls, real = [], bulk._header_of

        def spy(path, index, key_order="sorted"):
            calls.append(path)
            return real(path, index, key_order)

        with mock.patch.object(bulk, "_header_of", spy):
            hit = self.plan(key_order="data_offset", host_hints=PLE_HOST_RAM_KEY_HINTS)
        self.assertTrue(hit.cached)
        self.assertEqual([], calls, "a certified hit re-enumerated a header")

    def test_a_narrower_w2_slice_refuses_even_behind_a_hit(self):
        # The equal-width plan is cacheable; the same checkpoint on a layer whose
        # unpadded w2 window is wider than the checkpoint's slice is refused by
        # the geometry re-derivation before the cached extents can be trusted.
        self.plan()
        self.assertTrue(self.plan().cached)
        with self.assertRaises(bulk.BulkRefused) as refused:
            self.plan(Model(self.layers(intermediate=INTERMEDIATE + 16)))
        self.assertIn("w2_weight", str(refused.exception))
        self.assertIn("narrower", str(refused.exception))
        self.assertEqual(1, len(self.cached()), "the refused boot left its entry alone")

    def test_an_unwritable_cache_is_only_a_slow_boot(self):
        # A directory that cannot be made is not a reason to fail a boot.
        blocked = os.path.join(self.folder, "blocked")
        with open(blocked, "w") as stream:
            stream.write("")
        with mock.patch.dict(
            os.environ,
            {"SGLANG_MOE_BULK_PLAN_CACHE_DIR": os.path.join(blocked, "plans")},
        ), self.assertLogs(bulk.logger, level="INFO") as logged:
            plan = self.plan()
        self.assertFalse(plan.cached)
        self.assertTrue(
            any("cache not written" in line for line in logged.output), logged.output
        )


class TestPumpFailures(BulkAssertions):
    """What the default pump does when a read, the consumer, or the stream fails."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.files = write_checkpoint(self.folder, shard_contents((0, 1), shards=2))

    def plan(self):
        with parallel(1, 0), mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD_CHECK, "get", lambda: 0
        ):
            plan = bulk.make_bulk_plan(
                Model({index: make_layer(layer_id=index) for index in (0, 1)}),
                self.files,
                torch.device("cpu"),
            )
        # One slot and one reader: the queue is the thing under test, so the work
        # it holds has to be longer than what can be in flight.
        self.assertGreaterEqual(len(plan.extents), 2, "the pump needs a queue")
        plan.slots, plan.threads = 1, 1
        return plan

    def test_a_failed_read_is_reported_once_and_the_pump_stops(self):
        """EIO on the first extent: raise it, do not walk the rest of the shard."""
        plan = self.plan()
        fills = []

        def boom(self, handle, extent):
            fills.append(extent)
            raise OSError(errno.EIO, "simulated device failure")

        loader = bulk.BulkLoader(plan, torch.device("cpu"))
        started = time.perf_counter()
        with mock.patch.object(bulk._Slot, "fill", boom):
            with self.assertRaises(RuntimeError) as caught:
                with loader.load():
                    pass
        # Before the drain-on-error fix this spun on the unreadable todo list.
        self.assertLess(time.perf_counter() - started, 30, "the default pump spun")
        self.assertIn("errno 5", str(caught.exception))
        self.assertEqual(1, len(fills), "it kept reading after the first failure")
        self.assertEqual(1, loader.transfers)
        self.assertEqual(0, loader.placed)

    def test_a_cancelled_read_is_not_scattered(self):
        """A slot that was never filled holds the previous extent's descriptors.

        The reader is stopped mid-queue and the cancel lands before its turn with
        the next extent, so that extent comes back without a byte having been
        read. Scattering it would copy the descriptors the *previous* extent left
        in the buffer, and call the result a weight.
        """
        plan = self.plan()
        plan.slots = 2
        filled, scattered, gate = [], [], threading.Event()

        def fill(self, handle, extent):
            if len(filled):  # only the first extent is ever read
                raise AssertionError("a cancelled extent was read")
            filled.append(extent)
            gate.wait(10)
            return 1

        def scatter(self, extent, views, parameters):
            scattered.append(extent)
            return 0

        loader = bulk.BulkLoader(plan, torch.device("cpu"))
        with mock.patch.object(bulk._Slot, "fill", fill), mock.patch.object(
            bulk._Slot, "scatter", scatter
        ):
            with self.assertRaises(EOFError):
                with loader.load():
                    # Wait for the one read that is allowed to happen, so the
                    # cancel lands while the next extent is already queued.
                    for _ in range(200):
                        if filled:
                            break
                        time.sleep(0.01)
                    loader.cancel.set()
                    gate.set()  # let the in-flight read finish, after the cancel
                    time.sleep(0.2)  # the queue drains the cancelled extent too
                    raise EOFError("the consumer stopped")
        self.assertEqual(
            1, len(filled), "one read was in flight when the cancel landed"
        )
        self.assertEqual(
            1, len(scattered), "an extent that no reader filled was scattered"
        )
        self.assertTrue(
            all(any(item is seen for seen in filled) for item in scattered),
            "an extent was scattered that no reader had filled",
        )
        self.assertIsNone(loader.error, "the cancelled read broke the pump")
        self.assertEqual(sum(item.logical for item in scattered), loader.placed)

    class BrokenStream:
        def synchronize(self):
            raise RuntimeError("simulated stream failure")

    def test_a_failed_stream_drain_is_the_workers_result(self):
        """A joined worker that says nothing would let postprocess run anyway."""
        plan = self.plan()
        stream = self.BrokenStream()
        loader = bulk.BulkLoader(plan, torch.device("cpu"))
        with mock.patch.object(
            bulk.torch.cuda, "stream", lambda s: nullcontext()
        ), mock.patch.object(bulk.BulkLoader, "_read_and_scatter", _no_work):
            loader._run(stream)
        self.assertEqual("RuntimeError", loader.error)

    def test_a_real_failure_keeps_the_report(self):
        plan = self.plan()
        loader = bulk.BulkLoader(plan, torch.device("cpu"))

        def failed_read(self, stack):
            raise ValueError("simulated read failure")

        with mock.patch.object(
            bulk.torch.cuda, "stream", lambda s: nullcontext()
        ), mock.patch.object(
            bulk.BulkLoader, "_read_and_scatter", failed_read
        ), self.assertLogs(
            bulk.logger, level="INFO"
        ) as logged:
            loader._run(self.BrokenStream())
        self.assertEqual("ValueError", loader.error)
        self.assertTrue(
            any("stream drain failed" in line for line in logged.output), logged.output
        )


def _no_work(self, stack):
    """A loader worker with nothing to read: only the stream drain runs."""


class TestReadModes(BulkAssertions):
    """The two reader choices: which pump, and whether to bypass the page cache."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.files = write_checkpoint(self.folder, shard_contents((0, 1), shards=2))

    def layers(self):
        return {index: make_layer(layer_id=index) for index in (0, 1)}

    def place(self, **env):
        layers = self.layers()
        paint(layers.values())
        with mock.patch.dict(os.environ, env), parallel(1, 0):
            plan = bulk.make_bulk_plan(Model(layers), self.files, torch.device("cpu"))
            loader = bulk.BulkLoader(plan, torch.device("cpu"))
            with loader.load():
                pass
        return plan, loader, layers

    def test_the_queue_pump_places_what_the_future_pump_places(self):
        stock = self.layers()
        paint(stock.values())
        place_stock(Model(stock), self.files)
        runs = {
            name: self.place(**{setting: value})
            for name, (setting, value) in (
                ("queue", ("SGLANG_MOE_BULK_FAST_PUMP", "1")),
                ("futures", ("SGLANG_MOE_BULK_FAST_PUMP", "0")),
            )
        }
        for name, (plan, loader, layers) in runs.items():
            for index in (0, 1):
                for parameter in PARAMETERS:
                    self.assertBytesEqual(
                        byte_view(getattr(stock[index], parameter)),
                        byte_view(getattr(layers[index], parameter)),
                        f"{name} pump, layer {index} {parameter}",
                    )
        _, queue, _ = runs["queue"]
        _, futures, _ = runs["futures"]
        # The pumps differ in how a filled slot changes hands, not in what they
        # report about the work they did.
        for attribute in ("requests", "transfers", "placed", "launches"):
            self.assertEqual(
                getattr(futures, attribute),
                getattr(queue, attribute),
                attribute,
            )

        # And the default is the queue pump: a boot that cannot build a future
        # pool at all still places every byte of the plan.
        def no_pool(*args, **kwargs):
            raise AssertionError("the default pump asked for a future pool")

        with mock.patch.object(bulk, "ThreadPoolExecutor", no_pool):
            plan, _, layers = self.place()
        self.assertEqual(list(runs["queue"][0].extents), list(plan.extents))
        for index in (0, 1):
            for parameter in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(stock[index], parameter)),
                    byte_view(getattr(layers[index], parameter)),
                    "the default pump, with no ThreadPoolExecutor available",
                )

    def test_buffered_reads_place_the_same_bytes(self):
        stock = self.layers()
        paint(stock.values())
        place_stock(Model(stock), self.files)
        direct, _, _ = self.place()
        self.assertTrue(direct.direct)
        plan, loader, layers = self.place(
            SGLANG_MOE_BULK_PAGE_CACHE="1", SGLANG_PAGE_CACHE_FORCE="1"
        )
        self.assertFalse(plan.direct, "the guard was forced open, so buffered")
        # The read mode is a property of the file handle, not of the plan: the
        # extents, and so the bytes, are the ones the direct path planned.
        self.assertEqual(list(direct.extents), list(plan.extents))
        self.assertGreaterEqual(loader.placed, plan.read_bytes)
        for index in (0, 1):
            for parameter in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(stock[index], parameter)),
                    byte_view(getattr(layers[index], parameter)),
                    f"layer {index} {parameter}, buffered reads",
                )

    def test_the_ram_guard_decides_for_the_host(self):
        from sglang.srt.model_loader import boot_fast_utils

        environment = {
            "SGLANG_MOE_BULK_PAGE_CACHE": "1",
            "SGLANG_PAGE_CACHE_MIN_TOTAL_GB": "100000000",
        }
        with mock.patch.dict(os.environ, environment, clear=False):
            boot_fast_utils._WARNED.clear()
            with self.assertLogs(boot_fast_utils.logger, level="INFO") as logged:
                self.assertFalse(
                    boot_fast_utils.should_use_page_cache_reads(
                        "SGLANG_MOE_BULK_PAGE_CACHE"
                    )
                )
                # The refusal is logged once per knob, not once per plan.
                self.assertFalse(
                    boot_fast_utils.should_use_page_cache_reads(
                        "SGLANG_MOE_BULK_PAGE_CACHE"
                    )
                )
        self.assertEqual(1, len(logged.output))
        self.assertIn("RAM guard", logged.output[0])
        with mock.patch.dict(
            os.environ, dict(environment, SGLANG_PAGE_CACHE_FORCE="1")
        ):
            self.assertTrue(
                boot_fast_utils.should_use_page_cache_reads(
                    "SGLANG_MOE_BULK_PAGE_CACHE"
                )
            )
        with mock.patch.dict(os.environ, {"SGLANG_MOE_BULK_PAGE_CACHE": "0"}):
            self.assertFalse(
                boot_fast_utils.should_use_page_cache_reads(
                    "SGLANG_MOE_BULK_PAGE_CACHE"
                )
            )


class TestResidualStreamOrder(BulkAssertions):
    """What the ordinary loader still owes, in the order it would have visited."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def test_both_selective_readers_keep_the_order_they_are_given(self):
        """Filtered, both CPU readers yield the caller's list; unfiltered, sorted.

        The plan hands the ordinary loader one key list per shard, in the order it
        was planned in, and a colliding key is won by the last arrival - so a
        reader that re-sorts the list it was given silently changes the winner. The
        unfiltered path keeps sorting, exactly as it shipped.
        """
        contents = shard_contents((0,), shards=2)
        first = sorted(contents)[0]
        contents[first]["ordinary.weight"] = torch.ones(2, dtype=torch.float32)
        contents[first]["lm_head.weight"] = torch.ones(2, dtype=torch.float32)
        files = write_checkpoint(self.folder, contents)
        plan, _ = run_bulk(Model({0: make_layer()}), files, 1, 0)
        order = list(reversed(plan.keys_by_file[files[0]]))
        self.assertEqual(2, len(order), "the two dense keys of this shard")
        skipped = os.path.join(self.folder, "unneeded.safetensors")
        selection = {skipped: [], files[0]: order}

        single = [
            name
            for name, _ in safetensors_weights_iterator(
                [skipped, files[0]], keys_by_file=selection
            )
        ]
        many = [
            name
            for name, _ in buffered_multi_thread_safetensors_weights_iterator(
                [skipped, files[0]], max_workers=2, keys_by_file=selection
            )
        ]
        self.assertEqual(order, single, "the single-thread reader re-sorted")
        self.assertEqual(order, many, "the buffered reader re-sorted")
        whole = [
            name
            for name, _ in buffered_multi_thread_safetensors_weights_iterator(
                [files[0]], max_workers=2
            )
        ]
        self.assertEqual(sorted(whole), whole, "unfiltered loading stopped sorting")

    def test_a_physically_reversed_pair_moves_with_the_reader(self):
        """Sorted names and physical offsets pick different winners; both ship.

        The plan may only claim the order of the reader that will serve this
        checkpoint. The CPU safetensors iterators sort the names they hand back;
        FastSafetensors returns tensors in the order the file stores them. For a
        checkpoint whose saver wrote the colliding activation scales the other way
        round, those two orders disagree, and a plan built on the wrong one serves
        the other expert's scale - byte for byte, with nothing logged.
        """
        dense = "model.language_model.layers.0.attn.q_proj.weight"
        contents = shard_contents((0,), shards=1, gate_input_scale=-3.0)
        contents[sorted(contents)[0]][dense] = torch.ones(3, dtype=torch.float32)
        files = write_checkpoint(self.folder, contents)
        shard = files[0]
        gate = expert_key(0, 0, "gate_proj", "input_scale")
        up = expert_key(0, 0, "up_proj", "input_scale")
        self.assertLess(  # the writer put gate first, as its name says
            offset_order(shard).index(gate), offset_order(shard).index(up)
        )
        reverse_pair_in_the_file(shard, gate, up)
        physical = offset_order(shard)
        self.assertLess(physical.index(up), physical.index(gate), "the swap took")

        def placed(key_order):
            stock = {0: make_layer()}
            paint(stock.values())
            place_stock(
                Model(stock), files, physical if key_order == "data_offset" else None
            )
            layers = {0: make_layer()}
            paint(layers.values())
            with parallel(1, 0), mock.patch.object(
                bulk.envs.SGLANG_MOE_BULK_LOAD_CHECK, "get", lambda: 0
            ):
                plan = bulk.make_bulk_plan(
                    Model(layers), files, torch.device("cpu"), key_order=key_order
                )
                loader = bulk.BulkLoader(plan, torch.device("cpu"))
                with loader.load():
                    pass
            return plan, layers, stock

        cpu, cpu_layers, cpu_stock = placed("sorted")
        fast, fast_layers, fast_stock = placed("data_offset")

        # Each plan lands where the stream of its own reader would have put it...
        for plan, layers, stock in (
            (cpu, cpu_layers, cpu_stock),
            (fast, fast_layers, fast_stock),
        ):
            self.assertBytesEqual(
                byte_view(stock[0].w13_input_scale),
                byte_view(layers[0].w13_input_scale),
                "the expert input-scale row of a physically reversed shard",
            )
        # ...and the two readers do disagree, or this test proved nothing.
        self.assertFalse(
            torch.equal(
                byte_view(cpu_layers[0].w13_input_scale),
                byte_view(fast_layers[0].w13_input_scale),
            ),
            "both orders won with the same scalar",
        )
        # The residue keeps the same within-file order the plan was built on, so
        # the keys the ordinary reader still owes arrive in that order too.
        self.assertEqual(
            [name for name in physical if name not in fast.owned],
            fast.keys_by_file[shard],
        )
        self.assertEqual(sorted(fast.keys_by_file[shard]), cpu.keys_by_file[shard])

    def test_host_entry_timing_and_key_ownership_under_fastsafetensors_bulk(self):
        """One host entry, at the host shard, and only for keys this stream owns.

        The early PLE work joins mixed PLE rows to per-key residual loading, so the
        filtered FastSafetensors stream has to keep the host entry point reachable
        without making every ordinary shard queue behind it: the runs are told
        apart from the key lists the plan already holds (no second header scan),
        only a shard whose residue really carries a PLE hint is offered to the
        filler, and a key the plan placed is never handed to the model twice.
        """
        from sglang.srt.model_loader import loader as loader_module
        from sglang.srt.model_loader import ple_direct_reader
        from sglang.srt.model_loader.loader import DefaultModelLoader, LoadFormat

        contents = shard_contents((0,), shards=2)
        ple = (
            "model.language_model.layers.0.ple.ple_embedding."
            "ngram_embedding.shard_0.weight"
        )
        holder_name = sorted(contents)[0]
        contents[holder_name][ple] = torch.zeros((2, 2), dtype=torch.float8_e4m3fn)
        files = write_checkpoint(self.folder, contents)
        holder = files[0]  # write_checkpoint returns them in that same sorted order
        self.assertEqual(holder_name, os.path.basename(holder))
        plan, _ = run_bulk(Model({0: make_layer()}), files, 1, 0)
        residue = plan.keys_by_file
        self.assertIn(ple, residue[holder])

        source = DefaultModelLoader.Source(
            model_or_path=self.folder,
            revision=None,
            prefix="",
            fall_back_to_pt=True,
            model_config=None,
            host_ram_key_hints=(".ple.ple_embedding.ngram_embedding.",),
        )
        # A staggered resolved order (SGLANG_SORT_WEIGHT_FILES) must not decide
        # which shard the host reader owes: the route canonicalises the file order
        # first, exactly as the unfiltered FastSafetensors partition does.
        resolved = DefaultModelLoader.ResolvedSource(
            source=source,
            hf_folder=self.folder,
            weight_files=tuple(reversed([path for path in files if residue[path]])),
            use_safetensors=True,
            keys_by_file=residue,
        )
        loader = DefaultModelLoader.__new__(DefaultModelLoader)
        loader.load_config = SimpleNamespace(
            draft_model_idx=None,
            load_format=LoadFormat.FASTSAFETENSORS,
            model_loader_extra_config={},
            download_dir=None,
        )

        def forbidden(*args, **kwargs):
            raise AssertionError("a bulk-filtered stream reached FastSafetensors")

        for name, extra in (("declined the shard", False), ("took the shard", True)):
            with self.subTest(filler=name):
                asked = []

                def fill(path):
                    # The filler answers for the whole shard, the way the early PLE
                    # fallback does: a key the plan placed is in there too.
                    return [(key, torch.zeros(1)) for key in residue[path]] + [
                        (
                            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                            None,
                        )
                    ]

                filler = SimpleNamespace(
                    classify=lambda path: (asked.append(path), True)[1],
                    fill=fill if extra else (lambda path: None),
                )
                source.ple_direct_fill = filler
                with mock.patch.object(
                    loader_module,
                    "get_model",
                    lambda: SimpleNamespace(
                        weight_loader_disable_mmap=False,
                        weight_loader_prefetch_checkpoints=False,
                        weight_loader_prefetch_num_threads=4,
                        weight_loader_drop_cache_after_load=False,
                    ),
                ), mock.patch.object(
                    loader_module, "fastsafetensors_weights_iterator", forbidden
                ), mock.patch.object(
                    ple_direct_reader, "direct_fill_enabled", lambda: True
                ):
                    yielded = [
                        [key for key, _ in batch]
                        for batch in [
                            DefaultModelLoader._get_weights_iterator(
                                loader, source, resolved_source=resolved
                            )
                        ]
                    ][0]
                # One host entry, and only for the shard whose residue carries the
                # hint; the other shard went to the selective CPU reader, and the
                # canonical order put the host shard first even though the resolved
                # list ended with it.
                self.assertEqual([holder], asked)
                self.assertTrue(
                    set(yielded[: len(residue[holder])]).issubset(residue[holder]),
                    "the filtered route did not keep the canonical file order",
                )
                self.assertEqual(
                    sorted(set().union(*residue.values())), sorted(yielded)
                )
                self.assertEqual(
                    len(yielded), len(set(yielded)), "two owners for a key"
                )
                self.assertFalse(
                    set(yielded) & plan.owned, "the plan already placed it"
                )

    def test_a_mixed_shard_keeps_ple_rows_and_the_later_input_scale(self):
        """Header order is not visit order, in a shard that holds PLE rows too.

        One shard carries expert keys, the colliding pair of input scales, and the
        n-gram table's PLE row; its header enumerates them backwards. The plan has
        to take the later key in *stream* order - sorted, which is what both
        production iterators do - and leave the rest, unclaimed keys included, to
        the ordinary loader in that same order.
        """
        contents = shard_contents((0,), shards=2, gate_input_scale=-3.0)
        ple = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.layer_multipliers"
        dense = "model.language_model.layers.0.attn.q_proj.weight"
        holder = sorted(contents)[0]  # where expert 0's gate_proj keys landed
        contents[holder][ple] = torch.arange(4, dtype=torch.int64)
        contents[holder][dense] = torch.ones(3, dtype=torch.float32)
        files = write_checkpoint(self.folder, contents)
        reverse_shard_header(files[0])

        stock = {0: make_layer()}
        paint(stock.values())
        place_stock(Model(stock), files)
        placed = {0: make_layer()}
        paint(placed.values())
        plan, _ = run_bulk(Model(placed), files, 1, 0)

        # The stock stream, with the header flipped, puts the up_proj scalar in
        # the row; so must the plan, byte for byte, or the two loaders disagree
        # for a checkpoint that the saver happened to serialize the other way.
        self.assertBytesEqual(
            byte_view(stock[0].w13_input_scale),
            byte_view(placed[0].w13_input_scale),
            "the colliding input scales of a mixed shard",
        )
        residue = plan.keys_by_file[files[0]]
        self.assertIn(ple, residue)
        self.assertIn(dense, residue)
        self.assertEqual(sorted(residue), residue, "the residue keeps visit order")
        yielded = [
            name
            for name, _ in safetensors_weights_iterator(
                [files[0]], keys_by_file=plan.keys_by_file
            )
        ]
        self.assertEqual(residue, yielded)
        self.assertFalse(set(yielded) & plan.owned)

    def test_a_mixed_shard_declines_the_data_offset_order(self):
        """A shard served by another order cannot be planned by file order.

        The hints classify a host-RAM shard to the host entry: the CPU reader
        visits sorted names, and an adopted early read hands the residual back
        in the header's own order (see ple_direct_reader.read_residual_keys).
        Neither is the file order this plan was selected on, so a shard mixing
        a real FP8 PLE row with a physically reversed input-scale pair is
        declined - before claiming or writing anything, with no repacked-
        checkpoint fallback. The same fixture planned without the hints shows
        the base red: data_offset order lands gate's -3.0 where the stream that
        really serves the shard lands the up_proj scalar.
        """
        contents = shard_contents((0,), shards=1, gate_input_scale=-3.0)
        contents[sorted(contents)[0]][PLE_ROW_KEY] = fp8_rows()
        files = write_checkpoint(self.folder, contents)
        gate = expert_key(0, 0, "gate_proj", "input_scale")
        up = expert_key(0, 0, "up_proj", "input_scale")
        reverse_pair_in_the_file(files[0], gate, up)

        stock = {0: make_layer()}
        paint(stock.values())
        # The host route that actually serves this shard - sorted names - less
        # the PLE row the expert-only fixture has no table for (the front-door
        # test consumes that shard whole through the real reader seam).
        with safetensors.safe_open(files[0], framework="pt") as handle:
            names = [name for name in handle.keys() if name != PLE_ROW_KEY]
        place_stock(Model(stock), files, key_order=names)

        refused = {0: make_layer()}
        paint(refused.values())
        with self.assertRaises(bulk.BulkRefused) as caught, parallel(
            1, 0
        ), mock.patch.object(bulk.envs.SGLANG_MOE_BULK_LOAD_CHECK, "get", lambda: 0):
            bulk.make_bulk_plan(
                Model(refused),
                files,
                torch.device("cpu"),
                key_order="data_offset",
                host_ram_hints=PLE_HOST_RAM_KEY_HINTS,
            )
        self.assertIn("mixes host-RAM keys and expert keys", str(caught.exception))
        self.assertOnlyValue(
            refused[0].w13_input_scale.data.view(torch.uint8),
            SENTINEL,
            "the decline wrote to a destination",
        )

        flipped = {0: make_layer()}
        paint(flipped.values())
        with parallel(1, 0), mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD_CHECK, "get", lambda: 0
        ):
            plan = bulk.make_bulk_plan(
                Model(flipped), files, torch.device("cpu"), key_order="data_offset"
            )
            with bulk.BulkLoader(plan, torch.device("cpu")).load():
                pass
        self.assertFalse(
            torch.equal(
                byte_view(stock[0].w13_input_scale),
                byte_view(flipped[0].w13_input_scale),
            ),
            "the declined order agreed with the stream that serves the shard",
        )


class TestFrontDoor(BulkAssertions):
    """DefaultModelLoader only lets the planner run for the supported profile."""

    def setUp(self):
        from sglang.srt.model_loader.loader import DefaultModelLoader

        self.folder = tempfile.mkdtemp()
        self.files = write_checkpoint(self.folder, shard_contents((0,), shards=2))
        self.model = Model({0: make_layer()})
        self.loader = DefaultModelLoader.__new__(DefaultModelLoader)
        self.model.ple_direct_fill = SimpleNamespace(
            classify=lambda path: False, fill=lambda path: None
        )
        self.loader.load_config = SimpleNamespace(
            draft_model_idx=None,
            load_format=_auto_format(),
            safetensors_load_strategy="",
            model_loader_extra_config={},
            download_dir=None,
        )
        self.loader.model_loader_extra_config = {}
        self.loader.device_config = SimpleNamespace(device=torch.device("cpu"))
        self.loader._resolve_source = lambda source: self.loader.ResolvedSource(
            source=source,
            hf_folder=self.folder,
            weight_files=self.files,
            use_safetensors=True,
        )
        self.model_config = SimpleNamespace(
            model_path=self.folder, revision=None, hf_config=None
        )

    def _prepare(self, model=None, enabled=True, tp_size=1, load_format=None):
        from sglang.srt.model_loader import loader as loader_module

        if load_format is not None:
            self.loader.load_config.load_format = load_format
        # One mesh for both halves of the front door: the planner reads the MoE
        # degrees off get_parallel, and so does the FastSafetensors gate.
        mesh = SimpleNamespace(
            tp_size=tp_size,
            tp_rank=0,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_dp_size=1,
            moe_dp_rank=0,
        )
        # The fast path is opt-in, so the front door has to be opened for it.
        with mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD, "get", lambda: enabled
        ), mock.patch.object(bulk, "get_parallel", lambda: mesh), mock.patch.object(
            loader_module,
            "get_parallel",
            lambda: mesh,
        ), mock.patch.object(
            loader_module,
            "get_model",
            lambda: SimpleNamespace(
                weight_loader_disable_mmap=False,
                weight_loader_prefetch_checkpoints=False,
            ),
        ):
            return self.loader._prepare_bulk_load(
                self.model_config, model or self.model, torch.device("cpu")
            )

    def _reader_of(self, source, spy):
        """Which reader the shipped dispatch gives this source."""
        from sglang.srt.model_loader import loader as loader_module
        from sglang.srt.model_loader.loader import DefaultModelLoader

        with mock.patch.object(
            loader_module,
            "get_model",
            lambda: SimpleNamespace(
                weight_loader_disable_mmap=False,
                weight_loader_prefetch_checkpoints=False,
                weight_loader_prefetch_num_threads=4,
                weight_loader_drop_cache_after_load=False,
            ),
        ), mock.patch.object(loader_module, "fastsafetensors_weights_iterator", spy):
            return [
                name
                for name, _ in DefaultModelLoader._get_weights_iterator(
                    self.loader, source.source, resolved_source=source
                )
            ]

    def _residue(self, source):
        """The stream the plan replaced, with FastSafetensors forbidden on it."""

        def forbidden(*args, **kwargs):
            raise AssertionError("a bulk-filtered stream reached FastSafetensors")

        return self._reader_of(source, forbidden)

    def _staged(self, source):
        """The files FastSafetensors was handed, in the order it was handed them."""
        staged = []

        def spy(files, **kwargs):
            staged.extend(files)
            return iter(())

        self._reader_of(source, spy)
        return staged

    def stock_source(self):
        return self.loader._resolve_source(
            self.loader.Source.init_new(self.model_config, self.model)
        )

    def test_environment_switch_refuses_without_planning(self):
        """Disabled is silent, not merely refused: nothing to read in the log."""
        with self.assertNoLogs(bulk.logger, level="INFO"):
            loader, source = self._prepare(enabled=False)
        self.assertEqual((None, None), (loader, source))

    def test_unsupported_quantization_falls_back_with_a_reason(self):
        model = Model({0: make_layer()}, quant=QuantConfig("fp8"))
        with self.assertLogs(bulk.logger, level="INFO") as captured:
            loader, source = self._prepare(model)
        self.assertEqual((None, None), (loader, source))
        self.assertTrue(
            any("refused" in line for line in captured.output), captured.output
        )

    def test_key_hints_fall_back(self):
        """MTP header-only selection and bulk filtering cannot share a stream."""
        self.model.load_key_hints = ("layers.0.",)
        loader, source = self._prepare()
        self.assertEqual((None, None), (loader, source))

    def test_secondary_weights_fall_back(self):
        self.model.secondary_weights = (SimpleNamespace(model_path="/tmp/other"),)
        loader, source = self._prepare()
        self.assertEqual((None, None), (loader, source))

    def test_draft_weights_fall_back(self):
        """3.2 draft pruning: a shard selected for one draft stays stock."""
        self.loader.load_config.draft_model_idx = 1
        loader, source = self._prepare()
        self.assertEqual((None, None), (loader, source))

    def test_fastsafetensors_target_selects_bulk(self):
        """The format the qualified launcher actually passes.

        serve-flash-next-frspec.sh launches the target with
        ``--load-format fastsafetensors``, so a fast path that refused that format
        would be a no-op on the deployment it was built for. At TP1, with the plan
        selected, the target is planned and its residue is read selectively.
        """
        from sglang.srt.model_loader.loader import LoadFormat

        loader, source = self._prepare(load_format=LoadFormat.FASTSAFETENSORS)
        self.assertIsInstance(loader, bulk.BulkLoader)
        self.assertTrue(loader.plan.live, "the target plan owns the expert keys")
        yielded = self._residue(source)
        plan = loader.plan
        self.assertEqual(
            sorted(set().union(*plan.keys_by_file.values())), sorted(yielded)
        )
        self.assertFalse(set(yielded) & plan.owned, "one owner per key")
        # The source the plan replaced is the primary source of this load, so it
        # still carries the PLE direct-fill entry point (see the early PLE work).
        self.assertIs(
            source.source.ple_direct_fill,
            getattr(self.model, "ple_direct_fill", None),
        )

    def test_fastsafetensors_packed_tp1_target_selects_bulk(self):
        """The qualified candidate: TP1, packed SM12x scales, FSS launch.

        The deployment this port exists for selects the packed block-scale runner
        on one device and passes ``--load-format fastsafetensors``, so the
        up-proj-first order is part of the profile and the format is not the
        ordinary one. Bulk has to plan that target and put its bytes where the
        stock stream puts them.
        """
        from sglang.srt.model_loader.loader import LoadFormat

        layers = {0: make_layer(cutlass=True)}
        loader, source = self._prepare(
            Model(layers), load_format=LoadFormat.FASTSAFETENSORS
        )
        self.assertIsInstance(loader, bulk.BulkLoader)
        self.assertTrue(loader.plan.live)
        yielded = self._residue(source)
        self.assertEqual(
            sorted(set().union(*loader.plan.keys_by_file.values())), sorted(yielded)
        )
        self.assertFalse(set(yielded) & loader.plan.owned, "one owner per key")
        stock = {0: make_layer(cutlass=True)}
        paint(stock.values())
        place_stock(Model(stock), self.files)
        paint(layers.values())
        with loader.load():
            pass
        for name in PARAMETERS:
            self.assertBytesEqual(
                byte_view(getattr(stock[0], name)),
                byte_view(getattr(layers[0], name)),
                f"the packed TP1 target, placed from a FastSafetensors launch: {name}",
            )

    def _mixed_shard_checkpoint(self):
        """A reversed input-scale pair that shares a shard with a real PLE row."""
        contents = shard_contents((0,), shards=2, gate_input_scale=-3.0)
        gate = expert_key(0, 0, "gate_proj", "input_scale")
        up = expert_key(0, 0, "up_proj", "input_scale")
        holder_name = next(n for n, t in contents.items() if gate in t and up in t)
        contents[holder_name][PLE_ROW_KEY] = fp8_rows()
        self.files = write_checkpoint(self.folder, contents)
        holder = self.files[sorted(contents).index(holder_name)]
        reverse_pair_in_the_file(holder, gate, up)
        return holder

    def test_fastsafetensors_mixed_shard_declines_bulk(self):
        """A PLE/expert shard is served by another order, so the plan stands down.

        The qualified launcher's format plans in file order, but the dispatch
        classifies a shard carrying a host-RAM hint key to the host entry: the
        CPU reader visits sorted names, and the covered early read hands the
        residual back in header order (see read_residual_keys). Where gate and
        up input scales disagree and the file stores them the other way round,
        those orders pick different last writers, so the front door declines the
        bulk plan - before any destination is written - and the checkpoint loads
        as it does with the feature off. Both host modes are driven through the
        real filler: the plain CPU fallthrough, and the covered residual read
        with only the table destination and the adoption handoff stubbed.
        """
        from sglang.srt.model_loader import ple_direct_reader
        from sglang.srt.model_loader.loader import DefaultModelLoader, LoadFormat
        from sglang.srt.models import qwen4_exp

        holder = self._mixed_shard_checkpoint()
        gate = expert_key(0, 0, "gate_proj", "input_scale")
        up = expert_key(0, 0, "up_proj", "input_scale")
        layers = {0: make_layer()}
        paint(layers.values())
        self.model = Model(layers)
        self.model.host_ram_key_hints = PLE_HOST_RAM_KEY_HINTS
        self.model.ple_direct_fill = qwen4_exp._PleDirectFiller(self.model)
        # The stubbed pinned-table destination (no embedding module here) and,
        # below, the covered handoff; the filler logic and the residual read
        # themselves are the shipped ones.
        self.model._ple_direct_destination = lambda name, dtype, shape: (
            torch.zeros(shape, dtype=dtype)
            if ".ngram_embedding.shard_" in name and dtype is torch.float8_e4m3fn
            else None
        )
        for covered in (False, True):
            with self.subTest(early_read=covered), mock.patch.object(
                ple_direct_reader, "direct_fill_enabled", lambda: False
            ), mock.patch.object(
                ple_direct_reader, "early_read_adopted", lambda: covered
            ), mock.patch.object(
                ple_direct_reader, "finish_early_read", lambda: covered
            ), mock.patch.object(
                ple_direct_reader, "already_read", lambda path, plan: covered
            ), mock.patch.object(
                qwen4_exp, "get_tp_group", lambda: SimpleNamespace(world_size=1)
            ), self.assertLogs(
                bulk.logger, level="INFO"
            ) as logged:
                loader, source = self._prepare(load_format=LoadFormat.FASTSAFETENSORS)
                self.assertEqual((None, None), (loader, source))
                self.assertTrue(
                    any(
                        "refused" in line and os.path.basename(holder) in line
                        for line in logged.output
                    ),
                    logged.output,
                )
                # The stock route in this mode: the mixed shard goes to the host
                # entry, and the colliding pair arrives with the winner last -
                # sorted names on the CPU fallthrough, header order through the
                # covered residual, and both put up_proj after gate_proj.
                staged_source = self.stock_source()
                DefaultModelLoader._attach_ple_direct_fill(
                    staged_source.source, self.model
                )
                yielded = self._reader_of(
                    staged_source, lambda files, **kwargs: iter(())
                )
            self.assertEqual(
                [gate, up],
                [name for name in yielded if name in (gate, up)],
                "the declined checkpoint lost the ordinary reader's last writer",
            )
        self.assertOnlyValue(
            layers[0].w13_input_scale.data.view(torch.uint8),
            SENTINEL,
            "the declined bulk plan wrote to a destination",
        )

    def test_fastsafetensors_host_only_shard_keeps_the_plan(self):
        """A shard classified to the host says nothing about the other shards.

        The decline is per affected shard: an expert shard the host-RAM hint
        never touches is the pure-expert case, and it stays on the bulk plan -
        which is the shape of the qualified checkpoints, none of whose expert
        shards carry PLE rows.
        """
        from sglang.srt.model_loader.loader import LoadFormat

        contents = shard_contents((0,), shards=2)
        contents["model-00003-of-00003.safetensors"] = {
            PLE_ROW_KEY: fp8_rows(),
            "lm_head.weight": torch.ones(2, dtype=torch.float32),
        }
        self.files = write_checkpoint(self.folder, contents)
        self.model.host_ram_key_hints = PLE_HOST_RAM_KEY_HINTS
        loader, source = self._prepare(load_format=LoadFormat.FASTSAFETENSORS)
        self.assertIsInstance(loader, bulk.BulkLoader)
        self.assertTrue(loader.plan.live, "the expert shards stayed on the plan")
        self.assertIn(PLE_ROW_KEY, source.keys_by_file[self.files[2]])
        for path in self.files[:2]:
            self.assertFalse(
                any(".experts." in key for key in source.keys_by_file[path]),
                "an expert key fell back with the untouched shard",
            )

    def test_fastsafetensors_switch_off_keeps_the_stock_route(self):
        """Unselected: nothing about the FastSafetensors dispatch changes."""
        from sglang.srt.model_loader.loader import LoadFormat

        loader, source = self._prepare(
            enabled=False, load_format=LoadFormat.FASTSAFETENSORS
        )
        self.assertEqual((None, None), (loader, source))
        self.assertEqual(sorted(self.files), self._staged(self.stock_source()))

    def test_fastsafetensors_above_tp1_falls_back(self):
        """The draft profile's route and the multi-rank launch keep their reader.

        Above one rank the FastSafetensors run order and the collectives around it
        are the shipped behaviour, and the three-shard NEXTN draft loads this way
        whatever the target does: bulk stands down rather than teach that dispatch
        a second key filter.
        """
        from sglang.srt.model_loader.loader import LoadFormat

        loader, source = self._prepare(
            load_format=LoadFormat.FASTSAFETENSORS, tp_size=2
        )
        self.assertEqual((None, None), (loader, source))
        self.assertEqual(sorted(self.files), self._staged(self.stock_source()))
        # The draft is refused by name and by index, and it reads its own
        # checkpoint the same way: three shards, one reader, no key filter.
        self.loader.load_config.draft_model_idx = 0
        loader, source = self._prepare(load_format=LoadFormat.FASTSAFETENSORS)
        self.assertEqual((None, None), (loader, source))
        self.assertEqual(sorted(self.files), self._staged(self.stock_source()))

    def test_mmap_disabled_falls_back(self):
        """A whole-file read cannot honour the plan, so it stays out of it.

        The bulk reader filters keys per shard; ``disable_mmap`` already reads
        each shard in full and would hand the plan's bytes back a second time.
        """
        from sglang.srt.model_loader import loader as loader_module

        with mock.patch.object(
            loader_module,
            "get_model",
            lambda: SimpleNamespace(
                weight_loader_disable_mmap=True,
                weight_loader_prefetch_checkpoints=False,
            ),
        ), mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD, "get", lambda: True
        ), parallel(
            1, 0
        ):
            loader, source = self.loader._prepare_bulk_load(
                self.model_config, self.model, torch.device("cpu")
            )
        self.assertEqual((None, None), (loader, source))

    def test_non_local_path_falls_back(self):
        self.model_config.model_path = "org/model"
        loader, source = self._prepare()
        self.assertEqual((None, None), (loader, source))

    def test_subclass_sinks_fall_back(self):
        """The RL loader replaces the sink the bulk context wraps."""
        from sglang.srt.model_loader.loader import QuantizedRLModelLoader

        rl = QuantizedRLModelLoader.__new__(QuantizedRLModelLoader)
        rl.load_config = self.loader.load_config
        import inspect

        self.assertEqual(
            ["model", "weights", "target_device"],
            list(inspect.signature(rl.load_weights_and_postprocess).parameters),
            "the subclass API is preserved as it ships",
        )
        loader, source = self._prepare_on(rl)
        self.assertEqual((None, None), (loader, source))

    def _prepare_on(self, loader):
        from sglang.srt.model_loader import loader as loader_module

        with mock.patch.object(
            bulk.envs.SGLANG_MOE_BULK_LOAD, "get", lambda: True
        ), parallel(1, 0), mock.patch.object(
            loader_module,
            "get_model",
            lambda: SimpleNamespace(
                weight_loader_disable_mmap=False,
                weight_loader_prefetch_checkpoints=False,
            ),
        ):
            return loader._prepare_bulk_load(
                self.model_config, self.model, torch.device("cpu")
            )

    def test_the_worker_is_joined_before_modelopt_postprocessing(self):
        """No postprocess hook may see a destination the reader is still writing.

        The sink runs ``process_weights_after_loading`` over the model after
        ``load_weights`` returns, so the bulk context has to be closed - reader
        joined, stream ordered, any failure raised - before that walk starts. A
        placement that fails is an error, not a destination that postprocess then
        repacks from half-written bytes.
        """
        from sglang.srt.model_loader.loader import DefaultModelLoader

        order = []
        loader, _ = self._prepare()
        real = loader.load

        @contextmanager
        def watched():
            with real():
                order.append("placing")
                yield
            order.append("joined")

        loader.load = watched
        self.model.load_weights = lambda weights: order.append("stream")
        for module in self.model.modules():
            if type(module) is FusedMoE:
                module.quant_method = SimpleNamespace(
                    process_weights_after_loading=lambda _: order.append("postprocess")
                )
        residue = [
            (name, tensor)
            for name, tensor in stock_stream(self.files)
            if ".experts." not in name
        ]
        DefaultModelLoader.load_weights_and_postprocess(
            self.model, residue, torch.device("cpu"), loader
        )
        self.assertEqual(["placing", "stream", "joined", "postprocess"], order)

        # A model with its real quant method: the stub above is a fixture for the
        # hook's ordering, and a refused plan must not be able to see it.
        fresh = Model({0: make_layer()})
        fresh.load_weights = lambda weights: order.append("stream")
        moved, _ = self._prepare(fresh)
        os.utime(self.files[0], (0, 0))
        order.clear()
        with self.assertRaises(RuntimeError) as caught:
            DefaultModelLoader.load_weights_and_postprocess(
                fresh, residue, torch.device("cpu"), moved
            )
        self.assertIn("changed after planning", str(caught.exception))
        self.assertEqual(["stream"], order, "postprocess ran on a failed placement")

    def test_plan_is_logged_and_shards_are_pruned(self):
        from sglang.srt.model_loader import loader as loader_module

        # The plan line is read off the logger, not off the logging machinery: a
        # neighbour test that fails while its mock holds the loader's logger
        # leaves this record unreachable by assertLogs.
        planned = []
        with mock.patch.object(
            loader_module.logger, "info", lambda *a, **k: planned.append(a)
        ):
            loader, source = self._prepare()
        self.assertTrue(
            any("MoE bulk load planned" in str(call) for call in planned),
            planned,
        )
        self.assertIsInstance(loader, bulk.BulkLoader)
        self.assertEqual(sorted(self.files), sorted(source.keys_by_file))
        kept = [path for path in self.files if source.keys_by_file[path]]
        self.assertLess(len(kept), len(self.files))
        self.assertEqual(tuple(kept), source.weight_files)
        self.assertTrue(source.source.load_key_hints is None)
        # The stream the plan replaced: everything left of the plan, in header
        # order, and no expert key materialized a second time.
        from sglang.srt.model_loader.loader import DefaultModelLoader

        plan = loader.plan
        with mock.patch.object(
            loader_module,
            "get_model",
            lambda: SimpleNamespace(
                weight_loader_disable_mmap=False,
                weight_loader_prefetch_checkpoints=False,
                weight_loader_prefetch_num_threads=4,
                weight_loader_drop_cache_after_load=False,
            ),
        ):
            yielded = [
                name
                for name, _ in DefaultModelLoader._get_weights_iterator(
                    self.loader, source.source, resolved_source=source
                )
            ]
        self.assertEqual(
            sorted(set().union(*plan.keys_by_file.values())), sorted(yielded)
        )
        self.assertIn("expert tensors", plan.describe())


def _auto_format():
    from sglang.srt.model_loader.loader import LoadFormat

    return LoadFormat.AUTO


@unittest.skipUnless(
    os.environ.get("PENNY_BULK_CHECKPOINT"), "set PENNY_BULK_CHECKPOINT to run"
)
class TestRealCheckpoint(BulkAssertions):
    """Byte-for-byte placement and timing against a real NVFP4 expert shard.

    Geometry (expert count, widths, group size) comes from the checkpoint's own
    config files, and this rank's slice from the requested TP size and rank, so
    the run matches the deployment the shard was written for.
    """

    def test_real_expert_shard(self):
        folder = os.environ["PENNY_BULK_CHECKPOINT"]
        layer_ids = [
            int(value) for value in os.environ.get("PENNY_BULK_LAYERS", "0").split(",")
        ]
        tp_size = int(os.environ.get("PENNY_BULK_TP", 1))
        tp_rank = int(os.environ.get("PENNY_BULK_RANK", 0))
        device = torch.device(os.environ.get("PENNY_BULK_DEVICE", "cpu"))
        padded = os.environ.get("PENNY_BULK_PADDED", "1") == "1"
        verify = int(os.environ.get("PENNY_BULK_VERIFY", "0"))
        files = tuple(
            os.path.join(folder, name)
            for name in sorted(os.listdir(folder))
            if name.endswith(".safetensors")
        )
        self.assertTrue(files, f"no safetensors files under {folder}")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise unittest.SkipTest("PENNY_BULK_DEVICE=cuda without a GPU")
            device = torch.device("cuda", torch.cuda.current_device())
        experts, hidden, intermediate, group = checkpoint_geometry(files, layer_ids)
        per_partition = intermediate // tp_size
        print(
            f"\nreal checkpoint {folder}: {len(files)} shards, layers {layer_ids}, "
            f"{experts} experts, hidden {hidden}, intermediate {intermediate}, "
            f"group {group}, MoE TP{tp_size} rank {tp_rank} on {device}, "
            f"padded {padded}"
        )
        quant = QuantConfig(group_size=group)

        def build():
            layers = {
                index: make_layer(
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    padded=padded,
                    quant=quant,
                    experts=experts,
                    hidden=hidden,
                    intermediate=per_partition,
                )
                for index in layer_ids
            }
            if device.type == "cuda":
                for layer in layers.values():
                    layer.to(device)  # the destination is the deployment device
            return layers

        stock = build()
        paint(stock.values())
        with _timed("stock expert placement", device):
            place_stock(Model(stock, experts), files)
        placed = build()
        paint(placed.values())
        with _timed("bulk expert placement", device):
            plan, loader = run_bulk(
                Model(placed, experts),
                files,
                tp_size,
                tp_rank,
                str(device),
                check=verify,
            )
        groups = sum(len(extent.groups) for extent in plan.extents)
        print(
            f"{plan.describe()}\nslots={plan.slots} "
            f"slot_bytes={plan.slot_bytes / (1 << 20):.1f} MiB: "
            f"{len(plan.extents)} transfers planned, {groups} scatter groups, "
            f"{loader.transfers} reads issued in {loader.requests} requests, "
            f"{loader.placed / (1 << 20):.1f} MiB of {plan.written_bytes / (1 << 20):.1f} "
            f"MiB destination bytes, {loader.launches} kernel launches, "
            f"{loader.verified} slices re-checked"
        )
        self.assertGreaterEqual(loader.placed, plan.read_bytes)
        # Both sets of destinations must be the ones the loader would really use,
        # on the device under test, with this rank's slice.
        for layer in placed.values():
            self.assertEqual(device, layer.w13_weight.device)
        self.assertEqual(plan.modules, len(layer_ids))
        if device.type == "cuda":
            # Prove the GPU path ran: Triton present, one kernel launch per
            # planned group, no host scatter standing in for it.
            self.assertTrue(bulk._HAS_TRITON, "CUDA placement without Triton")
            self.assertEqual(loader.launches, groups)
        # The re-check sample must be what was asked for and what could fit,
        # and it must be counted in the report the run logs on the way out.
        self.assertEqual(loader.verified, min(verify, len(plan.live)))
        for index in layer_ids:
            for name in PARAMETERS:
                self.assertBytesEqual(
                    byte_view(getattr(stock[index], name)),
                    byte_view(getattr(placed[index], name)),
                    f"real layer {index} {name} at MoE TP{tp_size} rank {tp_rank}",
                )


def checkpoint_geometry(files, layer_ids):
    """Expert count, widths and NVFP4 group size of the staged checkpoint.

    The numbers come from config.json / hf_quant_config.json when the staging
    kept them, and from the shard headers always: a real ModelOpt header is the
    ground truth for shapes, and the scale width pins the group size (two fp4
    values per weight byte, one scale per group of columns).
    """
    folder = os.path.dirname(files[0])
    config, quant = {}, {}
    for name in ("config.json", "hf_quant_config.json"):
        try:
            with open(os.path.join(folder, name)) as handle:
                blob = json.load(handle)
        except OSError:
            continue
        if name == "config.json":
            config = blob.get("text_config", blob)
        else:
            quant = blob.get("quantization", {})
    wanted = {f"layers.{layer_id}." for layer_id in layer_ids}
    seen, experts = set(), set()
    hidden = intermediate = group = None
    for path in files:
        with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if ".experts." not in name or not any(w in name for w in wanted):
                    continue
                seen.add(next(w for w in wanted if w in name))
                head, _, tail = name.partition(".experts.")
                index, _, rest = tail.partition(".")
                if not index.isdigit():
                    continue  # a fused stack: not this loader's problem
                experts.add(int(index))
                projection, _, kind = rest.rpartition(".")
                if not projection.endswith(PROJECTIONS) or kind not in (
                    "weight",
                    "weight_scale",
                ):
                    continue
                shape = [int(value) for value in handle.get_tensor(name).shape]
                if kind == "weight":
                    if projection.endswith("down_proj"):
                        hidden, intermediate = shape[0], shape[1] * 2
                    else:
                        hidden, intermediate = shape[1] * 2, shape[0]
                elif hidden and intermediate:
                    # One weight tensor and one scale tensor of the same
                    # projection pin the group: packed columns times two fp4
                    # values per byte, divided by scale columns.
                    packed_columns = (
                        intermediate // 2
                        if projection.endswith("down_proj")
                        else hidden // 2
                    )
                    scale_columns = shape[-1]
                    if scale_columns and packed_columns % scale_columns == 0:
                        group = packed_columns * 2 // scale_columns
    if not experts:
        raise unittest.SkipTest(
            f"no expert weights for layers {layer_ids} in {files[0]}"
        )
    if len(seen) != len(wanted):
        raise unittest.SkipTest(
            f"staged shards hold layers {sorted(seen)}, not {sorted(wanted)}"
        )
    for value in (
        quant.get("group_size"),
        (
            config.get("quantization_config", {})
            .get("config_groups", {})
            .get("group_0", {})
            .get("weights", {})
            .get("group_size")
        ),
    ):
        if value:
            group = int(value)
            break
    if not group:
        raise unittest.SkipTest("cannot determine the NVFP4 group size")
    # The global count comes from the model config: a staged shard can name only
    # part of the experts, and the destinations are sized for all of them.
    num_experts = int(
        config.get("num_experts", config.get("n_routed_experts", max(experts) + 1))
    )
    return num_experts, hidden, intermediate, group


@contextmanager
def _timed(label, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    yield
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"{label}: {time.perf_counter() - start:.3f} s")


if __name__ == "__main__":
    unittest.main()
