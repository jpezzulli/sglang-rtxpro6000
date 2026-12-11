"""CPU-only checks for the warm-start cache of SM12x packed expert-scale containers.

The cache stores one packed layer's host payload (blob, descriptor, the two metadata
tables) beside the identity that produced it, and restores it into a container without
re-encoding.  What these checks pin, none of which a faster cache may relax:

* the *round trip*: a restored container holds the stored bytes verbatim and expands
  back to the donor's prepared scales byte-exactly -- including a raw matrix and the
  escape-seam bytes -- the same proof a fresh pack is held to;
* the *misses*: an absent file, a stale identity, a bumped format, a corrupted
  payload, a corrupted header and a truncated publication all answer None rather than
  a wrong container or an exception;
* the *publication*: a writer that fails between the first byte and the rename leaves
  the previous, still-valid cache in place, and a crash before the rename leaves only
  a temp file, which a reader never opens;
* the *startup seam*: the runner's ``_pack_scales`` entry point -- where a launch that
  named the cache consults it immediately before the encode -- bypasses the packer
  entirely on a warm hit (and only says "encode skipped" after the load's own proofs
  accepted the restored bytes), falls back to the unchanged encode on a corrupt or
  stale entry, digests the real registered parameter shapes including the 0-D FP32
  input-quant scalars a ModelOpt layer carries, survives a store the filesystem
  refuses as one warning line with the packed layer still serving, and with the
  environment opt-in unset takes no branch into the cache at all and leaves
  allocation ownership exactly as before.

Disk throughput and restore timing are measured against this same code on the
candidate box; nothing here claims a boot time.
"""

import json
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

RUNTIME_IMPORT_ERROR = None
try:
    from sglang.srt.layers.moe.moe_runner import flashinfer_sm12x_nvfp4 as sm12x
    from sglang.srt.layers.moe.moe_runner import sm12x_csf as csf
    from sglang.srt.layers.moe.moe_runner import sm12x_csf_cache as cache
except Exception as error:  # pragma: no cover - an incomplete dev environment
    csf = cache = sm12x = None
    RUNTIME_IMPORT_ERROR = error

needs_runtime = pytest.mark.skipif(
    csf is None, reason=f"sglang.srt is not importable: {RUNTIME_IMPORT_ERROR}"
)

GEOM = None
if csf is not None:
    GEOM = csf.ScaleGeometry(experts=2, hidden_size=512, intermediate_size=512)

IDENTITY = dict(
    checkpoint="0123456789abcdef0123456789abcdef",
    revision="rev-a",
    quantization="modelopt_fp4",
    selector=csf.PACKED_SCALE_SELECTOR if csf is not None else "x",
    tp_size="1",
    experts="2",
    hidden_size="512",
    intermediate_size="512",
)


class _Runner:
    """Stand-in for the model runner that owns a load's canonical scale scratch."""


def _matrix(rng, n, raw, escape):
    if raw:  # flat over the whole byte space: no 15-wide window covers it
        return rng.integers(0, 256, size=n, dtype=np.uint8)
    base = int(rng.integers(0, 242))
    out = (base + rng.integers(0, csf.SPAN, size=n)).astype(np.uint8)
    esc = np.flatnonzero(rng.random(n) < escape)
    # every other escaping byte is a seam pattern a window can never name, so the
    # literal stream of every fixture carries the non-canonical E4M3 bits
    out[esc] = np.where(esc % 2 == 0, 0x7F, 0xFF)
    return out


def prepared(rng, raw=(), escape=0.06, shape=GEOM):
    """Donor-layout prepared scale tensors: windowed bytes, escapes, optional raw rows."""
    shape13, shape2 = shape.prepared_shape13(), shape.prepared_shape2()
    w13, w2 = np.zeros(shape13, np.uint8), np.zeros(shape2, np.uint8)
    half = shape13[1] // 2
    for expert in range(shape.experts):
        for kind in (csf.KIND_GATE, csf.KIND_UP):
            src = _matrix(rng, shape.n13, (expert, kind) in raw, escape)
            w13[expert, kind * half : (kind + 1) * half] = src.reshape(half, shape13[2])
        src = _matrix(rng, shape.n2, (expert, csf.KIND_DOWN) in raw, escape)
        w2[expert] = src.reshape(shape2[1], shape2[2])
    return torch.from_numpy(w13), torch.from_numpy(w2)


def restore_layer(store, tag, identity, owner=None):
    """Restore inside a runner scope, the way a weight load does."""
    with csf.scale_scratch_owner(owner or _Runner()):
        return store.restore(tag, identity, torch.device("cpu"))


def pack_layer(w13, w2, owner):
    """Pack one layer the way a weight load does: inside the runner that owns the scratch."""
    with csf.scale_scratch_owner(owner):
        return csf.Sm12xCompressedScales.pack(
            geom=GEOM,
            w13_sf=w13.view(torch.uint8),
            w2_sf=w2.view(torch.uint8),
            device=torch.device("cpu"),
        )


def payload_of(scales):
    """The four sections as bytes -- the comparison a round trip must pass without
    reference to how the cache parsed its file."""
    return {name: arr.tobytes() for name, arr in cache.host_payload(scales).items()}


def retamper(path, mutate):
    """Rewrite a stored header (and optionally the body) through the module's own
    digest scheme -- the edits stay digest-valid, so what a restore then sees is
    exactly the reviewer's probe: bytes that hash right and must still miss."""
    raw = path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_len])
    body = bytearray(raw[8 + header_len :])
    mutate(header, body)
    header.pop("header_sha256", None)
    header["payload_sha256"] = hashlib.sha256(bytes(body)).hexdigest()
    mid = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    header["header_sha256"] = hashlib.sha256(mid).hexdigest()
    raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(body))


# --- the round trip ---------------------------------------------------------------
@needs_runtime
def test_restore_is_the_stored_container_and_expands_byte_exactly(tmp_path):
    rng = np.random.default_rng(7)
    w13, w2 = prepared(rng, raw=((0, csf.KIND_DOWN),))
    original = pack_layer(w13, w2, _Runner())
    assert original is not None and original.stats["raw_entries"] == 1
    stored = payload_of(original)

    entry = cache.PackedScaleCache(tmp_path).store("layer24", IDENTITY, original)
    assert entry.is_file()

    restored = restore_layer(cache.PackedScaleCache(tmp_path), "layer24", IDENTITY)
    assert restored is not None
    assert payload_of(restored) == stored
    assert restored.regions == {k: int(v) for k, v in original.regions.items()}
    assert restored.stats["literal_bytes"] == original.stats["literal_bytes"]
    assert restored.stats["raw_entries"] == 1
    assert restored.geom == original.geom
    # the caller's own proof, run on a hit exactly as it runs on a fresh pack: the
    # cache replaces the encode, never the verification
    assert restored.dispatch_check(csf.CSF_LAUNCH) is None
    restored.expand_into(verify_against=(w13.view(torch.uint8), w2.view(torch.uint8)))


# --- the reviewer's probes: digest-valid data that must miss, and miss clean -------
@needs_runtime
def test_store_refuses_an_identity_that_lies_about_geometry(tmp_path):
    scales = pack_layer(*prepared(np.random.default_rng(37)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    for field in ("experts", "hidden_size", "intermediate_size"):
        with pytest.raises(ValueError):
            store.store("layer24", dict(IDENTITY, **{field: "4096"}), scales)
    without = {k: v for k, v in IDENTITY.items() if k not in cache._GEOMETRY_KEYS}
    with pytest.raises(ValueError):
        store.store("layer24", without, scales)  # the geometry must be written down
    assert not any(p.name.endswith(".csfw") for p in tmp_path.iterdir())


def _raw_offset_case(h, body):
    at = h["sizes"][0] + h["sizes"][1] + (1 * csf.META_WORDS + csf.META_RAW) * 4
    body[at : at + 4] = (h["regions"]["tail"] + 4).to_bytes(4, "little")


def _bump_desc_word(h, body, kind, word, delta=csf.ALIGN):
    at = h["sizes"][0] + (kind * csf.DESC_WORDS + word) * 4  # (expert 0, `kind`)
    value = int.from_bytes(bytes(body[at : at + 4]), "little")
    body[at : at + 4] = (value + delta).to_bytes(4, "little")


def _set_desc_word(h, body, expert, kind, word, value):
    at = h["sizes"][0] + ((3 * expert + kind) * csf.DESC_WORDS + word) * 4
    body[at : at + 4] = (value & 0xFFFFFFFF).to_bytes(4, "little")


@needs_runtime
def test_digest_valid_inconsistencies_miss_without_touching_the_scratch(tmp_path):
    scales = pack_layer(
        *prepared(np.random.default_rng(41), raw=((1, csf.KIND_DOWN),)), _Runner()
    )
    store = cache.PackedScaleCache(tmp_path)
    cases = {
        # the reviewer's probe: a two-expert payload claimed as three-expert
        "stolen geometry": lambda h, b: h.__setitem__("geometry", [3, 512, 512]),
        # a descriptor size traded into the blob: sum intact, payload hash intact,
        # neither section is the size the geometry fixes for it
        "bad section size": lambda h, b: h.__setitem__(
            "sizes", [h["sizes"][0] + 20, h["sizes"][1] - 20, *h["sizes"][2:]]
        ),
        # one encoded matrix's code offset moved one alignment unit off the stride
        # (the packer's own host invariant, kept from the accepted round)
        "non-uniform strides": lambda h, b: _bump_desc_word(h, b, csf.KIND_GATE, 0),
        # a raw slab that points past the end of everything
        "raw offset out of range": _raw_offset_case,
        # statistics that are not the plain numbers the contract demands
        "stats are not numbers": lambda h, b: h["stats"].__setitem__(
            "literal_bytes", [1]
        ),
        # writer/reader agreement on report fields: drop one the reader must have
        "stats field missing": lambda h, b: h["stats"].pop("raw_entries"),
    }
    for reason, mutate in cases.items():
        path = store.store("layer24", IDENTITY, scales)
        retamper(path, mutate)
        owner = _Runner()
        with csf.scale_scratch_owner(owner):
            assert restore_layer(store, "layer24", IDENTITY, owner) is None, reason
            # a miss must not claim the load's canonical scale scratch on its way out
            assert getattr(owner, csf.SCALE_SCRATCH_ATTR, None) is None, reason


@needs_runtime
def test_an_oversized_body_misses_before_it_is_read_or_hashed(tmp_path, monkeypatch):
    scales = pack_layer(*prepared(np.random.default_rng(53)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    path = store.store("layer24", IDENTITY, scales)
    complete = path.stat().st_size
    import os as _os

    _os.truncate(path, 64 << 30)  # a sparse monster: fstat says 64 GiB of "payload"
    reads = []
    real_open = open

    class Guard:
        def __init__(self, fh):
            self.fh = fh

        def read(self, n=-1):
            reads.append(n)
            return self.fh.read(min(n, 1 << 20) if n and n > 0 else n)

        def fileno(self):
            return self.fh.fileno()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self.fh.__exit__(*exc)

    monkeypatch.setattr(
        cache,
        "open",
        lambda p, mode="rb", **k: Guard(real_open(p, mode, **k)),
        raising=False,
    )  # a module global shadows the builtin ``open`` for the restore's lookup
    try:
        assert restore_layer(store, "layer24", IDENTITY) is None
    finally:
        monkeypatch.undo()
    # the bound is arithmetic off ``fstat``: no read was even asked for more than a
    # header's worth, so the 64 GiB body was neither read nor hashed
    assert reads and max(reads) <= cache._MAX_HEADER_BYTES
    _os.truncate(path, complete)
    assert restore_layer(store, "layer24", IDENTITY) is not None


@needs_runtime
def test_fallback_after_a_bad_entry_releases_its_scratch(tmp_path):
    scales = pack_layer(*prepared(np.random.default_rng(43)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    path = store.store("layer24", IDENTITY, scales)
    retamper(path, lambda h, b: h.__setitem__("sizes", [x + 1 for x in h["sizes"]]))
    owner = _Runner()
    with csf.scale_scratch_owner(owner):
        assert restore_layer(store, "layer24", IDENTITY, owner) is None
        packed = pack_layer(*prepared(np.random.default_rng(47)), owner)
        packed.release_scratch()  # the fallback load proved it needs no scratch
    assert not hasattr(owner, csf.SCALE_SCRATCH_ATTR)  # so the owner scope gave it back


@needs_runtime
def test_absent_cache_is_a_clean_miss(tmp_path):
    store = cache.PackedScaleCache(tmp_path)
    assert restore_layer(store, "layer24", IDENTITY) is None


@needs_runtime
def test_stale_identity_is_a_clean_miss(tmp_path):
    scales = pack_layer(*prepared(np.random.default_rng(11)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    store.store("layer24", IDENTITY, scales)
    for field, value in (
        ("revision", "rev-b"),  # same path, newer weights
        ("checkpoint", "deadbeef"),  # same revision, different digest
        ("selector", csf.PREPARED_SCALE_SELECTOR),  # different preparation layout
        ("tp_size", "2"),
        ("experts", "3"),  # identity geometry disagreeing with the container
    ):
        stale = dict(IDENTITY, **{field: value})
        assert restore_layer(store, "layer24", stale) is None
    assert restore_layer(store, "layer24", IDENTITY) is not None


@needs_runtime
def test_incompatible_format_is_a_clean_miss(tmp_path):
    scales = pack_layer(*prepared(np.random.default_rng(13)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    path = store.store("layer24", IDENTITY, scales)
    bumped = path.read_bytes().replace(b'"version":1', b'"version":2', 1)
    assert bumped != path.read_bytes()
    path.write_bytes(bumped)
    assert restore_layer(store, "layer24", IDENTITY) is None


@needs_runtime
def test_payload_corruption_is_a_clean_miss(tmp_path):
    scales = pack_layer(*prepared(np.random.default_rng(17)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    path = store.store("layer24", IDENTITY, scales)
    raw = bytearray(path.read_bytes())
    header_len = int.from_bytes(raw[:8], "little")
    raw[header_len + 8 + 4096] ^= 0x01  # one bit, inside the code streams
    path.write_bytes(bytes(raw))
    assert restore_layer(store, "layer24", IDENTITY) is None


@needs_runtime
def test_header_corruption_is_a_clean_miss(tmp_path):
    scales = pack_layer(*prepared(np.random.default_rng(19)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    path = store.store("layer24", IDENTITY, scales)
    raw = bytearray(path.read_bytes())
    raw[40] ^= 0x01  # inside the JSON header; the header digest covers the digest
    path.write_bytes(bytes(raw))
    assert restore_layer(store, "layer24", IDENTITY) is None


@needs_runtime
def test_incomplete_publication_is_a_clean_miss(tmp_path):
    scales = pack_layer(*prepared(np.random.default_rng(23)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    path = store.store("layer24", IDENTITY, scales)
    complete = path.read_bytes()
    # a short final file (whatever wrote it) is a miss, not a partial hit...
    path.write_bytes(complete[: len(complete) // 2])
    assert restore_layer(store, "layer24", IDENTITY) is None
    # ...and a temp file left by a writer that died before its rename is invisible:
    # the reader still serves the complete file, and never opens the stray.
    path.write_bytes(complete)
    (path.parent / f".{path.name}.99-abc").write_bytes(b"garbage")
    assert restore_layer(store, "layer24", IDENTITY) is not None


# --- what the qualified writer actually emits, proved against the kernel's own
# --- literal-index arithmetic (in tests, never as a startup gate) ------------------
def _kernel_address_decode(desc, blob, geom):
    """Rebuild every prepared matrix the way the packed kernel addresses it.

    Consumption order is the stored stream order (low nibble first); a code < 15
    returns ``base + code``; an escape returns the literal at
    ``esc_off + anchors[p // 256] + rels[p // 32] + rank_in_group`` -- the uint16
    block anchor and uint8 group-relative start read from the descriptor's own
    offsets, the very streams the csf staging indexes and the CPU expander's cumsum
    ignores.  A raw matrix is fetched whole through the descriptor's base address,
    in physical order.  ``desc`` is ``(E, 3, 5)`` uint32, ``blob`` raw bytes, and
    ``host`` maps destination row to the matrix's stored-order source bytes.
    """
    out = {}
    for expert in range(geom.experts):
        for kind, w13 in (
            (csf.KIND_GATE, True),
            (csf.KIND_UP, True),
            (csf.KIND_DOWN, False),
        ):
            # destination rows number independently per slab: ``2e+kind`` in w13,
            # ``e`` in w2 -- the kernel address is ``(w13 slab, row)``
            row = (w13, 2 * expert + kind if w13 else expert)
            words = desc[expert, kind]
            n = geom.matrix_bytes(w13)
            if (int(words[4]) >> 8) & 0xF == csf.FMT_RAW:  # noqa: SLF001
                at = int(words[0])  # the raw slab address
                out[row] = np.frombuffer(blob[at : at + n], np.uint8)
                continue
            base = int(words[4]) & 0xFF
            codes = np.frombuffer(blob, np.uint8, n // 2, offset=int(words[0]))
            lo, hi = (codes & 0xF).astype(np.int64), (codes >> 4).astype(np.int64)
            pos = np.stack((lo, hi), axis=1).reshape(-1)  # low nibble first, in order
            anchors = np.frombuffer(
                blob, "<u2", n // csf.BLOCK, offset=int(words[2])
            ).astype(np.int64)
            rels = np.frombuffer(
                blob, np.uint8, n // csf.GROUP, offset=int(words[3])
            ).astype(np.int64)
            escape = pos == csf.ESC
            ranks = (escape.reshape(-1, csf.GROUP).cumsum(axis=1) - 1).reshape(
                -1
            )  # lane rank inside the 32-scale group
            absolute = (
                np.repeat(anchors, csf.BLOCK)[:n]  # uint16 anchor per 256-scale block
                + np.repeat(rels, csf.GROUP)[:n]  # uint8 relative start per group
                + ranks[:n]
            )
            literals = np.frombuffer(
                blob, np.uint8, int(words[4]) >> 16, offset=int(words[1])
            )
            out[row] = np.where(escape, literals[absolute], (base + pos) & 0xFF).astype(
                np.uint8
            )
    return out


@needs_runtime
def test_restored_sections_serve_the_kernels_own_literal_index_arithmetic(tmp_path):
    rng = np.random.default_rng(59)
    w13, w2 = prepared(
        rng, raw=((1, csf.KIND_DOWN),)
    )  # both projections encoded, one raw
    scales = pack_layer(w13, w2, _Runner())
    store = cache.PackedScaleCache(tmp_path)
    store.store("layer24", IDENTITY, scales)
    restored = restore_layer(store, "layer24", IDENTITY)
    assert restored is not None
    sections = cache.host_payload(restored)
    assert sections["blob"].tobytes() == cache.host_payload(scales)["blob"].tobytes()
    blob = sections["blob"].tobytes()
    desc = sections["desc"].reshape(GEOM.experts, 3, csf.DESC_WORDS)
    # the host matrices the container was packed FROM, in stored (consumption) order
    host13 = w13.view(torch.uint8).numpy().reshape(GEOM.experts, 2, GEOM.n13)
    host2 = w2.view(torch.uint8).numpy().reshape(GEOM.experts, GEOM.n2)
    host = {
        (True, 2 * e + k): csf.torder_bytes(host13[e, k])
        for e in range(GEOM.experts)
        for k in (csf.KIND_GATE, csf.KIND_UP)
    }
    host.update({(False, e): host2[e] for e in range(GEOM.experts)})
    decoded = _kernel_address_decode(np.asarray(desc), blob, GEOM)
    assert len(decoded) == GEOM.experts * 3
    for row, matrix in decoded.items():
        assert np.array_equal(
            matrix, host[row]
        ), f"row {row} does not decode byte-exactly"
    # the raw entry specifically: fetched whole through the descriptor's base word
    assert np.array_equal(
        decoded[(False, 1)],
        np.frombuffer(
            blob,
            np.uint8,
            GEOM.n2,
            offset=int(desc[1, csf.KIND_DOWN, 0]),
        ),
    )


@needs_runtime
def test_restored_descriptor_relies_on_the_trusted_writer(tmp_path):
    """Re-sign a changed descriptor to show the scope of the checks.

    The file tests cover the descriptor checksum. The prepared-byte proof
    reconstructs scale values with offsets derived from the encoded data.
    """
    scales = pack_layer(*prepared(np.random.default_rng(61)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    path = store.store("layer24", IDENTITY, scales)
    retamper(
        path,
        lambda h, b: _set_desc_word(
            h, b, 0, csf.KIND_GATE, 2, h["regions"]["tail"] + 8192
        ),
    )
    restored = restore_layer(store, "layer24", IDENTITY)
    assert restored is not None  # schema and digests hold; semantics are not gated
    w13, w2 = prepared(np.random.default_rng(61))
    # the startup proof runs on the rebuilt container exactly as on a fresh pack --
    # it recomputes escape ranks, so a re-signed *pointer* stream still expands
    # byte-exactly, and what protects the kernel's own addressing is this module's
    # test suite, not a per-boot scan
    restored.expand_into(verify_against=(w13.view(torch.uint8), w2.view(torch.uint8)))
    # and the cache served EXACTLY the bytes the (re-signed) writer put on disk:
    # one descriptor word differs from the fresh pack, nothing else moved
    fresh, served = cache.host_payload(scales), cache.host_payload(restored)
    assert fresh["blob"].tobytes() == served["blob"].tobytes()
    assert fresh["meta13"].tobytes() == served["meta13"].tobytes()
    word = (
        csf.KIND_GATE * csf.DESC_WORDS + 2
    ) * 4  # the anchor word of (expert 0, gate)
    moved = {
        i - word
        for i, (a, b) in enumerate(
            zip(fresh["desc"].tobytes(), served["desc"].tobytes())
        )
        if a != b
    }
    assert moved and moved <= {0, 1, 2, 3}  # only the tampered word, as re-signed


# --- the writer -------------------------------------------------------------------
@needs_runtime
def test_a_failed_writer_leaves_the_existing_cache_serving(tmp_path, monkeypatch):
    first = pack_layer(*prepared(np.random.default_rng(29)), _Runner())
    store = cache.PackedScaleCache(tmp_path)
    store.store("layer24", IDENTITY, first)
    wanted = payload_of(first)

    def die(_fd):
        raise OSError("simulated crash in the publication window")

    # fail after the bytes are written but before the rename: the temp is discarded
    # and the final name is never opened for writing
    monkeypatch.setattr(cache.os, "fsync", die)
    second = pack_layer(*prepared(np.random.default_rng(31)), _Runner())
    with pytest.raises(OSError):
        store.store("layer24", IDENTITY, second)
    monkeypatch.undo()
    assert not any(p.name.startswith(".") for p in tmp_path.iterdir())
    assert payload_of(restore_layer(store, "layer24", IDENTITY)) == wanted


# --- the startup seam: the runner's own entry into the cache ------------------------
# ``Sm12xNvfp4Experts._pack_scales`` is where a packed load consults the cache, one
# statement before the encode it can replace.  These call it directly -- no CUDA, no
# flashinfer, a bare object as the donor runner, which keeps (rather than releases)
# the scratch exactly as an unqualified package does -- because what is under test is
# the branch, not the kernel.
def seam_request(w13, w2, layer_id=24):
    """The triple the quantization layer hands the runner, built from the fixture bytes."""
    return cache.layer_cache_request(
        geometry=GEOM,
        layer_id=layer_id,
        model_path="/models/qualified-flash-next",
        quantization="modelopt_fp4",
        tp_size=1,
        rank=0,
        moe_tp_rank=0,
        scale_params=(w13, w2),
    )


def seam_pack(scale_cache, w13, w2, owner):
    """One layer's postprocess, the way a weight load runs it: inside the owner scope."""
    experts = sm12x.Sm12xNvfp4Experts(runner=object())
    with csf.scale_scratch_owner(owner):
        declined = experts._pack_scales(
            {"w1_scale": w13, "w2_scale": w2},
            geometry=GEOM,
            device=torch.device("cpu"),
            scale_cache=scale_cache,
        )
    assert declined is None
    assert experts.scales is not None
    return experts


@needs_runtime
def test_the_seam_skips_the_encode_on_a_warm_hit(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setenv(cache.PACKED_SCALE_CACHE_ENV, str(tmp_path))
    w13, w2 = prepared(np.random.default_rng(71), raw=((0, csf.KIND_DOWN),))
    request = seam_request(w13, w2)

    cold = seam_pack(request, w13, w2, _Runner())  # pass A: encode, prove, publish
    entries = list(tmp_path.glob("*.csfw"))
    assert (
        len(entries) == 1 and entries[0].read_bytes()
    )  # the store completed atomically

    def boom(*args, **kwargs):
        raise AssertionError("a warm hit must not reach the encode")

    monkeypatch.setattr(sm12x.Sm12xCompressedScales, "pack", staticmethod(boom))
    caplog.set_level(
        logging.INFO, logger="sglang.srt.layers.moe.moe_runner.flashinfer_sm12x_nvfp4"
    )
    warm = seam_pack(
        seam_request(w13, w2), w13, w2, _Runner()
    )  # pass B: no pack callable
    assert warm.scales is not None
    assert payload_of(warm.scales) == payload_of(cold.scales)
    assert not list(tmp_path.glob("*.csfw.*"))  # a hit never rewrites the entry
    assert "encode skipped" in caplog.text  # and the boot says so, once per layer


@needs_runtime
def test_a_real_layer_identity_digests_the_registered_0d_fp32_scales(
    tmp_path, monkeypatch
):
    """The registered ``*_input_scale_quant``/``*_weight_scale_2`` a ModelOpt layer
    carries are 0-D FP32, and a 0-D tensor has no last dimension for a float-to-byte
    view: an identity built over the real parameter shapes must digest, address, and
    serve warm on both cold and warm boots, not only over block-scale arrays."""
    monkeypatch.setenv(cache.PACKED_SCALE_CACHE_ENV, str(tmp_path))
    w13, w2 = prepared(np.random.default_rng(91))
    real_params = (
        w13,
        w2,
        torch.tensor(0.019607843831169605),  # w13_weight_scale_2, one FP32 scalar
        torch.tensor(0.02222222276031971),
        torch.tensor(51.0),  # w13_input_scale_quant, the reciprocal
        torch.tensor(45.0),
    )
    request = cache.layer_cache_request(
        geometry=GEOM,
        layer_id=24,
        model_path="/models/qualified-flash-next",
        quantization="modelopt_fp4",
        tp_size=1,
        rank=0,
        moe_tp_rank=0,
        scale_params=real_params,
    )
    seam_pack(request, w13, w2, _Runner())  # cold: digests, packs, stores

    def boom(*args, **kwargs):
        raise AssertionError("the 0-D-bearing identity did not reach the warm path")

    nudge = list(real_params)

    def same_request(params):
        return cache.layer_cache_request(
            geometry=GEOM,
            layer_id=24,
            model_path="/models/qualified-flash-next",
            quantization="modelopt_fp4",
            tp_size=1,
            rank=0,
            moe_tp_rank=0,
            scale_params=params,
        )

    # the warm boot re-derives the identity from the same registered bytes: same file
    with monkeypatch.context() as mp:
        mp.setattr(sm12x.Sm12xCompressedScales, "pack", staticmethod(boom))
        assert (
            seam_pack(same_request(real_params), w13, w2, _Runner()).scales is not None
        )
    # and a nudge to one 0-D scalar moves the digest: the shapes a real layer carries
    # bind content on the miss side of the same seam, not just the hit side
    nudge[2] = torch.tensor(
        0.0197
    )  # differs in FP32, not just past the last float64 digit
    assert same_request(nudge)[2]["checkpoint"] != request[2]["checkpoint"]


@needs_runtime
def test_a_store_the_filesystem_refuses_does_not_take_the_boot_down(
    tmp_path, monkeypatch, caplog
):
    """A verified pack whose publication hits a permission/ENOSPC/EDQUOT answer keeps
    serving from the in-memory container: the cache is rebuildable bytes, not a boot
    dependency. Only the OSError family is swallowed here, and the failed store leaves
    no half-written entry behind."""
    import logging

    monkeypatch.setenv(cache.PACKED_SCALE_CACHE_ENV, str(tmp_path))
    w13, w2 = prepared(np.random.default_rng(97))

    def die(src, dst, *args, **kwargs):
        raise OSError(30, "Read-only file system")

    def boom(*args, **kwargs):
        raise AssertionError("the retry must still be able to publish the entry")

    caplog.set_level(
        logging.WARNING,
        logger="sglang.srt.layers.moe.moe_runner.flashinfer_sm12x_nvfp4",
    )
    with monkeypatch.context() as mp:
        mp.setattr(cache.os, "replace", die)
        cold = seam_pack(seam_request(w13, w2), w13, w2, _Runner())
    assert (
        cold.scales is not None and cold.scales.blob.numel() > 0
    )  # the load booted anyway
    assert not list(tmp_path.glob("*.csfw")) and not [
        p for p in tmp_path.iterdir() if p.name.startswith(".")
    ]
    assert "could not store" in caplog.text
    seam_pack(seam_request(w13, w2), w13, w2, _Runner())  # a writable retry publishes
    assert len(list(tmp_path.glob("*.csfw"))) == 1
    with monkeypatch.context() as mp:
        mp.setattr(sm12x.Sm12xCompressedScales, "pack", staticmethod(boom))
        assert seam_pack(seam_request(w13, w2), w13, w2, _Runner()).scales is not None


@needs_runtime
def test_a_warm_hit_publishes_and_releases_scratch_exactly_as_a_pack(
    tmp_path, monkeypatch
):
    """The covered route on the hit path: restore claims the canonical scratch, the
    byte-exact check is its last reader, and the layer gives it back inside the load --
    the same release, and the same stand-in views, a fresh packed layer takes."""
    monkeypatch.setenv(cache.PACKED_SCALE_CACHE_ENV, str(tmp_path))
    w13, w2 = prepared(np.random.default_rng(89))
    seam_pack(seam_request(w13, w2), w13, w2, _Runner())  # publish with a plain pack

    covering = SimpleNamespace(_packed_modular_always=lambda hidden: True)
    experts = sm12x.Sm12xNvfp4Experts(runner=covering)
    owner = _Runner()
    with csf.scale_scratch_owner(owner):
        declined = experts._pack_scales(
            {"w1_scale": w13, "w2_scale": w2},
            geometry=GEOM,
            device=torch.device("cpu"),
            scale_cache=seam_request(w13, w2),
        )
        assert declined is None
        assert (
            experts.scales.scratch is None
        )  # released inside the load, as a pack does
        assert (
            experts.scales.views[True].numel() == 16
        )  # the placeholder, not the scratch
    assert not hasattr(
        owner, csf.SCALE_SCRATCH_ATTR
    )  # the scope gave the allocation back


@needs_runtime
def test_the_seam_falls_back_to_the_encode_on_a_bad_or_stale_entry(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(cache.PACKED_SCALE_CACHE_ENV, str(tmp_path))
    w13, w2 = prepared(np.random.default_rng(73))
    seam_pack(seam_request(w13, w2), w13, w2, _Runner())

    entry = next(iter(tmp_path.glob("*.csfw")))
    first = entry.read_bytes()
    raw = bytearray(first)
    header_len = int.from_bytes(raw[:8], "little")
    raw[
        header_len + 8 + 100
    ] ^= 0x01  # one bit inside the code streams: digest-valid? no
    entry.write_bytes(bytes(raw))
    seam_pack(seam_request(w13, w2), w13, w2, _Runner())  # encode ran, and republished

    # the entry whole -- the proof is that the very next load hits without encoding
    def boom(*args, **kwargs):
        raise AssertionError("the repaired entry was not served warm")

    with monkeypatch.context() as mp:
        # the encode is unreachable here: only a hit can serve this call
        mp.setattr(sm12x.Sm12xCompressedScales, "pack", staticmethod(boom))
        assert seam_pack(seam_request(w13, w2), w13, w2, _Runner()).scales is not None

    # a stale identity -- same directory, different loaded scale bytes -- is a miss,
    # not a reuse: the layer packs, and the old entry stays for the load that made it
    w13b, w2b = prepared(np.random.default_rng(79))
    seam_pack(seam_request(w13b, w2b), w13b, w2b, _Runner())
    assert len(list(tmp_path.glob("*.csfw"))) == 2

    # and the old entry still serves its own load: the changed bytes addressed a
    # different file, they did not damage this one
    with monkeypatch.context() as mp:
        mp.setattr(sm12x.Sm12xCompressedScales, "pack", staticmethod(boom))
        assert seam_pack(seam_request(w13, w2), w13, w2, _Runner()).scales is not None


@needs_runtime
def test_the_seam_off_takes_no_branch_into_the_cache(tmp_path, monkeypatch):
    monkeypatch.delenv(cache.PACKED_SCALE_CACHE_ENV, raising=False)
    assert (
        seam_request(
            torch.zeros(1, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)
        )
        is None
    )
    w13, w2 = prepared(np.random.default_rng(83))
    owner = _Runner()
    packed = seam_pack(
        None, w13, w2, owner
    )  # the unchanged path: encode, claim, retain
    assert packed.scales.scratch is not None  # ownership exactly as before the cache
    assert not tmp_path.exists() or not list(tmp_path.iterdir())  # no cache was opened
