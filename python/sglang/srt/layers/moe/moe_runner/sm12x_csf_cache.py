"""Warm-start disk cache for SM12x packed expert-scale containers.

The packer in :mod:`.sm12x_csf` is a host numpy encode run once per layer at weight
postprocessing, and the bytes it produces -- the blob, the descriptor and the two
metadata tables -- are exactly what a warm start needs to hand back: the container's
device tensors are those bytes on the device and nothing else.  This module stores one
packed layer's host payload next to the identity that made it and restores it into a
:class:`~.sm12x_csf.Sm12xCompressedScales` without re-encoding.

Scope and rules, all lifted from the packaging this serves:

* **Byte-exact.**  A restored container holds the stored bytes verbatim; the caller's
  load-time proof (``dispatch_check`` + ``expand_into(verify_against=...)`` against the
  donor's prepared scales) runs identically on a cache hit -- the cache replaces the
  *encode*, never the *verification*.
* **Scoped identity.**  A file is addressed by a caller-supplied tag and a canonical
  identity mapping, which must carry the geometry it was built for
  (``scale_identity`` writes the fields; ``store`` refuses a container that disagrees
  with them).  The identity and the geometry are written inside the file and required
  to agree with each other and with the payload's arithmetic on both sides of the
  round trip, so a cache built for another checkpoint or layout is a clean miss,
  never a wrong reuse.
* **Crash-safe publication.**  A store writes a fresh temp file, fsyncs it, and renames
  it over the final name; the directory is fsynced after.  A reader only ever opens
  the final name, so a crash between the first byte and the rename -- or a second
  writer that dies mid-store -- leaves the previous cache intact and the new bytes
  invisible.
* **Safe miss, no residue.** Missing files, bad digests, stale identities,
  incompatible versions, and inconsistent checked sizes or strides miss before the
  loader claims scale scratch. The file must come from a trusted writer. The
  checksums protect its stored descriptor and index bytes, and the startup expansion
  checks the decoded scale values. Each check covers a different part of the data.
  Scratch ownership and device upload failures propagate as they do for a fresh pack.

No executable serialization: the payload is raw little-endian bytes of the four
sections, the header is a canonical JSON block prefixed by its length, and integrity
is SHA-256 over the header block and the payload, taken separately.  Scratch (temp
files, the benchmark's fixtures) lives outside the stored payload.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import torch

from sglang.srt.layers.moe.moe_runner import sm12x_csf as csf

logger = logging.getLogger(__name__)

#: The one opt-in the warm start needs, read per weight load by
#: :func:`layer_cache_request`: the directory packed containers are addressed in.
#: Unset -- the default, and every launch that did not ask -- and no cache file is
#: opened, read or written: the packed selector encodes each layer as it always did.
#: It is deliberately an environment name and not a server argument: the cache holds
#: derived bytes a restart can always rebuild, and the launch that owns world state
#: should not gain a flag for it.
PACKED_SCALE_CACHE_ENV = "SGLANG_SM12X_PACKED_SCALE_CACHE"

#: Bump on any change to the header layout, the section order or the encode rules the
#: stored bytes came from; a file answering a different magic is refused, not migrated.
CACHE_MAGIC = "SM12X-CSF-1"
CACHE_VERSION = 1

#: ``tag`` becomes one path component, so it is validated rather than sanitised.
_TAG = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")

_SECTIONS = ("blob", "desc", "meta13", "meta2")

#: A header is read before any geometry is trusted, so it is bounded absolutely; the
#: body is then bounded by the geometry the (verified) header declares.
_MAX_HEADER_BYTES = 1 << 20

_GEOMETRY_KEYS = ("experts", "hidden_size", "intermediate_size")

#: The report fields a writer must emit and ``report()`` reads; the reader refuses a
#: header missing any of them, so writer and reader agree on the metadata contract.
_REQUIRED_STATS = frozenset(
    (
        "matrices",
        "prepared_bytes",
        "code_bytes",
        "anchor_bytes",
        "rel_bytes",
        "literal_bytes",
        "raw_entries",
        "raw_matrix_bytes",
        "blob_bytes",
        "desc_bytes",
        "meta_bytes",
        "align_pad_bytes",
        "pack_seconds",
    )
)


class Inconsistent(Exception):
    """Digest-valid bytes that cannot describe a container of their own geometry."""


def canonical_identity(identity: Mapping[str, str]) -> bytes:
    """The one byte string an identity dict is addressed and verified by."""
    return json.dumps(
        {str(k): str(v) for k, v in identity.items()},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def scale_identity(
    *,
    checkpoint: str,
    revision: str,
    quantization: str,
    selector: str,
    tp_size: int,
    geometry: csf.ScaleGeometry,
) -> dict:
    """The identity this packaging requires a cache to carry, as plain strings.

    ``checkpoint`` is the caller's digest of the exact weights (path plus resolved
    revision, or the checkpoint's own checksum record), ``selector`` is the packed
    runner-backend name and ``tp_size`` is in the identity because a TP1 container is
    not a shard of anything else.  The three geometry fields are mandatory: a stored
    payload is only reusable by a load whose expected geometry matches it, and the
    identity is where that expectation is written down.
    """
    return {
        "checkpoint": str(checkpoint),
        "revision": str(revision),
        "quantization": str(quantization),
        "selector": str(selector),
        "tp_size": str(int(tp_size)),
        "experts": str(geometry.experts),
        "hidden_size": str(geometry.hidden_size),
        "intermediate_size": str(geometry.intermediate_size),
    }


def identity_geometry(identity: Mapping[str, str]) -> csf.ScaleGeometry:
    """The geometry a caller expects, read back out of the identity it supplies.

    ``store`` and ``restore`` both refuse an identity without it, so this parse is
    only asked about well-formed dictionaries; anything else is the caller's bug and
    raises rather than missing.
    """
    try:
        return csf.ScaleGeometry(
            experts=int(identity["experts"]),
            hidden_size=int(identity["hidden_size"]),
            intermediate_size=int(identity["intermediate_size"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"cache identity must carry the scale_geometry as string fields "
            f"{_GEOMETRY_KEYS!r} (build it with scale_identity): {error}"
        ) from error


def content_digest(tensors) -> str:
    """One sha256 over the exact bytes of the scale tensors the cache stands in for.

    This is the immutable-original-content half of a layer's identity: the digest is
    taken over the loaded bytes as they sit in the registered parameters, before this
    load's donor preparation reorders them, so a checkpoint whose scales changed in
    place under a stable path is a miss and a re-encode rather than a stale hit.
    Shape is folded in ahead of each tensor so a reshape of the same bytes is not the
    same digest.

    Flatten first, reinterpret second: the registered ``*_input_scale_quant`` are 0-D
    FP32, and a 0-D tensor has no last dimension for a float-to-byte view to widen,
    so ``view(torch.uint8)`` before the reshape raises on exactly the parameters a
    real ModelOpt layer carries.  The buffer is hashed where it lies (once moved to
    the host) rather than copied again by ``tobytes()``: these are the megabyte-scale
    block-slab bytes, and a second copy is memory the digest only ever reads once.
    """
    digest = hashlib.sha256()
    for tensor in tensors:
        flat = tensor.detach().reshape(-1).contiguous()
        if flat.device.type != "cpu":
            flat = flat.to("cpu")
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(flat.view(torch.uint8).numpy())
    return digest.hexdigest()


def layer_cache_request(
    *,
    geometry: csf.ScaleGeometry,
    layer_id,
    model_path,
    quantization: str,
    tp_size: int,
    rank: int,
    moe_tp_rank: int,
    scale_params: tuple,
) -> Optional[tuple]:
    """The warm-start request for one layer, or None when the launch did not ask.

    Returns ``(cache, tag, identity)`` -- the triple the runner seam consumes -- with
    the identity binding the exact loaded scale bytes (``content_digest`` of the
    layer's registered scale parameters, their global quantization multipliers
    included), the layer, this rank, the rank-local geometry and the codec, selector
    and packing ABI the bytes came from.  The digest goes in ``checkpoint``, the
    launch's model path in ``revision`` as provenance: an entry can only be reused by
    a load that can reproduce every byte it stores.  The caller has already asked the
    packed selector's own questions; this answers only whether a cache was named.
    """
    root = os.environ.get(PACKED_SCALE_CACHE_ENV, "").strip()
    if not root:
        return None
    identity = dict(
        scale_identity(
            checkpoint=content_digest(scale_params),
            revision=str(model_path),
            quantization=str(quantization),
            selector=csf.PACKED_SCALE_SELECTOR,
            tp_size=tp_size,
            geometry=geometry,
        ),
        layer=str(layer_id),
        rank=str(int(rank)),
        moe_tp_rank=str(int(moe_tp_rank)),
        abi=f"{CACHE_MAGIC}/{CACHE_VERSION}",
    )
    return (PackedScaleCache(root), f"l{layer_id}", identity)


def host_payload(scales: csf.Sm12xCompressedScales) -> dict:
    """The four byte sections of a packed layer, as host arrays, nothing else.

    Taken from the container's own tensors rather than the packer's locals so a cache
    hit and a fresh pack store byte-identical sections by construction.
    """
    return {
        "blob": scales.blob.detach().to("cpu", torch.uint8).numpy(),
        "desc": scales.desc.detach().to("cpu").numpy().astype("<u4"),
        "meta13": np.ascontiguousarray(scales.host_meta[True], dtype="<i4"),
        "meta2": np.ascontiguousarray(scales.host_meta[False], dtype="<i4"),
    }


class PackedScaleCache:
    """One directory of packed expert-scale containers, addressed by identity + tag."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    # -- addressing ---------------------------------------------------------------
    def path_for(self, tag: str, identity: Mapping[str, str]) -> Path:
        if not _TAG.match(tag):
            raise ValueError(
                f"cache tag must be a plain [A-Za-z0-9._-] name, got {tag!r}"
            )
        digest = hashlib.sha256(canonical_identity(identity)).hexdigest()[:24]
        return self.root / f"csf-{digest}-{tag}.csfw"

    # -- storing -------------------------------------------------------------------
    def store(
        self,
        tag: str,
        identity: Mapping[str, str],
        scales: csf.Sm12xCompressedScales,
        timing: Optional[dict] = None,
    ) -> Path:
        """Publish one packed layer atomically; returns the final path.

        The caller's identity must state the geometry of the container it ships --
        a mismatch is a caller bug and raises, where on restore the same discovery is
        a miss.  A failure anywhere before the rename leaves the file that was there,
        because this never opens the final name for writing; the temp file is always
        removed.
        """
        expected = identity_geometry(identity)
        if expected != scales.geom:
            raise ValueError(
                f"this cache entry's identity expects {expected} and cannot carry a "
                f"container packed for {scales.geom}"
            )
        path = self.path_for(tag, identity)
        self.root.mkdir(parents=True, exist_ok=True)
        payload = host_payload(scales)
        _validate_sections(scales.geom, payload, scales.regions)
        started = time.perf_counter()
        header, blob = self._encode(payload, identity, scales)
        wrote = time.perf_counter()
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(header)
                out.write(blob)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, path)
            self._sync_dir()
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        if timing is not None:
            timing["serialize_seconds"] = round(wrote - started, 6)
            timing["write_seconds"] = round(time.perf_counter() - wrote, 6)
            timing["bytes"] = len(header) + len(blob)
        return path

    def _encode(self, payload, identity, scales):
        header = {
            "magic": CACHE_MAGIC,
            "version": CACHE_VERSION,
            "identity": {str(k): str(v) for k, v in identity.items()},
            "geometry": [
                scales.geom.experts,
                scales.geom.hidden_size,
                scales.geom.intermediate_size,
            ],
            "sizes": [int(payload[name].nbytes) for name in _SECTIONS],
            "regions": {k: int(v) for k, v in scales.regions.items()},
            "stats": {
                k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                for k, v in scales.stats.items()
                if isinstance(v, (int, float, np.integer, np.floating))
            },
        }
        body = b"".join(
            payload[name].view(np.uint8).reshape(-1).tobytes() for name in _SECTIONS
        )
        header["payload_sha256"] = hashlib.sha256(body).hexdigest()
        raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
        header["header_sha256"] = hashlib.sha256(raw).hexdigest()
        raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return len(raw).to_bytes(8, "little") + raw, body

    def _sync_dir(self) -> None:
        fd = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    # -- restoring -------------------------------------------------------------------
    def restore(
        self,
        tag: str,
        identity: Mapping[str, str],
        device: torch.device,
        timing: Optional[dict] = None,
    ) -> Optional[csf.Sm12xCompressedScales]:
        """Read one container back, or None for every reason not to use this file.

        Every refusal logs one line and returns None: a warm cache that cannot prove
        itself is exactly a cold cache, and the caller packs as it would have.  The
        returned container still needs the caller's byte-exact verification against
        the donor's prepared scales -- this proves the *file*, not the *model* -- and
        it claims the load's canonical scale scratch, so it runs inside the same
        ``scale_scratch_owner`` scope a fresh pack requires.  Nothing is claimed until
        the payload has proved its own arithmetic on the host, so every miss path
        leaves the load's scratch state exactly as it found it.
        """
        expected = identity_geometry(identity)
        path = self.path_for(tag, identity)
        started = time.perf_counter()
        try:
            with open(path, "rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                prefix = stream.read(8)
                if len(prefix) != 8:
                    return self._miss(path, "shorter than a length prefix")
                (header_len,) = (int.from_bytes(prefix, "little"),)
                if not 32 <= header_len <= min(size - 8, _MAX_HEADER_BYTES):
                    return self._miss(path, "header length outside the file")
                raw = stream.read(header_len)
                if len(raw) != header_len:
                    return self._miss(path, "truncated header")
                # The packer publishes only a profitable container -- its reserved
                # bytes are strictly fewer than the scales they replace -- so a body
                # at or beyond the geometry's prepared slab is not a container at all,
                # however it digests.  Bound it from the fstat size *before* reading
                # or hashing: a sparse or bloated entry costs this miss one header.
                body_len = size - 8 - header_len
                if body_len >= expected.slab13() + expected.slab2():
                    return self._miss(
                        path,
                        f"{body_len} B body cannot be a container under {expected} "
                        "(the packer stores only smaller)",
                    )
                body = stream.read(body_len)
                if len(body) != body_len:
                    return self._miss(path, "truncated payload")
        except FileNotFoundError:
            return None
        except OSError as error:
            return self._miss(path, f"unreadable ({error})")
        if timing is not None:
            timing["read_seconds"] = round(time.perf_counter() - started, 6)
        verified = time.perf_counter()
        header = self._verify_header(raw, body, identity, expected)
        if header is None:
            return self._miss(path, "header failed its identity or digest check")
        if timing is not None:
            timing["verify_seconds"] = round(time.perf_counter() - verified, 6)
        built = time.perf_counter()
        try:
            sections = _sections_of(header, body, expected)
        except (Inconsistent, KeyError, TypeError, ValueError) as error:
            return self._miss(
                path, f"payload does not match its own metadata ({error})"
            )
        # Past this line the bytes describe a container of exactly the expected
        # geometry; what can still fail is the *load's* contract (scratch ownership
        # and geometry) or the device upload, and those raise as a pack's would.
        scratch = csf.scale_scratch(expected, torch.device(device))
        try:
            scales = _publish(sections, expected, header, torch.device(device), scratch)
        except BaseException:
            scratch.holders -= 1  # the claim is undone; the load keeps its scratch
            raise
        if timing is not None:
            timing["rebuild_seconds"] = round(time.perf_counter() - built, 6)
            timing["bytes"] = 8 + header_len + len(body)
        return scales

    # -- internals -----------------------------------------------------------------
    @staticmethod
    def _miss(path: Path, reason: str):
        logger.info("SM12x packed-scale cache miss for %s: %s", path.name, reason)
        return None

    @staticmethod
    def _verify_header(raw: bytes, body: bytes, identity: Mapping[str, str], expected):
        try:
            header = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(header, dict) or header.get("magic") != CACHE_MAGIC:
            return None
        if header.get("version") != CACHE_VERSION:
            return None
        want = header.pop("header_sha256", None)
        if (
            want
            != hashlib.sha256(
                json.dumps(header, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()
        ):
            return None
        header["header_sha256"] = want
        if header.get("payload_sha256") != hashlib.sha256(body).hexdigest():
            return None
        if header.get("identity") != {str(k): str(v) for k, v in identity.items()}:
            return None
        try:
            stated = csf.ScaleGeometry(*(int(v) for v in header["geometry"]))
        except (KeyError, TypeError, ValueError):
            return None
        if stated != expected:
            return None  # the identity and the file must want the same layer family
        return header


# --- the host-side proof, all of it before any scratch claim -------------------------
def _validate_sections(geom, payload, regions) -> None:
    """The arithmetic a stored payload must satisfy, re-derived from the geometry.

    Section sizes for everything the geometry fixes (the descriptor and the two meta
    tables are exact functions of ``geom``), and the packer's own region layout: the
    fixed-size streams must march at the sizes ``ScaleGeometry`` implies, in emission
    order, each 16-aligned, with the literal and raw regions inside the slab they
    compress and the tail where the layout's final ``_align`` puts it.
    """
    e, n13, n2 = geom.experts, geom.n13, geom.n2
    want_sizes = {
        "desc": e * 3 * csf.DESC_BYTES,
        "meta13": 2 * e * csf.META_WORDS * 4,
        "meta2": e * csf.META_WORDS * 4,
    }
    for name, want in want_sizes.items():
        if payload[name].nbytes != want:
            raise Inconsistent(
                f"{name} is {payload[name].nbytes} B, geometry wants {want}"
            )
    fixed = {
        "codes13": e * 2 * (n13 // 2),
        "codes2": e * (n2 // 2),
        "ancs13": e * 2 * (2 * n13 // csf.BLOCK),
        "ancs2": e * (2 * n2 // csf.BLOCK),
        "rels13": e * 2 * (n13 // csf.GROUP),
        "rels2": e * (n2 // csf.GROUP),
    }
    prepared = geom.slab13() + geom.slab2()
    at = 0
    for name in ("codes13", "codes2", "ancs13", "ancs2", "rels13", "rels2"):
        at = csf._align(at)
        if regions.get(name) != at or regions.get(name + "_size") != fixed[name]:
            raise Inconsistent(
                f"region {name} is {regions.get(name)}+{regions.get(name + '_size')}B, "
                f"the layout wants {at}+{fixed[name]}"
            )
        at += fixed[name]
    for name, capacity in (("lits13", geom.slab13()), ("lits2", geom.slab2())):
        at = csf._align(at)
        size = regions.get(name + "_size")
        if (
            regions.get(name) != at
            or not isinstance(size, int)
            or not 1 <= size <= capacity + 1
        ):
            raise Inconsistent(
                f"literal region {name} at {regions.get(name)}+{size} cannot sit inside "
                f"{capacity} B of prepared bytes plus its one guard byte"
            )
        at += size
    at = csf._align(at)
    raw_size = regions.get("raw_size")
    if (
        regions.get("raw") != at
        or not isinstance(raw_size, int)
        or not 0 <= raw_size <= prepared
    ):
        raise Inconsistent(
            f"raw region at {regions.get('raw')}+{raw_size} is out of range"
        )
    at += raw_size
    if regions.get("tail") != csf._align(at) + csf.TAIL_PAD:
        raise Inconsistent(
            f"blob tail {regions.get('tail')} is not the layout's "
            f"{csf._align(at) + csf.TAIL_PAD}"
        )


def _sections_of(header: dict, body: bytes, geom: csf.ScaleGeometry):
    """Split, size-check and deep-validate one payload; raises ``Inconsistent``."""
    sizes = header["sizes"]
    if (
        not isinstance(sizes, list)
        or len(sizes) != len(_SECTIONS)
        or any(not isinstance(s, int) or s < 0 for s in sizes)
        or sum(sizes) != len(body)
        or not isinstance(header.get("regions"), dict)
        or any(
            not isinstance(key, str)
            or isinstance(value, bool)
            or not isinstance(value, int)
            for key, value in header["regions"].items()
        )
        or sizes[0] != header["regions"]["tail"]
    ):
        raise Inconsistent("section sizes do not cover the payload")
    # ints stay ints; a digest-valid float anywhere else is refused below
    header["regions"] = {k: v for k, v in header["regions"].items()}
    _validate_sections(
        geom,
        {
            "blob": _Fake(sizes[0]),
            "desc": _Fake(sizes[1]),
            "meta13": _Fake(sizes[2]),
            "meta2": _Fake(sizes[3]),
        },
        header["regions"],
    )
    at, arrays = 0, {}
    for name, size in zip(_SECTIONS, sizes):
        arrays[name] = np.frombuffer(body, dtype=np.uint8, count=size, offset=at)
        at += size
    blob = arrays["blob"]
    desc = arrays["desc"].view("<u4").reshape(geom.experts, 3, csf.DESC_WORDS)
    meta = {
        True: arrays["meta13"].view("<i4").reshape(2 * geom.experts, csf.META_WORDS),
        False: arrays["meta2"].view("<i4").reshape(geom.experts, csf.META_WORDS),
    }
    regions = header["regions"]
    # The packer's own host-side invariant, on the stored bytes before any of them
    # reach a device -- and a striding packer is a *missed cache entry*, not a crash,
    # so its error is converted, not propagated.
    try:
        csf._check_uniform_strides(  # noqa: SLF001 (same packaging, same invariant)
            geom, regions, desc.reshape(-1)
        )
    except (ValueError, RuntimeError) as error:
        raise Inconsistent(str(error)) from error
    n = {True: geom.n13, False: geom.n2}
    flags = desc[:, :, 4]
    if np.any((flags >> 8) & 0xF > csf.FMT_CSFT):
        raise Inconsistent("a descriptor names a format that does not exist")
    raw_matrix = ((flags >> 8) & 0xF) == csf.FMT_RAW
    # the raw/encoded split comes from the descriptor, not the metadata: an encoded
    # window with base 240 has a seam byte that *is* the raw marker, and a base-0
    # window has a LUT row of zero -- neither may be read as the other kind
    for kind, w13 in (
        (csf.KIND_GATE, True),
        (csf.KIND_UP, True),
        (csf.KIND_DOWN, False),
    ):
        expert = np.arange(geom.experts)
        rows = expert * 2 + kind if w13 else expert
        table = meta[w13]
        raw_at, raw_end = regions["raw"], regions["raw"] + regions["raw_size"]
        raw_rows = raw_matrix[:, kind]
        encoded = ~raw_rows
        if np.any(table[rows[encoded], csf.META_LUT] % 256) or np.any(
            table[rows[encoded], csf.META_LUT] > csf.MAX_BASE * 256
        ):
            raise Inconsistent("a window base is outside the code table")
        if np.any(
            table[rows[encoded], csf.META_MARK]
            != (table[rows[encoded], csf.META_LUT] // 256 + csf.ESC) % 256
        ):
            raise Inconsistent("an escape marker is not its own window's seam byte")
        if np.any(table[rows[encoded], csf.META_RAW] != 0):
            raise Inconsistent("an encoded row carries a raw offset")
        if np.any(table[rows[raw_rows], csf.META_MARK] != csf.NO_ESCAPE) or np.any(
            table[rows[raw_rows], csf.META_LUT] != 0
        ):
            raise Inconsistent("a raw row carries encoded metadata")
        # a raw matrix's descriptor must name the very bytes its metadata row names
        if np.any(
            desc[expert[raw_rows], kind, 0] != table[rows[raw_rows], csf.META_RAW]
        ):
            raise Inconsistent("a raw matrix's descriptor and metadata disagree")
        if np.any(table[rows[raw_rows], csf.META_RAW] < raw_at) or np.any(
            table[rows[raw_rows], csf.META_RAW] > raw_end - n[w13]
        ):
            raise Inconsistent("a raw offset points outside the raw region")
    # Schema, not semantics: what ``_publish`` and ``report()`` consume must be
    # present and of the agreed kind, before the scratch boundary, so a
    # malformed-but-digested header misses rather than raising behind the boundary.
    # Deliberately re-signed *semantic* corruption is out of scope by review: this
    # cache is written by the qualified packer, the startup prepared-byte
    # verification -- unchanged -- is what proves a hit serves the loaded model,
    # and the kernel's own address arithmetic is pinned in tests, not at startup.
    stats = header.get("stats")
    if not isinstance(stats, dict) or any(
        not isinstance(key, str)
        or isinstance(item, bool)
        or not isinstance(item, (int, float))
        for key, item in stats.items()
    ):
        raise Inconsistent("header stats is not a map of string keys to numbers")
    missing = _REQUIRED_STATS - stats.keys()
    if missing:
        raise Inconsistent(f"header stats lacks report fields {sorted(missing)}")
    header["stats"] = dict(stats)
    return {
        "blob": blob.copy(),
        "desc": desc.copy(),
        "meta": {k: v.copy() for k, v in meta.items()},
    }


class _Fake:
    __slots__ = ("nbytes",)

    def __init__(self, nbytes):
        self.nbytes = nbytes


def _publish(sections, geom, header, device, scratch):
    """Build the container's host arrays and upload them -- past the miss boundary."""
    return csf.Sm12xCompressedScales(
        geom=geom,
        blob=torch.from_numpy(sections["blob"]).to(device),
        desc=torch.from_numpy(sections["desc"].astype("<i4")).to(device),
        meta={
            flag: torch.from_numpy(table).to(device)
            for flag, table in sections["meta"].items()
        },
        host_meta=sections["meta"],
        regions={k: int(v) for k, v in header["regions"].items()},
        stats=dict(header["stats"]),
        scratch=scratch,
    )
