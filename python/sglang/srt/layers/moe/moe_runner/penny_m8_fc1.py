# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM120/SM121 routed-expert MoE with NVFP4 activations and NVFP4 expert weights.

Weights are read in place from the canonical NVFP4 storage shared with the
W4A16 kernels in ``moe_nvfp4_w4a16``: packed E2M1 nibbles (``[gate; up]`` rows
for SwiGLU), 128x4-swizzled E4M3 block scales and a per-expert FP32 global
scale. Nothing is repacked.

All launches run on the caller's stream without host synchronization:

1. route: histogram, scan and scatter of (token, expert) pairs into expert-major
   order plus the ragged M-tile work list of both grouped GEMMs; the other CTAs
   quantize ``hidden_states`` to NVFP4 once per token and zero the output;
2. GEMM1: grouped NVFP4 x NVFP4 tensor-core GEMM (K = H); for SwiGLU the
   activation and the NVFP4 quantization of the intermediate are fused into its
   epilogue;
3. ReLU2 only: activation and NVFP4 quantization of the intermediate;
4. GEMM2: grouped NVFP4 x NVFP4 GEMM (K = I, N = H) whose router-weighted BF16
   partials are reduced into the output.

Activations use 16-element E4M3 block scales, ``s = e4m3(min(amax * g / 6,
448))``, with a per-layer global scale ``g``. A slot whose expert id is outside
``[0, E)`` (padding or a non-local expert) is dropped by the router and adds
nothing to the output.
"""

# Packed expert block scales, not a second MoE implementation.
#
# This file is flashinfer-python 0.7.5.post1 (upstream
# 61f84d72101563f78f51598dc4d9d82c24197055) fused_moe/cute_dsl/blackwell_sm12x/
# moe_nvfp4_w4a4.py, byte-for-byte except for the compressed block-scale staging.
# Everything else -- routing, the packed NVFP4 weight loads, the activation
# quantization and global scales, the MMA math, the epilogues and the final
# accumulation -- is the donor's, and ``run_moe_w4a4`` keeps the donor's signature
# with the additions keyword-only, so ``csf=0`` is the stock call.  The delta is:
#
#   * the tactic picker is hoisted to module scope so a caller can size its capture
#     buffers from the same arithmetic the kernels use (``capture_plan``);
#   * ``gemm_kernel`` gains the CSF staging described below, which replaces the
#     expert-scale cp.async copies in both the prologue and the refill;
#   * ``prog`` takes the packed container, its descriptor table and an optional
#     capture buffer, and can launch either multiply alone for per-kernel timing;
#   * ``_entry`` keys compilations on (geometry, tactic, format, parts, dbg) --
#     never the number of layers, the experts in a container or its length;
#   * with a container bound, a matrix the packer flagged raw is copied from *its
#     own bytes inside the container*, at the descriptor's offset, with the block
#     index taken inside that matrix (``rb``) instead of inside the expert's slab.
#     The donor addresses the raw copy through the prepared scale tensor; the
#     serving integration releases that tensor as soon as the container exists, so
#     the fallback has to live in the container or the layer would keep two copies
#     of its scales.  A raw matrix's bytes are stored exactly as prepared, in
#     physical address order, which is what the donor's arithmetic expects; the
#     fused pair's block index needs no kind term because the integration gate
#     requires an intermediate size that is a multiple of 128 and an even split of
#     the prepared w13 grid, and the geometry that does not satisfy it is refused
#     before packing.
#
# A compiled kernel stages the B-side (expert) block scales either from the prepared
# swizzled E4M3 tensor, exactly as the donor does, or from the 4-bit
# range-plus-literal container, per (expert, matrix) at runtime, so gate, up and down
# may mix formats in one launch.  Compressed staging decodes one 32-byte group per
# warp into the canonical swizzled shared-memory tile -- no expanded scale copy in
# global memory and no extra shared memory, so the compressed variant compiles at the
# donor's own geometry and tactic and the two paths are measured matched.
#
# The fused SwiGLU staging can also read a container whose groups are in
# *consuming-N-tile* order (``_csf_stage_tile``, mask bits 8 gate / 16 up): each
# 512-byte swizzle block is stored as its two 256-byte parity halves, so a group holds
# only the bytes the reading CTA keeps and one lane decodes four aligned 8-byte
# segments.  Same streams, same container size, same destination addresses, and one
# decode round per warp per stage where the physical order needs 32 (each live lane
# still walks its four code words in sequence).  The packer, the container layout and
# the modular-prefill expander that rebuilds these bytes for the donor's stock
# operators live in Pennyroyal's
# ``python/sglang/srt/layers/moe/moe_runner/sm12x_csf.py``.
#
# Qualified on one RTX PRO 6000 as harness config 28 (tile-ordered gate/up in
# ``k_gemm1``, physically ordered down in ``k_gemm2``) in the experiment at
# ``scripts/pennyroyal/flashinfer/sm12x_csf``; the container's bit-exactness, the
# staged-tile equality and the decode numerics are that experiment's measurements, and
# this file's own delta over it is the raw-copy source rule above.

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims

FP4 = cutlass.Float4E2M1FN
E4M3 = cutlass.Float8E4M3FN
F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
U8 = cutlass.Uint8
U32 = cutlass.Uint32

BN = 128
NTHR = 256
NTR = 256

# Container constants; codec.py is the host-side definition and must agree.
CSF_GROUP = 32  # physical scale bytes per group, one warp per group
CSF_BLOCK = 256  # scales per uint16 literal base index
CSF_PHYS = 512  # bytes of one swizzled 128 rows x 4 scale columns block
CSF_GROUPS = CSF_PHYS // CSF_GROUP  # 16 encoded groups per physical block
CSF_ESC = 15  # code that reads an exact literal byte
CSF_FMT = 1  # descriptor fmt field: decoded, groups in physical address order
CSF_FMT_TILE = 2  # descriptor fmt field: decoded, groups in consuming-N-tile order
CSF_TILE_BIT = 9  # the bit of the flags word that carries CSF_FMT_TILE
CSF_DESC = 5  # descriptor u32 words per (expert, matrix): code_off, esc_off,
# anc_off, rel_off, base | fmt << 8 | n_lit << 16
CSF_GATE, CSF_UP, CSF_DOWN = 0, 1, 2
# launch-mask bits that ask for the tile-ordered gate/up staging (see ``_build``)
CSF_GATE_TILE, CSF_UP_TILE = 3, 4
# tile-order geometry: a block is 32 swizzled runs of 16 bytes, and in the *source*
# matrix a fused-path N tile keeps one aligned 8-byte half of every run (which half is
# the N-tile parity); in the *destination* tile the two halves of a run are gate and up.
# So a tile-order group of 32 scales is 4 lane words of 8 scales each, written as 8
# 32-bit shared stores, and one block holds 8 such groups per parity.
CSF_RUN = 16  # bytes of one swizzled run
CSF_SEG = 8  # scales per aligned segment == one packed lane word
CSF_SEGS = CSF_GROUP // CSF_SEG  # 4 packed segments per tile-order group
CSF_TGROUPS = CSF_GROUPS // 2  # 8 tile-order groups per block per parity


def tactics(T, H, I, N13, E, TOPK, swiglu):
    """Return (BM, TK1, ST1, TK2, ST2, EPI1, EPI2): the donor's shared-memory plan."""
    P = T * TOPK
    # Rows per expert average P/E (about 20 for a 1024-token prefill with 512
    # experts and top-10), so a 32-row M tile keeps one tile per expert (identical weight traffic) while halving
    # the padded tensor-core work relative to a 64-row tile.
    BM = 32 if P <= 24 * E else 64

    # Widest K tile that still leaves room for two pipeline stages: a bigger K tile
    # means fewer, larger per-row weight requests and fewer mainloop barriers.
    def _per_stage(TK):
        # A and B values plus the B block scales; the activation block scales are
        # staged once for the whole K instead of once per pipeline stage.
        nk = TK // 64
        return (BM + BN) * TK // 2 + nk * BN * 4

    def _sfa_bytes(K):
        return (K // 64) * BM * 4

    def _epi_pad(TK, ST, K, panel):
        # The epilogue panel is only written after a barrier that retires every
        # mainloop MMA, so it overlays the scale staging; only a shortfall is paid.
        return max(0, panel - (_sfa_bytes(K) + (TK // 64) * BN * 4 * ST))

    def _total(TK, ST, K, panel, extra):
        return (
            _per_stage(TK) * ST
            + _sfa_bytes(K)
            + _epi_pad(TK, ST, K, panel)
            + extra
            + 1024
        )

    def _pick(K, panel, extra, budget):
        for tk in (512, 256, 128, 64):
            if K % tk == 0 and _total(tk, 2, K, panel, extra) <= budget:
                st = 2
                while (
                    st + 1 <= min(8, K // tk + 1)
                    and _total(tk, st + 1, K, panel, extra) <= budget
                ):
                    st += 1
                return tk, st
        return 64, 2

    PANEL1 = BM * 128 if swiglu else 0
    PANEL2 = BM * 128
    # GEMM1 keeps the widest K tile it can: long contiguous weight bursts matter
    # more there than occupancy.  GEMM2's K is short enough that its whole work item
    # already fits in one stage set, so the block has no intra-block load/compute
    # overlap at all; sizing it under half the 102400 B carveout lets two CTAs share
    # an SM and cover each other's prologue, MMA and epilogue phases.
    TK1, ST1 = _pick(H, PANEL1, 128, 98000)
    TK2, ST2 = _pick(I, PANEL2, 256, 49152)
    if _total(TK2, ST2, I, PANEL2, 256) > 49152:
        TK2, ST2 = _pick(I, PANEL2, 256, 98000)
    return (
        BM,
        TK1,
        ST1,
        TK2,
        ST2,
        _epi_pad(TK1, ST1, H, PANEL1),
        _epi_pad(TK2, ST2, I, PANEL2),
    )


_PTX_F4X8 = (
    "{\n.reg .b8 b0,b1,b2,b3;\n"
    "cvt.rn.satfinite.e2m1x2.f32 b0, {$r1}, {$r0};\n"
    "cvt.rn.satfinite.e2m1x2.f32 b1, {$r3}, {$r2};\n"
    "cvt.rn.satfinite.e2m1x2.f32 b2, {$r5}, {$r4};\n"
    "cvt.rn.satfinite.e2m1x2.f32 b3, {$r7}, {$r6};\n"
    "mov.b32 {$w0}, {b0,b1,b2,b3};\n}\n"
)


_PTX_RED_V4 = (
    "{\n.reg .b64 pol;\n"
    "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
    "red.global.add.noftz.L2::cache_hint.v4.bf16x2 [{$r0}], "
    "{ {$r1},{$r2},{$r3},{$r4} }, pol;\n}\n"
)


def _red_v4(addr, a, b, c, d):
    """One 16B vector reduction == four packed bf16x2 adds (sm_90+ PTX 8.1)."""
    prims.inline_ptx_hl(_PTX_RED_V4, read_only_args=[addr, a, b, c, d])


def _sw(ptr, word_off, align=16):
    return cute.make_ptr(
        U32, ptr.toint() + word_off * 4, cute.AddressSpace.smem, assumed_align=align
    )


def _gp(t, dtype, byte_off, align=16):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + byte_off,
        cute.AddressSpace.gmem,
        assumed_align=align,
    )


def _pack_fp4x8(v, off, r):
    """Pack 8 scaled fp32 values into one uint32 of E2M1 nibbles (low nibble = even index)."""
    return prims.inline_ptx_hl(
        _PTX_F4X8,
        write_only_types=[I32],
        read_only_args=[v[off + i] * r for i in range(8)],
    )


def _e4m3_byte(x):
    p = prims.inline_ptx_hl(
        "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r1};\n",
        write_only_types=[cutlass.Int16],
        read_only_args=[x, x],
    )
    return I32(p) & 0xFF


def _cp16seg(cp_atom, mSFB, sfb_w, sbf, dstw):
    """One 16-byte scale cp.async, the donor's copy spelled once."""
    cute.copy(
        cp_atom,
        cute.make_tensor(_gp(mSFB, U32, sbf * 4, 16), cute.make_layout(4)),
        cute.make_tensor(_sw(sfb_w.iterator, dstw, 16), cute.make_layout(4)),
    )


def _cp8seg(cp_atom, mSFB, sfb_w, sb, dstw):
    """One 8-byte scale cp.async, the donor's copy spelled once."""
    cute.copy(
        cp_atom,
        cute.make_tensor(_gp(mSFB, U32, sb * 4, 8), cute.make_layout(2)),
        cute.make_tensor(_sw(sfb_w.iterator, dstw, 8), cute.make_layout(2)),
    )


def _csf_covers_scales(csf):
    """Whether one launch mask enables a staging bit for every projection.

    A matrix the packer flagged raw comes from its own bytes inside the container, so the
    only reason this mask has anything to do with the prepared scale slab is an *encoded*
    matrix whose stored order this launch does not decode: ``_build`` computes ``skpa``/
    ``skpb`` from the descriptor's format nibble ANDed with the bit for the order it decodes,
    and a row that fails that test falls back to the donor's cp.async out of the prepared
    slab. So the bits say which *projections* decode, never whether the order a projection
    decodes is the order its matrices were *stored* in -- and a mask that misses the pairing
    reads the slab even though every bit is set (mask 7 against a tile-ordered container is
    the example). Only the loader that packed the bytes can know the pairing, which is why
    ``run_moe_w4a4`` takes that answer as ``csf_verified`` rather than guessing it here.
    """
    return int(
        bool(csf & ((1 << CSF_GATE) | (1 << CSF_GATE_TILE)))
        and bool(csf & ((1 << CSF_UP) | (1 << CSF_UP_TILE)))
        and bool(csf & (1 << CSF_DOWN))
    )


def _csf_raw(flags):
    """1 when the matrix is stored raw (format word FMT_RAW, i.e. zero), 0 when encoded.

    An encoded matrix whose staging this launch did not enable still has its prepared
    bytes to be read from; a raw one does not, because the layer gave up its scale
    parameters and the container holds that matrix's bytes alone.  The answer is
    arithmetic on the format nibble so it costs nothing at trace time: ``fmt - 1`` is
    negative exactly when ``fmt`` is zero.
    """
    return (((flags >> 8) & 0xF) - 1) >> 31 & 1


def _csf_dw2(mDesc, ex, kind0, dkinds):
    """Container words of the two matrices one stage can decode, 10 uint32s.

    Every helper here takes its tensors as arguments instead of closing over
    them: the DSL rejects a nested function that captures a kernel argument
    inside a staged loop (SCOPE_CLOSURE_CAPTURE), and the work-item loop is
    staged.  ``dkinds`` is 1 for the fused SwiGLU pair and 0 for the flat
    single-kind path, where the second set duplicates the first so the caller
    can select per group with arithmetic instead of branching.
    """
    words = []
    for kind in (kind0, kind0 + dkinds):
        b = (ex * 3 + kind) * CSF_DESC
        words += [
            I32(mDesc[b]),
            I32(mDesc[b + 1]),
            I32(mDesc[b + 2]),
            I32(mDesc[b + 3]),
            I32(mDesc[b + 4]),
        ]
    return tuple(words)


@cute.jit
def _csf_stage(
    mBlob,
    mBlobW,
    sfb_b,
    dw,
    stg,
    kblk0,
    rb,
    wln,
    ln,
    par,
    nk,
    nkt,
    kind0,
    grpw,
    stage,
    fuse,
    ena,
    enb,
):
    """Decode one pipeline stage of expert block scales out of the container.

    One 32-byte physical group per warp, one scale per lane: codes 0..14 read
    base + code, code 15 reads the literal at the group's literal start plus the
    number of escaping lower lanes -- a warp ballot masked to the lower lanes and a
    population count.  The codes of 8 scales sit in one uint32, so 8 lanes read the
    same word.  A fused-path group holds two 8-byte half-segments per N tile parity,
    so the whole group is decoded even though this CTA keeps half of its bytes; the
    half it keeps shifts by the matrix kind, because the shared-memory tile gives the
    swizzle's first two row slots to gate and its last two to up.

    The last nine arguments are compile-time constants of the caller's tactic and
    launch mask: ``fuse`` selects the fused-path placement and ``ena``/``enb`` are
    this stage's two projection bits, so a disabled kind is left to cp.async even
    when the packer wrote it into the container.

    ponytail: one warp per group keeps the settled ballot/popc rank rule at the
    fused path's grpw groups per warp per stage.  If the timing says that ALU cost
    dominates, gemm1 moves to 4 lanes per group with an intra-word popcount prefix
    and a 4-lane ballot.
    """
    # every loop here is ``range_constexpr`` or iterates a literal tuple: the trip
    # counts are Python ints of the caller's tactic, so the bodies unroll straight
    # line. A plain ``range`` would trace to a dynamic scf.for instead (see
    # ``_csf_stage_tile``).
    perk = CSF_GROUPS * nk  # groups per stage per matrix kind
    for it in cutlass.range_constexpr(grpw):
        ordn = wln * grpw + it
        kind = kind0 + ordn // perk if fuse else kind0
        rem = ordn % perk if fuse else ordn
        cg = rem // CSF_GROUPS
        b16 = rem % CSF_GROUPS
        gb = (rb * nkt + kblk0 + cg) * CSF_GROUPS + b16
        kd = kind - kind0
        d0 = dw[0] + (dw[5] - dw[0]) * kd
        d1 = dw[1] + (dw[6] - dw[1]) * kd
        d2 = dw[2] + (dw[7] - dw[2]) * kd
        d3 = dw[3] + (dw[8] - dw[3]) * kd
        fl = dw[4] + (dw[9] - dw[4]) * kd
        en = ena + (enb - ena) * kd  # this projection's bit of the launch mask
        if (fl >> 8) & 1 == CSF_FMT and en == 1:
            # one uint32 of codes covers 8 scales, so 8 lanes share the load
            cd = mBlobW[(d0 >> 2) + gb * 4 + (ln >> 3)]
            code = (cd >> (((ln >> 1) & 3) * 8 + (ln & 1) * 4)) & 0xF
            bal = cute.arch.vote_ballot_sync(code == CSF_ESC)
            rnk = I32(cute.arch.popc(bal & I32(cute.arch.lanemask_lt())))
            # two uint16 literal-base indexes fit in one uint32 at anc_off
            start = I32(
                (mBlobW[(d2 >> 2) + (gb >> 4)] >> (((gb >> 3) & 1) * 16)) & 0xFFFF
            )
            start = start + I32(mBlob[d3 + gb])
            bval = U8((fl & 0xFF) + code)
            if code == CSF_ESC:
                # literals run contiguous in group order: the rank is the only
                # thing the ballot exists for
                bval = U8(mBlob[d1 + start + rnk])
            if not fuse:
                sfb_b[stg * stage + cg * CSF_PHYS + b16 * CSF_GROUP + ln] = bval
            else:
                if (ln % (CSF_GROUP // 2)) // 8 == par:
                    sfb_b[
                        stg * stage
                        + cg * CSF_PHYS
                        + b16 * CSF_GROUP
                        + ln
                        + (kd - par) * 8
                    ] = bval


# (f)/(g)'s twin of the flat down staging: the container arithmetic below,
# with one lane owning a group's byte run instead of one byte.  The fused
# path is not this twin's business -- the fused call sites still name
# ``_csf_stage``; only the two flat (down) sites switch.
@cute.jit
def _csf_stage_down(
    mBlob,
    mBlobW,
    sfb_w,
    dw,
    stg,
    kblk0,
    rb,
    wln,
    ln,
    par,
    nk,
    nkt,
    kind0,
    grpw,
    vlane,
    nthr,
    stage,
    fuse,
    ena,
    enb,
):
    """Decode one pipeline stage of flat, physically ordered block scales at
    ``vlane`` adjacent bytes per lane on ``nthr`` threads.

    The same container, codes low-nibble-first, the same base, the same uint16
    anchor per 256 scales and uint8 relative start per 32, and the same rank rule
    as ``_csf_stage`` -- an escape reads the literal at its group's literal start
    plus *every* escaping lower scale of that group, its own lane's and its
    siblings' code words alike -- but the unit is a lane's byte run: ``vlane`` 4
    puts 8 lanes on a group, each loading one aligned half of the group's four
    code words and storing its 4 destination bytes as one aligned uint32; at
    ``vlane`` 8 four lanes take a whole code word each and store 8 destination
    bytes as an aligned uint32 pair, behind a warp-uniform guard that keeps the
    first 128 lanes.  A TK128 FC2 stage is 32 groups, so ``perk * nsub // part``
    rounds of the participating block -- one on the control's 256-thread CTA, two on
    the slicing arm's 128-thread one -- write all 1024 bytes where the scalar staging
    takes ``grpw`` rounds.  The ballots count the group's lower lanes at each owned
    scale position -- a lower sibling can escape inside a word this lane never
    loaded -- and the lane's own earlier escapes ride a running counter; no
    collective sits under a divergent predicate and the literal loads stay what
    they were.  Raw matrices and disabled projections still fall through to the
    donor's cp.async; no wait, barrier, block size or other warp participation
    moves, and every stage byte is still written exactly once.
    """
    # every loop here is ``range_constexpr``: the trip counts are Python ints of
    # the caller's tactic and of ``vlane``, so the body unrolls straight line.
    perk = CSF_GROUPS * nk  # groups per stage; this staging has one kind
    nsub = CSF_GROUP // vlane  # lanes per group == this lane's byte run
    part = (nthr * 4) // vlane  # participating lanes: the first half at vlane 8
    for it in cutlass.range_constexpr(perk * nsub // part):
        slot = it * part + wln * 32 + ln  # the CTA-wide lane slot, guarded below
        q = slot % nsub  # this lane's position inside its group
        rem = slot // nsub  # ... and which group of the stage it owns
        cg = rem // CSF_GROUPS
        b16 = rem % CSF_GROUPS
        gb = (rb * nkt + kblk0 + cg) * CSF_GROUPS + b16
        d0 = dw[0]
        d1 = dw[1]
        d2 = dw[2]
        d3 = dw[3]
        fl = dw[4]
        if wln < I32(part // 32) and (fl >> 8) & 1 == CSF_FMT and ena == 1:
            # the lane's codes are one aligned slice of the group's four code
            # words: a 16-bit half at vlane 4, the whole word at vlane 8
            cd = mBlobW[(d0 >> 2) + gb * 4 + ((q * vlane) >> 3)]
            sub = (cd >> (8 * (((q * vlane) >> 1) & 3))) & (
                0xFFFFFFFF if vlane == 8 else 0xFFFF
            )
            # the group's own lower lanes, and only those: this warp holds 8
            # (or 4) groups, and an escape outside this lane's group belongs to
            # another lane's literal index
            lm = (I32((1 << nsub) - 1) << (ln & (32 - nsub))) & I32(
                cute.arch.lanemask_lt()
            )
            before = I32(0)
            for j in cutlass.range_constexpr(vlane):
                code = ((sub >> (8 * (j >> 1))) >> (4 * (j & 1))) & 0xF
                bal = cute.arch.vote_ballot_sync(code == CSF_ESC)
                before = before + I32(cute.arch.popc(bal & lm))
            # two uint16 literal-base indexes fit in one uint32 at anc_off
            start = I32(
                (mBlobW[(d2 >> 2) + (gb >> 4)] >> (((gb >> 3) & 1) * 16)) & 0xFFFF
            )
            start = start + I32(mBlob[d3 + gb])
            base = fl & 0xFF
            rank = before
            v0 = I32(0)
            v1 = I32(0)
            for j in cutlass.range_constexpr(vlane):
                code = ((sub >> (8 * (j >> 1))) >> (4 * (j & 1))) & 0xF
                bval = U8(base + code)
                if code == CSF_ESC:
                    # literals run contiguous in group order: ``before`` counted
                    # the lower lanes' escapes at every owned position and
                    # ``rank`` adds the ones this lane has already walked past
                    bval = U8(mBlob[d1 + start + rank])
                    rank = rank + 1
                if j < 4:
                    v0 = v0 | (I32(bval) << (8 * j))
                else:
                    v1 = v1 | (I32(bval) << (8 * (j - 4)))
            wb = (stg * stage + cg * CSF_PHYS + b16 * CSF_GROUP + q * vlane) >> 2
            sfb_w[wb] = U32(v0)
            if vlane == 8:
                sfb_w[wb + 1] = U32(v1)


@cute.jit
def _csf_stage_tile(
    mBlob,
    mBlobW,
    sfb_w,
    dw,
    stg,
    kblk0,
    rb,
    wln,
    ln,
    par,
    nk,
    nkt,
    kind0,
    rounds,
    stage,
    ena,
    enb,
):
    """Decode one pipeline stage of fused-path block scales in consuming-N-tile order.

    One 32-byte tile-order group per *lane*: 4 aligned code words, 8 scales each, and
    every one of them a byte this CTA keeps -- the packer moved the sibling N-tile
    parity's half of each swizzle run to the back of the stream, so there is no dead
    half to decode.  Each code word expands to the 8 destination bytes of one aligned
    segment, stored as the pair of 32-bit writes the source emits (no single 8-byte
    shared store is claimed, and nothing here is a SASS-level statement) at the exact
    address the donor's 8-byte cp.async would have written -- run ``h * 4 + q`` of the
    destination tile, gate in that run's first half and up in its second, which is the
    *projection* axis, not the parity axis the packer split on.  The literal pointer
    simply walks forward through the group: no ballot, no population count, no lane
    mask and no per-byte store.

    The low half-warp decodes this stage's gate groups and the high half its up
    groups, so one round of 16 lanes per warp covers the 2 * nk * 8 groups of a stage
    where the physical-order staging needs ``grpw`` rounds of 32.  ``rounds`` is that
    trip count; the last six arguments are the caller's compile-time constants: ``nk``
    and ``nkt`` the stage and matrix geometry, ``par`` the CTA's N-tile parity (which
    half of each block this CTA reads) and ``ena``/``enb`` this stage's two projection
    bits *for this format* -- a matrix packed in the other order is left to cp.async,
    as is one the packer flagged raw.

    ponytail: 8 scales per lane word is the widest unit the swizzled destination
    admits, since a run gives one parity 8 of its 16 bytes; a 16-byte store would
    straddle two parities. The bank behaviour of the 4 packed stores per lane is
    unmeasured here: grouping each parity half with runs 8 apart instead of 4 is the
    lever if a profile shows STS conflicts.
    """
    # the loops below are all ``range_constexpr``: the trip counts are Python ints of
    # the caller's tactic, and a plain ``range`` here would trace to a dynamic scf.for
    # instead of the straight-line unrolled body the four packed stores want.
    perk = CSF_TGROUPS * nk  # tile-order groups per stage per matrix kind
    gwk = perk // (NTHR // 32)  # ... and per warp
    for it in cutlass.range_constexpr(rounds):
        sub = it * 16 + (ln & 15)  # this lane's group slot inside the warp's run
        kd = ln >> 4  # low half-warp: gate; high half-warp: up
        d0 = dw[0] + (dw[5] - dw[0]) * kd
        d1 = dw[1] + (dw[6] - dw[1]) * kd
        d2 = dw[2] + (dw[7] - dw[2]) * kd
        d3 = dw[3] + (dw[8] - dw[3]) * kd
        fl = dw[4] + (dw[9] - dw[4]) * kd
        en = ena + (enb - ena) * kd  # this projection's bit for *this* format
        if sub < I32(gwk) and (fl >> CSF_TILE_BIT) & 1 == CSF_FMT and en == 1:
            rem = wln * gwk + sub
            cg = rem // CSF_TGROUPS  # which 4-column block of the stage
            h = rem % CSF_TGROUPS  # ... and which group of that block's own parity
            # 16 tile-order groups per physical block: this parity's 8 at
            # par * CSF_TGROUPS, then the sibling parity's 8 behind them
            gb = (rb * nkt + kblk0 + cg) * CSF_GROUPS + par * CSF_TGROUPS + h
            # the group's literal start: the same uint16 anchor folded out of one
            # uint32 load (8 groups per anchor == one parity half of one block) plus
            # the same uint8 relative start, both now indexed in tile order
            ptr = (
                d1
                + I32(
                    (mBlobW[(d2 >> 2) + (gb >> 4)] >> (((gb >> 3) & 1) * 16)) & 0xFFFF
                )
                + I32(mBlob[d3 + gb])
            )
            base = fl & 0xFF
            for q in cutlass.range_constexpr(
                CSF_SEGS
            ):  # 4 code words -> 4 packed stores
                cd = mBlobW[(d0 >> 2) + gb * CSF_SEGS + q]
                wb = (
                    stg * stage
                    + cg * CSF_PHYS
                    + (h * CSF_SEGS + q) * CSF_RUN
                    + kd * CSF_SEG
                ) >> 2
                for half in (0, 1):  # two 32-bit stores == one segment's 8 bytes
                    v = I32(0)
                    for j in (0, 1):  # two code bytes == four destination bytes
                        cb = (cd >> (8 * (half * 2 + j))) & 0xFF
                        c0 = cb & 0xF
                        c1 = cb >> 4
                        b0 = base + c0
                        if c0 == CSF_ESC:
                            b0 = I32(mBlob[ptr]) & 0xFF
                            ptr = ptr + 1
                        b1 = base + c1
                        if c1 == CSF_ESC:
                            b1 = I32(mBlob[ptr]) & 0xFF
                            ptr = ptr + 1
                        v = v | ((b0 | (b1 << 8)) << (16 * j))
                    sfb_w[wb + half] = U32(v)


# FC1's twin of the staging above, and the only difference is where the per-warp
# group count comes from: the calling CTA's thread count, because this one is
# called by the 16-row four-warp GEMM1, where the donor's eight-warp CTA reads
# 8 groups a warp and a 128-thread one reads 16 at the same TK512.
@cute.jit
def _csf_stage_tile16(
    mBlob,
    mBlobW,
    sfb_w,
    dw,
    stg,
    kblk0,
    rb,
    wln,
    ln,
    par,
    nk,
    nkt,
    kind0,
    rounds,
    nthr,
    stage,
    ena,
    enb,
):
    """Decode one pipeline stage of fused-path block scales in consuming-N-tile order.

    One 32-byte tile-order group per *lane*: 4 aligned code words, 8 scales each, and
    every one of them a byte this CTA keeps -- the packer moved the sibling N-tile
    parity's half of each swizzle run to the back of the stream, so there is no dead
    half to decode.  Each code word expands to the 8 destination bytes of one aligned
    segment, stored as the pair of 32-bit writes the source emits (no single 8-byte
    shared store is claimed, and nothing here is a SASS-level statement) at the exact
    address the donor's 8-byte cp.async would have written -- run ``h * 4 + q`` of the
    destination tile, gate in that run's first half and up in its second, which is the
    *projection* axis, not the parity axis the packer split on.  The literal pointer
    simply walks forward through the group: no ballot, no population count, no lane
    mask and no per-byte store.

    The low half-warp decodes this stage's gate groups and the high half its up
    groups, so one round of 16 lanes per warp covers the 2 * nk * 8 groups of a stage
    where the physical-order staging needs ``grpw`` rounds of 32.  ``rounds`` is that
    trip count, ``nthr`` is the calling CTA's thread count and the last six
    arguments are the caller's compile-time constants: ``nk``
    and ``nkt`` the stage and matrix geometry, ``par`` the CTA's N-tile parity (which
    half of each block this CTA reads) and ``ena``/``enb`` this stage's two projection
    bits *for this format* -- a matrix packed in the other order is left to cp.async,
    as is one the packer flagged raw.

    ponytail: 8 scales per lane word is the widest unit the swizzled destination
    admits, since a run gives one parity 8 of its 16 bytes; a 16-byte store would
    straddle two parities. The bank behaviour of the 4 packed stores per lane is
    unmeasured here: grouping each parity half with runs 8 apart instead of 4 is the
    lever if a profile shows STS conflicts.
    """
    # the loops below are all ``range_constexpr``: the trip counts are Python ints of
    # the caller's tactic, and a plain ``range`` here would trace to a dynamic scf.for
    # instead of the straight-line unrolled body the four packed stores want.
    perk = CSF_TGROUPS * nk  # tile-order groups per stage per matrix kind
    gwk = perk // (nthr // 32)  # ... and per warp, at the caller's width
    for it in cutlass.range_constexpr(rounds):
        sub = it * 16 + (ln & 15)  # this lane's group slot inside the warp's run
        kd = ln >> 4  # low half-warp: gate; high half-warp: up
        d0 = dw[0] + (dw[5] - dw[0]) * kd
        d1 = dw[1] + (dw[6] - dw[1]) * kd
        d2 = dw[2] + (dw[7] - dw[2]) * kd
        d3 = dw[3] + (dw[8] - dw[3]) * kd
        fl = dw[4] + (dw[9] - dw[4]) * kd
        en = ena + (enb - ena) * kd  # this projection's bit for *this* format
        if sub < I32(gwk) and (fl >> CSF_TILE_BIT) & 1 == CSF_FMT and en == 1:
            rem = wln * gwk + sub
            cg = rem // CSF_TGROUPS  # which 4-column block of the stage
            h = rem % CSF_TGROUPS  # ... and which group of that block's own parity
            # 16 tile-order groups per physical block: this parity's 8 at
            # par * CSF_TGROUPS, then the sibling parity's 8 behind them
            gb = (rb * nkt + kblk0 + cg) * CSF_GROUPS + par * CSF_TGROUPS + h
            # the group's literal start: the same uint16 anchor folded out of one
            # uint32 load (8 groups per anchor == one parity half of one block) plus
            # the same uint8 relative start, both now indexed in tile order
            ptr = (
                d1
                + I32(
                    (mBlobW[(d2 >> 2) + (gb >> 4)] >> (((gb >> 3) & 1) * 16)) & 0xFFFF
                )
                + I32(mBlob[d3 + gb])
            )
            base = fl & 0xFF
            for q in cutlass.range_constexpr(
                CSF_SEGS
            ):  # 4 code words -> 4 packed stores
                cd = mBlobW[(d0 >> 2) + gb * CSF_SEGS + q]
                wb = (
                    stg * stage
                    + cg * CSF_PHYS
                    + (h * CSF_SEGS + q) * CSF_RUN
                    + kd * CSF_SEG
                ) >> 2
                for half in (0, 1):  # two 32-bit stores == one segment's 8 bytes
                    v = I32(0)
                    for j in (0, 1):  # two code bytes == four destination bytes
                        cb = (cd >> (8 * (half * 2 + j))) & 0xFF
                        c0 = cb & 0xF
                        c1 = cb >> 4
                        b0 = base + c0
                        if c0 == CSF_ESC:
                            b0 = I32(mBlob[ptr]) & 0xFF
                            ptr = ptr + 1
                        b1 = base + c1
                        if c1 == CSF_ESC:
                            b1 = I32(mBlob[ptr]) & 0xFF
                            ptr = ptr + 1
                        v = v | ((b0 | (b1 << 8)) << (16 * j))
                    sfb_w[wb + half] = U32(v)


def _dbg_tile(
    mDbg, sfb_b, dbase, nt, k_tiles, stage, threads, kt, stg, widx, ntile, tid
):
    """Copy the staged scale tile this CTA is about to consume into global memory."""
    base = dbase + ((widx * nt + ntile) * k_tiles + kt) * stage
    for j in range(stage // threads):
        mDbg[base + tid + j * threads] = sfb_b[stg * stage + tid + j * threads]


def _sf_mma_layout(rows, TK, stages):
    """SMEM layout of a `rows` x TK scale-factor tile in the canonical 128x4 swizzle.

    Packed to exactly `rows` rows so a 32- or 64-row M tile does not reserve the
    128-row footprint; that shared memory buys extra mainloop stages instead.
    """
    nk = TK // 64
    unit = rows * 4
    if rows < 32:
        # Below the swizzle's own 32-row group the second M mode has no extent, so a
        # 16-row tile is one group of ``rows`` rows at the 4-byte word stride: one
        # row's ``nk`` K-group scale bytes land in the word at m + g * rows, which is
        # the address the producer copies to and the fragment reads.  A trace-time
        # branch: the 128-row B side and the 32-row control take the lines below.
        return cute.make_layout(
            ((rows, 1), (16, 4, nk), stages), stride=((4, 0), (0, 1, unit), nk * unit)
        )
    return cute.make_layout(
        ((32, rows // 32), (16, 4, nk), stages),
        stride=((4 * (rows // 32), 4), (0, 1, unit), nk * unit),
    )


def _build(T, H, I, N13, E, TOPK, swiglu, csf=0, dbg=0, parts=3):
    """Trace the pipeline.

    ``csf`` is the bitmask of expert-scale staging to enable (1 gate, 2 up, 4 down
    decode a physically ordered container, 8 gate / 16 up decode a tile-ordered one,
    each projection on its own: 3 leaves GEMM2's down scales on the donor's cp.async
    path, 4 leaves GEMM1's on it, 24 is GEMM1 on the tile-ordered gate/up staging
    alone).  A matrix is decoded only when the bit for the order it was actually
    packed in is set; bits 8/16 belong to the fused SwiGLU staging, so no other
    tactic can be handed tile-ordered data.  ``dbg`` adds the SMEM byte
    capture; ``parts`` selects what launches (bit 0 GEMM1, bit 1 GEMM2, bit 2 the
    routing and activation-quantization kernel) so either multiply can be timed on
    its own and both arms can share one prepared routing.
    """
    P = T * TOPK
    BM, TK1, ST1, TK2, ST2, EPI1, EPI2 = tactics(T, H, I, N13, E, TOPK, swiglu)
    PA = P + BM
    NT1 = (I // 64) if swiglu else ((N13 + BN - 1) // BN)
    NT2 = H // BN
    WMAX = min(E, P) + (P + BM - 1) // BM
    # WMAX is a worst-case bound on sum_e ceil(rows_e / BM); for the routing the
    # model actually produces it is ~40% too large, and with ~96KB of smem per CTA
    # every surplus block still occupies an SM for a launch plus an L2 read.  Launch
    # the expected count and let blocks grid-stride over any overflow.
    GY = min(WMAX, min(E, P) + max(1, (P + 8 * BM - 1) // (8 * BM)))
    ECH = (E + NTR - 1) // NTR
    NTR_LOG = 8
    N13_PAD = (N13 + 127) // 128 * 128
    mma_op_cls = cute.nvgpu.warp.MmaMXF4NVF4Op

    warp_mnk = (2, 4, 1) if BM == 32 else (4, 2, 1)
    # ---- C1-C6 screen: fused packed gate/up at M8 by a native operand swap.
    # A private, disposable copy measures FC1 for the qualified W4 physical buckets at
    # mask 28 ONLY, by computing W @ X^T on the native m16n8k64 atom so the 8 token rows
    # of one slice land on the N axis and the 128 channels (64 gate + 64 up, four
    # 16-channel warps and the same repeat for the up half) land on the M axis.  The
    # seam is this literal (the screen driver parses it): FC1 runs at BM1=8 rows, one M
    # group of four warps along M, the same NT1_T=128 threads and SL1=8 rows per pass.
    # The buckets are the four physical widths the served row counts pad to -- 4, 8, 16
    # and 32 -- and only the width changes between them: the work list, the K order, the
    # stages and this geometry are T-independent, so a wider item is the same item
    # sliced again, up to (32 + 7) // 8 = 4 passes of the existing loop.  Router ``BM``
    # stays 32 and FC2 (BM2=16) is untouched -- no new global buffers, no grid/route
    # change, no production dispatch.  ``c1_swap`` gates the swap in gemm_kernel1; the
    # guard below refuses every shape+mask but the qualified ones, so this copy cannot
    # be selected in serving.
    BM1, WM1, NT1_T, SL1 = 8, (4, 1, 1), 128, 8
    c1_swap = BM1 == 8
    if c1_swap and not (
        swiglu
        and csf == 28
        and T in (4, 8, 16, 32)
        and (H, I, E, TOPK) == (2560, 640, 512, 10)
    ):
        raise ValueError(
            "M8 FC1 operand-swap copy compiles the qualified "
            "T in (4,8,16,32), (H,I,E,TOPK)=(2560,640,512,10), swiglu, csf=28 shapes only"
        )
    # GEMM2's own geometry, in the shape of the FC1 arm above: a 16-row M tile on
    # 128 threads in one M group of four warps, at the same TK128/ST4, the same K
    # order and the same 128-wide N tile.  ``BM`` stays 32, so the router's work
    # list, the packed slot numbering, FC1, the finalize and the CTA grid are the
    # control's, and ``SL2`` is how many of one work item's live rows GEMM2 covers
    # in one pass -- up to BM of them, so 24 rows is a full slice and an 8-row tail.
    BM2, WM2, NT2_T, SL2 = 16, (1, 4, 1), 128, 16

    def make_mma(TK):
        perm = sm120_utils.get_permutation_mnk((BM, BN, TK), 16, False)
        return cute.make_tiled_mma(
            mma_op_cls(FP4, F32, E4M3), cute.make_layout(warp_mnk), permutation_mnk=perm
        )

    def ab_smem_layout(TK, stages, rows):
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, FP4, TK), FP4
        )
        return cute.tile_to_shape(atom, (rows, TK, stages), order=(0, 1, 2))

    def coop_frag(p):
        if cute.rank(p) == 3:
            return cute.make_fragment_like(p)
        s = p.layout.shape
        d = p.layout.stride
        nl = cute.make_layout((s[0], s[1][0], s[1][1]), stride=(d[0], d[1][0], d[1][1]))
        return cute.make_fragment_like(cute.make_tensor(p.iterator, nl))

    # ---------------------------- routing + activation quantization + zero-fill
    # One launch: block 0 builds the expert-major routing map and the ragged
    # m-tile work list; every other block quantizes hidden_states once per token
    # (the NVFP4 encoding is expert independent) and zero-fills the bf16 output.
    NQ = T * (H // 64)
    NZ = T * (H // 8)

    @cute.kernel
    def k_prep(
        mIds: cute.Tensor,
        mW: cute.Tensor,
        mPt: cute.Tensor,
        mPw: cute.Tensor,
        mWk: cute.Tensor,
        mMeta: cute.Tensor,
        mX: cute.Tensor,
        mGs: cute.Tensor,
        mAqW: cute.Tensor,
        mSfB: cute.Tensor,
        mOut: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        scnt = smem.allocate_tensor(I32, cute.make_layout(E), byte_alignment=16)
        soff = smem.allocate_tensor(I32, cute.make_layout(E), byte_alignment=16)
        sr1 = smem.allocate_tensor(I32, cute.make_layout(NTR), byte_alignment=16)
        sr2 = smem.allocate_tensor(I32, cute.make_layout(NTR), byte_alignment=16)
        if bid == I32(0):
            for e in cutlass.range(tid, E, NTR, unroll=1):
                scnt[e] = I32(0)
            cute.arch.sync_threads()
            for i in cutlass.range(tid, P, NTR, unroll=1):
                e = mIds[i]
                if e >= I32(0):
                    if e < I32(E):
                        cute.arch.atomic_add(scnt.iterator + e, I32(1), scope="cta")
            cute.arch.sync_threads()
            lsum = I32(0)
            ltil = I32(0)
            for j in cutlass.range_constexpr(ECH):
                ee = tid * ECH + j
                if ee < I32(E):
                    c = scnt[ee]
                    lsum = lsum + c
                    ltil = ltil + (c + (BM - 1)) // BM
            sr1[tid] = lsum
            sr2[tid] = ltil
            cute.arch.sync_threads()
            for d in cutlass.range_constexpr(NTR_LOG):
                dd = 1 << d
                a1 = I32(0)
                a2 = I32(0)
                if tid >= I32(dd):
                    a1 = sr1[tid - dd]
                    a2 = sr2[tid - dd]
                cute.arch.sync_threads()
                sr1[tid] = sr1[tid] + a1
                sr2[tid] = sr2[tid] + a2
                cute.arch.sync_threads()
            if tid == NTR - 1:
                mMeta[0] = sr2[tid]
            acc = sr1[tid] - lsum
            tac = sr2[tid] - ltil
            for j in cutlass.range_constexpr(ECH):
                ee = tid * ECH + j
                if ee < I32(E):
                    c = scnt[ee]
                    scnt[ee] = I32(0)
                    soff[ee] = acc
                    nt = (c + (BM - 1)) // BM
                    for t in cutlass.range(0, nt, 1, unroll=1):
                        rr = c - t * BM
                        if rr > I32(BM):
                            rr = I32(BM)
                        mWk[0, tac + t] = ee
                        mWk[1, tac + t] = acc + t * BM
                        mWk[2, tac + t] = rr
                    acc = acc + c
                    tac = tac + nt
            cute.arch.sync_threads()
            for i in cutlass.range(tid, P, NTR, unroll=1):
                e = mIds[i]
                if e >= I32(0):
                    if e < I32(E):
                        slot = cute.arch.atomic_add(
                            scnt.iterator + e, I32(1), scope="cta"
                        )
                        pos = soff[e] + slot
                        mPt[pos] = I32(i // TOPK)
                        mPw[pos] = mW[i]
        else:
            idx = (bid - I32(1)) * NTHR + tid
            if idx < I32(NZ):
                rz = cute.make_rmem_tensor(cute.make_layout(8), BF16)
                for j in cutlass.range_constexpr(8):
                    rz[j] = BF16(0.0)
                cute.autovec_copy(
                    rz,
                    cute.make_tensor(mOut.iterator + I64(idx) * 8, cute.make_layout(8)),
                )
            else:
                q = idx - I32(NZ)
                if q < I32(NQ):
                    nch = H // 64
                    tk_ = q // nch
                    c = q % nch
                    g = mGs[0]
                    rx = cute.make_rmem_tensor(cute.make_layout(64), BF16)
                    cute.autovec_copy(
                        cute.make_tensor(
                            mX.iterator + (I64(tk_) * H + I64(c) * 64),
                            cute.make_layout(64),
                        ),
                        rx,
                    )
                    v = cute.make_rmem_tensor(cute.make_layout(64), F32)
                    for j in cutlass.range_constexpr(64):
                        v[j] = rx[j].to(F32)
                    sreg = cute.make_rmem_tensor(cute.make_layout(4), E4M3)
                    sbyt = cute.recast_tensor(sreg, U8)
                    for b in cutlass.range_constexpr(4):
                        am = F32(0.0)
                        for j in cutlass.range_constexpr(16):
                            x = v[b * 16 + j]
                            am = cute.arch.fmax(am, cute.arch.fmax(x, -x))
                        sc = -cute.arch.fmax(-(am * (g * F32(1.0 / 6.0))), F32(-448.0))
                        sbyt[b] = U8(_e4m3_byte(sc))
                    rw = cute.make_rmem_tensor(cute.make_layout(8), I32)
                    for b in cutlass.range_constexpr(4):
                        ratio = g / cute.arch.fmax(sreg[b].to(F32), F32(1.0e-20))
                        for w in cutlass.range_constexpr(2):
                            rw[b * 2 + w] = _pack_fp4x8(v, b * 16 + w * 8, ratio)
                    cute.autovec_copy(
                        rw,
                        cute.make_tensor(
                            mAqW.iterator + (I64(tk_) * (H // 8) + I64(c) * 8),
                            cute.make_layout(8),
                        ),
                    )
                    cute.autovec_copy(
                        sbyt,
                        cute.make_tensor(
                            mSfB.iterator + (I64(tk_) * (H // 16) + I64(c) * 4),
                            cute.make_layout(4),
                        ),
                    )

    @cute.kernel
    def k_act(mH: cute.Tensor, mGs: cute.Tensor, mAqW: cute.Tensor, mSfB: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * NTHR + tid
        nch = I // 32
        if idx < I32(P * nch):
            p = idx // nch
            c = idx % nch
            g = mGs[0]
            base = I64(p) * N13 + I64(c) * 32
            v = cute.make_rmem_tensor(cute.make_layout(32), F32)
            cute.autovec_copy(
                cute.make_tensor(mH.iterator + base, cute.make_layout(32)), v
            )
            if cutlass.const_expr(swiglu):
                ru = cute.make_rmem_tensor(cute.make_layout(32), F32)
                cute.autovec_copy(
                    cute.make_tensor(mH.iterator + (base + I), cute.make_layout(32)), ru
                )
                for j in cutlass.range_constexpr(32):
                    x = v[j]
                    v[j] = ((x / (cute.exp(-x) + F32(1.0))) * ru[j]).to(BF16).to(F32)
            else:
                for j in cutlass.range_constexpr(32):
                    x = cute.arch.fmax(v[j], F32(0.0))
                    v[j] = (x * x).to(BF16).to(F32)
            wbase = I64(p) * (I // 8) + I64(c) * 4
            sbase = I64(p) * (I // 16) + I64(c) * 2
            sreg = cute.make_rmem_tensor(cute.make_layout(2), E4M3)
            sbyt = cute.recast_tensor(sreg, U8)
            for b in cutlass.range_constexpr(2):
                am = F32(0.0)
                for j in cutlass.range_constexpr(16):
                    x = v[b * 16 + j]
                    am = cute.arch.fmax(am, cute.arch.fmax(x, -x))
                sc = -cute.arch.fmax(-(am * (g * F32(1.0 / 6.0))), F32(-448.0))
                sbb = _e4m3_byte(sc)
                sbyt[b] = U8(sbb)
                mSfB[sbase + b] = U8(sbb)
            for b in cutlass.range_constexpr(2):
                ratio = g / cute.arch.fmax(sreg[b].to(F32), F32(1.0e-20))
                for w in cutlass.range_constexpr(2):
                    mAqW[wbase + b * 2 + w] = _pack_fp4x8(v, b * 16 + w * 8, ratio)

    # --------------------------------------------------------------- grouped GEMM
    def gemm_kernel(
        TK, ST, K, NPAD, NCOL, is2, fuse=False, gath=False, epad=0, NT=1, dbase=0
    ):
        sfa_words_total = (K // 64) * BM
        sfb_words_total = (TK // 64) * BN * ST
        nk = TK // 64
        NKT = K // 64
        KB = TK // 64
        tpr = max(4, TK // 32)
        rows_pass = NTHR // tpr
        cp_per = TK // tpr
        rows_passA = min(BM, rows_pass)
        tprA = NTHR // rows_passA
        cp_perA = TK // tprA
        npassA = BM // rows_passA
        alA = min(16, max(4, cp_perA // 2))
        k_tiles = K // TK
        nsfa = BM * (K // 64)
        nsfb = BN * nk
        reps_a = (nsfa + NTHR - 1) // NTHR
        reps_b = max(1, nsfb // NTHR)
        NPB = NPAD // 128
        NVAL = BM * BN // NTHR  # accumulator values per thread
        HALFV = NVAL * 64 // BN  # values belonging to one 64-wide N half
        NHALF = BN // 64  # number of 64-wide N halves
        NCH = (BM * 8) // NTHR  # 16B output chunks per thread per half
        CPR = 64 // 8  # 16B chunks per row in a half
        nfuse = 64 * nk
        reps_f = max(1, nfuse // NTHR)
        sfb_flat = (NCOL % 128 == 0) and not fuse
        nb16 = nk * 32

        # ---- experimental compressed block-scale staging geometry ----
        # One 32-byte physical group per warp and 16 groups per 512 B swizzled
        # scale block, so one pipeline stage decodes (2 if fused else 1) * 16 * nk
        # groups and every warp takes the same number of them.
        # The mask is per projection *and per scale order*, not per launch: 1 gate,
        # 2 up, 4 down decode a physically ordered container, 8 gate / 16 up decode a
        # tile-ordered one.  GEMM1 (the fused SwiGLU path) is compiled with a staging
        # loop for each order it was asked to read, GEMM2 only when down is, and
        # inside GEMM1 each half of the fused pair is enabled on its own -- a launch
        # that decodes gate and copies up with cp.async is a legal, different thing
        # from either extreme.  Bits 8/16 belong to the fused staging alone, so no
        # other tactic can be handed tile-ordered data.
        csf_a = (csf >> (CSF_GATE if fuse else CSF_DOWN)) & 1
        csf_b = (csf >> CSF_UP) & 1 if fuse else csf_a
        csf_c = (csf >> CSF_GATE_TILE) & 1 if fuse else 0
        csf_d = (csf >> CSF_UP_TILE) & 1 if fuse else 0
        csf_on = bool(csf_a or csf_b or csf_c or csf_d)
        if csf_on and not (fuse or sfb_flat):
            raise NotImplementedError(
                "CSF staging covers the fused SwiGLU and flat NCOL % 128 paths only."
            )
        kind0 = CSF_GATE if fuse else CSF_DOWN
        perk = CSF_GROUPS * nk
        grpw = (2 if fuse else 1) * perk // (NTHR // 32)
        # one tile-order group per lane, 16 lanes per warp per round, gate and up in
        # opposite half-warps: nk groups of each kind per warp, so ceil(nk/16) rounds
        trnd = max(1, (CSF_TGROUPS * nk // (NTHR // 32) + 15) // 16)
        sfb_stage = nk * CSF_PHYS

        @cute.kernel
        def kern(
            mA: cute.Tensor,
            mSFA: cute.Tensor,
            mB: cute.Tensor,
            mSFB: cute.Tensor,
            mGsW: cute.Tensor,
            mGsA: cute.Tensor,
            mWk: cute.Tensor,
            mMeta: cute.Tensor,
            mOut: cute.Tensor,
            mPw: cute.Tensor,
            mPt: cute.Tensor,
            mQw: cute.Tensor,
            mQs: cute.Tensor,
            mG2: cute.Tensor,
            mBlob: cute.Tensor,
            mBlobW: cute.Tensor,
            mDesc: cute.Tensor,
            mDbg: cute.Tensor,
        ):
            tid, _, _ = cute.arch.thread_idx()
            ntile, widx0, _ = cute.arch.block_idx()

            tiled_mma = make_mma(TK)
            a_lay = ab_smem_layout(TK, ST, BM)
            b_lay = ab_smem_layout(TK, ST, BN)
            # Expert weights and their block scales are pure streaming traffic: no CTA
            # ever revisits a byte, so bypass L1 (.cg) and leave the whole L1 working
            # set to the gathered activations.  cache=global only accepts 128b cp.async
            # on SM12x, hence the width gate.
            wop = (
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
                if cp_per * 4 >= 128
                else cpasync.CopyG2SOp()
            )
            cp_atom = cute.make_copy_atom(wop, FP4, num_bits_per_copy=cp_per * 4)
            cp_atomA = cute.make_copy_atom(
                cpasync.CopyG2SOp(), FP4, num_bits_per_copy=cp_perA * 4
            )
            cp4 = cute.make_copy_atom(cpasync.CopyG2SOp(), U32, num_bits_per_copy=32)
            cp16 = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                U32,
                num_bits_per_copy=128,
            )
            cp8 = cute.make_copy_atom(cpasync.CopyG2SOp(), U32, num_bits_per_copy=64)
            tiled_cp = cute.make_tiled_copy_tv(
                cp_atom,
                cute.make_ordered_layout((rows_pass, tpr), order=(1, 0)),
                cute.make_layout((1, cp_per)),
            )
            tiled_cpA = cute.make_tiled_copy_tv(
                cp_atomA,
                cute.make_ordered_layout((rows_passA, tprA), order=(1, 0)),
                cute.make_layout((1, cp_perA)),
            )
            ldm_atom = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), FP4
            )
            sf_cp_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), E4M3)
            sm_cp_A = cute.make_tiled_copy_A(ldm_atom, tiled_mma)
            sm_cp_B = cute.make_tiled_copy_B(ldm_atom, tiled_mma)
            sm_cp_SFA = cute.make_tiled_copy(
                sf_cp_atom,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            sm_cp_SFB = cute.make_tiled_copy(
                sf_cp_atom,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )

            smem = utils.SmemAllocator()
            sA = smem.allocate_tensor(
                FP4, a_lay.outer, byte_alignment=1024, swizzle=a_lay.inner
            )
            sB = smem.allocate_tensor(
                FP4, b_lay.outer, byte_alignment=1024, swizzle=b_lay.inner
            )
            if cutlass.const_expr(gath):
                stok = smem.allocate_tensor(
                    I32, cute.make_layout(BM), byte_alignment=16
                )
            if cutlass.const_expr(is2):
                srw = smem.allocate_tensor(F32, cute.make_layout(BM), byte_alignment=16)
                stk = smem.allocate_tensor(I32, cute.make_layout(BM), byte_alignment=16)
            sfa_w = smem.allocate_tensor(
                U32, cute.make_layout(sfa_words_total), byte_alignment=1024
            )
            sfb_w = smem.allocate_tensor(
                U32, cute.make_layout(sfb_words_total), byte_alignment=16
            )
            if cutlass.const_expr(epad > 0):
                smem.allocate_tensor(
                    U32, cute.make_layout(epad // 4), byte_alignment=16
                )
            if cutlass.const_expr(fuse):
                sEp = cute.make_tensor(
                    cute.recast_ptr(sfa_w.iterator, dtype=BF16),
                    cute.make_layout((BM, 64), stride=(64, 1)),
                )
            if cutlass.const_expr(is2):
                sEp2 = cute.make_tensor(
                    cute.recast_ptr(sfa_w.iterator, dtype=BF16),
                    cute.make_layout((BM, 64), stride=(64, 1)),
                )
            # The activation scales of one work item are staged for the whole K at
            # once: a k-tile window of this layout is bit-identical to the per-stage
            # layout, so the mainloop simply indexes k-tile kt instead of kt % ST.
            sSFA = cute.make_tensor(
                cute.recast_ptr(sfa_w.iterator, dtype=E4M3),
                _sf_mma_layout(BM, TK, k_tiles),
            )
            sSFB = cute.make_tensor(
                cute.recast_ptr(sfb_w.iterator, dtype=E4M3), _sf_mma_layout(BN, TK, ST)
            )
            # Byte view of the same staging tile: the compressed path writes its
            # decoded scales into the positions the donor's cp.async copies use,
            # so no shared memory is added and the variant compiles at the raw
            # control's own TK/ST.
            if cutlass.const_expr(csf_on or dbg):
                sfb_b = cute.make_tensor(
                    cute.recast_ptr(sfb_w.iterator, dtype=U8),
                    cute.make_layout(sfb_stage * ST),
                )
                wln = tid >> 5
                ln = tid & 31
                par = ntile & I32(1)

            thr_mma = tiled_mma.get_slice(tid)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            vv = thr_mma.thr_layout_vmnk.get_flat_coord(tid)
            fa = cute.make_tensor(
                sSFA.iterator,
                sm120_utils.thrfrg_SFA(sSFA[None, None, 0].layout, thr_mma),
            )
            tCrSFA = coop_frag(fa[(vv[0], (vv[1], vv[3])), (None, None)])
            fb = cute.make_tensor(
                sSFB.iterator,
                sm120_utils.thrfrg_SFB(sSFB[None, None, 0].layout, thr_mma),
            )
            tCrSFB = coop_frag(fb[(vv[0], (vv[2], vv[3])), (None, None)])

            ta = sm_cp_A.get_slice(tid)
            tb = sm_cp_B.get_slice(tid)
            tsa = sm_cp_SFA.get_slice(tid)
            tsb = sm_cp_SFB.get_slice(tid)
            tCsA_v = ta.partition_S(sA)
            tCrA_v = ta.retile(tCrA)
            tCsB_v = tb.partition_S(sB)
            tCrB_v = tb.retile(tCrB)
            tCsSFA_v = tsa.partition_S(sSFA)
            tCrSFA_v = tsa.retile(tCrSFA)
            tCsSFB_v = tsb.partition_S(sSFB)
            tCrSFB_v = tsb.retile(tCrSFB)
            thr_cp = tiled_cp.get_slice(tid)
            thr_cpA = tiled_cpA.get_slice(tid)
            srcl = cute.make_layout(((cp_perA, 1),), stride=((1, 0),))

            for widx in cutlass.range(widx0, mMeta[0], GY, unroll=1):
                # Only a reused CTA needs to fence the preceding epilogue before its
                # next prologue overwrites the shared A/B/scale stages.
                if widx != widx0:
                    cute.arch.sync_threads()
                e = mWk[0, widx]
                r0 = mWk[1, widx]
                rows = mWk[2, widx]
                if cutlass.const_expr(fuse):
                    n0 = I32(ntile) * 64
                else:
                    n0 = I32(ntile) * BN
                    if n0 > I32(NCOL - BN):
                        n0 = I32(NCOL - BN)

                if cutlass.const_expr(csf_on):
                    # The container offsets of the matrices this kernel stages, read
                    # once per work item: the first set is kind0 (gate, or down), the
                    # second is the up half and a duplicate of the first otherwise.
                    # Bit 8 of the flags word says compressed, which is also the
                    # skip bit of the donor's cp.async staging for that matrix.
                    rb = n0 // 128
                    dw = _csf_dw2(mDesc, e, kind0, 1 if fuse else 0)
                    # A raw matrix's prepared bytes are inside the container, at the
                    # offset its descriptor names in word 0 (where an encoded matrix
                    # keeps its code offset): the layer released its prepared scale
                    # tensors, so the donor's expert-slab base is not resident to copy
                    # from.  Word offsets, so shift the byte offset by two.
                    raw_a = I64(dw[0]) >> 2
                    raw_b = I64(dw[5]) >> 2
                    # the runtime raw-fallback flag, and'd with the mask bit of the
                    # order this matrix was actually packed in: a matrix inside an
                    # enabled projection can still be flagged raw by the packer, a
                    # matrix in a disabled projection is cp.async'd however the
                    # descriptor reads, and a tile-ordered matrix in a launch that only
                    # enabled the physical-order bit is cp.async'd too
                    skpa = (((dw[4] >> 8) & 1) & csf_a) | (((dw[4] >> 9) & 1) & csf_c)
                    skpb = (((dw[9] >> 8) & 1) & csf_b) | (((dw[9] >> 9) & 1) & csf_d)

                if cutlass.const_expr(gath):
                    if tid < I32(BM):
                        tkv = I32(0)
                        if tid < rows:
                            tkv = mPt[r0 + tid]
                        stok[tid] = tkv
                    cute.arch.sync_threads()
                gA_u8 = cute.make_tensor(
                    _gp(mA, U8, I64(r0) * (K // 2)),
                    cute.make_layout((BM, K // 2), stride=(K // 2, 1)),
                )
                gA = cute.local_tile(
                    cute.recast_tensor(gA_u8, FP4), (BM, TK), (0, None)
                )
                abase = mA.iterator.toint() + I64((tid % tprA) * (cp_perA // 2))
                arow = tid // tprA
                if cutlass.const_expr(fuse):
                    gB_u8 = cute.make_tensor(
                        _gp(mB, U8, (I64(e) * NCOL + I64(n0)) * (K // 2)),
                        cute.make_layout(
                            ((64, 2), K // 2), stride=((K // 2, I * (K // 2)), 1)
                        ),
                    )
                else:
                    gB_u8 = cute.make_tensor(
                        _gp(mB, U8, (I64(e) * NCOL + I64(n0)) * (K // 2)),
                        cute.make_layout((BN, K // 2), stride=(K // 2, 1)),
                    )
                gB = cute.local_tile(
                    cute.recast_tensor(gB_u8, FP4), (BN, TK), (0, None)
                )
                tAg = thr_cpA.partition_S(gA)
                tAs = thr_cpA.partition_D(sA)
                tBg = thr_cp.partition_S(gB)
                tBs = thr_cp.partition_D(sB)

                sfa_row0 = I64(0)
                if cutlass.const_expr(not gath):
                    sfa_row0 = I64(r0) * NKT
                sfb_exp = I64(e) * (NPB * NKT * 128)

                # Activation block scales for the whole K in one coalesced pass.  The
                # k-groups of a row are adjacent words, so walking them inside a thread
                # group gives every warp a contiguous run instead of BM distinct
                # rows of one 32 B sector each.
                for it in cutlass.range_constexpr(reps_a):
                    sidx = tid + it * NTHR
                    m = sidx // NKT
                    g = sidx % NKT
                    if cutlass.const_expr(gath):
                        mr0 = I64(stok[m % BM])
                    else:
                        mr0 = I64(m)
                    if I32(m) < rows:
                        cute.copy(
                            cp4,
                            cute.make_tensor(
                                _gp(mSFA, U32, (sfa_row0 + mr0 * NKT + I64(g)) * 4, 4),
                                cute.make_layout(1),
                            ),
                            cute.make_tensor(
                                sfa_w.iterator
                                + ((m % 32) * (BM // 32) + (m // 32) + g * BM),
                                cute.make_layout(1),
                            ),
                        )
                cute.arch.cp_async_commit_group()

                for s in cutlass.range_constexpr(ST - 1):
                    if cutlass.const_expr(s < k_tiles):
                        if cutlass.const_expr(gath):
                            for ip in cutlass.range_constexpr(npassA):
                                mrw = arow + I32(ip * rows_passA)
                                if mrw < rows:
                                    cute.copy(
                                        cp_atomA,
                                        cute.make_tensor(
                                            cute.recast_ptr(
                                                cute.make_ptr(
                                                    U8,
                                                    abase
                                                    + I64(stok[mrw]) * (K // 2)
                                                    + I64(s * (TK // 2)),
                                                    cute.AddressSpace.gmem,
                                                    assumed_align=alA,
                                                ),
                                                dtype=FP4,
                                            ),
                                            srcl,
                                        ),
                                        tAs[None, ip, 0, s],
                                    )
                        else:
                            if I32(tid // tprA) < rows:
                                cute.copy(
                                    cp_atomA,
                                    tAg[None, None, None, s],
                                    tAs[None, None, None, s],
                                )
                        cute.copy(
                            cp_atom, tBg[None, None, None, s], tBs[None, None, None, s]
                        )
                        if cutlass.const_expr((csf_a or csf_b) and sfb_flat):
                            _csf_stage_down(
                                mBlob,
                                mBlobW,
                                sfb_w,
                                dw,
                                s,
                                s * nk,
                                rb,
                                wln,
                                ln,
                                par,
                                nk,
                                NKT,
                                kind0,
                                grpw,
                                4,
                                NTHR,
                                sfb_stage,
                                False,
                                csf_a,
                                csf_b,
                            )

                        if cutlass.const_expr(sfb_flat):
                            lim = nb16 * (1 - skpa) if csf_on else nb16
                            if tid < I32(lim):
                                wof = tid * 4
                                cgf = wof // 128
                                off = wof % 128
                                blk16 = I64(n0 // 128) * (NKT * 128)
                                col16 = I64(s * nk + cgf) * 128 + I64(off)
                                dst16 = cgf * 128 + off + s * (nk * 128)
                                if cutlass.const_expr(csf_on):
                                    # A raw matrix's own prepared bytes are inside the
                                    # container, at the word offset its descriptor names,
                                    # and an encoded matrix this launch left undecoded is
                                    # still in the prepared slab the donor addressed; the
                                    # shared-memory destination is the same either way.
                                    if _csf_raw(dw[4]):
                                        _cp16seg(
                                            cp16,
                                            mBlobW,
                                            sfb_w,
                                            raw_a + blk16 + col16,
                                            dst16,
                                        )
                                    else:
                                        _cp16seg(
                                            cp16,
                                            mSFB,
                                            sfb_w,
                                            sfb_exp + blk16 + col16,
                                            dst16,
                                        )
                                else:
                                    _cp16seg(
                                        cp16,
                                        mSFB,
                                        sfb_w,
                                        sfb_exp + blk16 + col16,
                                        dst16,
                                    )
                        elif cutlass.const_expr(fuse):
                            if cutlass.const_expr(csf_a or csf_b):
                                _csf_stage(
                                    mBlob,
                                    mBlobW,
                                    sfb_b,
                                    dw,
                                    s,
                                    s * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    grpw,
                                    sfb_stage,
                                    True,
                                    csf_a,
                                    csf_b,
                                )
                            if cutlass.const_expr(csf_c or csf_d):
                                _csf_stage_tile(
                                    mBlob,
                                    mBlobW,
                                    sfb_w,
                                    dw,
                                    s,
                                    s * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    trnd,
                                    sfb_stage,
                                    csf_c,
                                    csf_d,
                                )

                            for it in cutlass.range_constexpr(reps_f):
                                fidx = (tid % nfuse) + it * NTHR
                                hh = fidx // (32 * nk)
                                cg = (fidx // 32) % nk
                                cc = fidx % 32
                                # gate rows start at n0 and up rows at I + n0; each
                                # half has its own 64-row slot in its 128-row block
                                nrow = I32(n0) + hh * I
                                hb8 = ((nrow % 128) // 64) * 2
                                col = I64(s * nk + cg) * 128 + I64(cc * 4 + hb8)
                                stock = sfb_exp + (I64(nrow) // 128) * (NKT * 128) + col
                                if cutlass.const_expr(csf_on):
                                    # One base per matrix of the fused pair, and the block
                                    # index inside that matrix: the donor's ``nrow`` carries
                                    # the kind offset, which for a raw half-segment of an
                                    # encoded container belongs to the matrix's own rows.
                                    # ``rb`` is it exactly, because the geometry gate
                                    # requires an intermediate size that is a multiple of
                                    # 128 and an even split of the prepared w13 grid.
                                    take = (skpa + (skpb - skpa) * hh) == 0
                                    raw = (
                                        _csf_raw(dw[4])
                                        + (_csf_raw(dw[9]) - _csf_raw(dw[4])) * hh
                                    )
                                    sb = (
                                        raw_a
                                        + (raw_b - raw_a) * hh
                                        + rb * (NKT * 128)
                                        + col
                                    )
                                else:
                                    take = True
                                    raw = 0
                                    sb = stock
                                dstw = cg * 128 + cc * 4 + hh * 2 + s * (nk * 128)
                                if take:
                                    # Raw bytes come from the container; encoded bytes this
                                    # launch left undecoded come from the prepared slab.
                                    if raw:
                                        _cp8seg(cp8, mBlobW, sfb_w, sb, dstw)
                                    else:
                                        _cp8seg(cp8, mSFB, sfb_w, stock, dstw)
                        else:
                            for it in cutlass.range_constexpr(reps_b):
                                sidx = (tid % nsfb) + it * NTHR
                                cg = sidx // BN
                                m = sidx % BN
                                dst = (
                                    (m % 32) * 4 + (m // 32) + cg * 128 + s * (nk * 128)
                                )
                                nrow = n0 + I32(m)
                                col = I64(s * nk + cg) * 128 + I64(
                                    (nrow % 32) * 4 + ((nrow // 32) % 4)
                                )
                                blk = I64(nrow // 128) * (NKT * 128)
                                if cutlass.const_expr(csf_on):
                                    # The same choice as the 8-byte and 16-byte sites: raw
                                    # bytes live in the container, undecoded encoded bytes
                                    # live in the prepared slab.
                                    if _csf_raw(dw[4]):
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mBlobW,
                                                    U32,
                                                    (raw_a + rb * (NKT * 128) + col)
                                                    * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                                    else:
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mSFB,
                                                    U32,
                                                    (sfb_exp + blk + col) * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                                else:
                                    cute.copy(
                                        cp4,
                                        cute.make_tensor(
                                            _gp(
                                                mSFB, U32, (sfb_exp + blk + col) * 4, 4
                                            ),
                                            cute.make_layout(1),
                                        ),
                                        cute.make_tensor(
                                            sfb_w.iterator + dst, cute.make_layout(1)
                                        ),
                                    )
                    cute.arch.cp_async_commit_group()

                idt = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
                acc = cute.make_rmem_tensor(idt.shape, F32)
                acc.fill(0.0)

                # If the prologue already covers every K tile, nothing more is copied,
                # so the per-tile barrier pair collapses into a single wait.
                if cutlass.const_expr(k_tiles <= ST - 1):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                # A depth-two unroll exposes independent K iterations at a moderate
                # code-size and register cost.
                for kt in cutlass.range(0, k_tiles, 1, unroll=2):
                    if cutlass.const_expr(k_tiles > ST - 1):
                        cute.arch.cp_async_wait_group(ST - 2)
                        cute.arch.sync_threads()
                    if cutlass.const_expr(dbg):
                        # After the barrier that retires the stage's arrival, before
                        # the refill overwrites the slot: the exact bytes the MMA is
                        # about to read, for the raw and the compressed variant.
                        _dbg_tile(
                            mDbg,
                            sfb_b,
                            dbase,
                            NT,
                            k_tiles,
                            sfb_stage,
                            NTHR,
                            kt,
                            kt % ST,
                            widx,
                            ntile,
                            tid,
                        )
                    nxt = kt + (ST - 1)
                    if nxt < I32(k_tiles):
                        nst = nxt % ST
                        if cutlass.const_expr(gath):
                            for ip in cutlass.range_constexpr(npassA):
                                mrw = arow + I32(ip * rows_passA)
                                if mrw < rows:
                                    cute.copy(
                                        cp_atomA,
                                        cute.make_tensor(
                                            cute.recast_ptr(
                                                cute.make_ptr(
                                                    U8,
                                                    abase
                                                    + I64(stok[mrw]) * (K // 2)
                                                    + I64(nxt) * (TK // 2),
                                                    cute.AddressSpace.gmem,
                                                    assumed_align=alA,
                                                ),
                                                dtype=FP4,
                                            ),
                                            srcl,
                                        ),
                                        tAs[None, ip, 0, nst],
                                    )
                        else:
                            if I32(tid // tprA) < rows:
                                cute.copy(
                                    cp_atomA,
                                    tAg[None, None, None, nxt],
                                    tAs[None, None, None, nst],
                                )
                        cute.copy(
                            cp_atom,
                            tBg[None, None, None, nxt],
                            tBs[None, None, None, nst],
                        )
                        if cutlass.const_expr((csf_a or csf_b) and sfb_flat):
                            _csf_stage_down(
                                mBlob,
                                mBlobW,
                                sfb_w,
                                dw,
                                nst,
                                nxt * nk,
                                rb,
                                wln,
                                ln,
                                par,
                                nk,
                                NKT,
                                kind0,
                                grpw,
                                4,
                                NTHR,
                                sfb_stage,
                                False,
                                csf_a,
                                csf_b,
                            )

                        if cutlass.const_expr(sfb_flat):
                            lim = nb16 * (1 - skpa) if csf_on else nb16
                            if tid < I32(lim):
                                wof = tid * 4
                                cgf = wof // 128
                                off = wof % 128
                                blk16 = I64(n0 // 128) * (NKT * 128)
                                col16 = I64(nxt * nk + cgf) * 128 + I64(off)
                                dst16 = cgf * 128 + off + nst * (nk * 128)
                                if cutlass.const_expr(csf_on):
                                    # A raw matrix's own prepared bytes are inside the
                                    # container, at the word offset its descriptor names,
                                    # and an encoded matrix this launch left undecoded is
                                    # still in the prepared slab the donor addressed; the
                                    # shared-memory destination is the same either way.
                                    if _csf_raw(dw[4]):
                                        _cp16seg(
                                            cp16,
                                            mBlobW,
                                            sfb_w,
                                            raw_a + blk16 + col16,
                                            dst16,
                                        )
                                    else:
                                        _cp16seg(
                                            cp16,
                                            mSFB,
                                            sfb_w,
                                            sfb_exp + blk16 + col16,
                                            dst16,
                                        )
                                else:
                                    _cp16seg(
                                        cp16,
                                        mSFB,
                                        sfb_w,
                                        sfb_exp + blk16 + col16,
                                        dst16,
                                    )
                        elif cutlass.const_expr(fuse):
                            if cutlass.const_expr(csf_a or csf_b):
                                _csf_stage(
                                    mBlob,
                                    mBlobW,
                                    sfb_b,
                                    dw,
                                    nst,
                                    nxt * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    grpw,
                                    sfb_stage,
                                    True,
                                    csf_a,
                                    csf_b,
                                )
                            if cutlass.const_expr(csf_c or csf_d):
                                _csf_stage_tile(
                                    mBlob,
                                    mBlobW,
                                    sfb_w,
                                    dw,
                                    nst,
                                    nxt * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    trnd,
                                    sfb_stage,
                                    csf_c,
                                    csf_d,
                                )

                            for it in cutlass.range_constexpr(reps_f):
                                fidx = (tid % nfuse) + it * NTHR
                                hh = fidx // (32 * nk)
                                cg = (fidx // 32) % nk
                                cc = fidx % 32
                                # gate rows start at n0 and up rows at I + n0; each
                                # half has its own 64-row slot in its 128-row block
                                nrow = I32(n0) + hh * I
                                hb8 = ((nrow % 128) // 64) * 2
                                col = I64(nxt * nk + cg) * 128 + I64(cc * 4 + hb8)
                                stock = sfb_exp + (I64(nrow) // 128) * (NKT * 128) + col
                                if cutlass.const_expr(csf_on):
                                    # One base per matrix of the fused pair, and the block
                                    # index inside that matrix: the donor's ``nrow`` carries
                                    # the kind offset, which for a raw half-segment of an
                                    # encoded container belongs to the matrix's own rows.
                                    # ``rb`` is it exactly, because the geometry gate
                                    # requires an intermediate size that is a multiple of
                                    # 128 and an even split of the prepared w13 grid.
                                    take = (skpa + (skpb - skpa) * hh) == 0
                                    raw = (
                                        _csf_raw(dw[4])
                                        + (_csf_raw(dw[9]) - _csf_raw(dw[4])) * hh
                                    )
                                    sb = (
                                        raw_a
                                        + (raw_b - raw_a) * hh
                                        + rb * (NKT * 128)
                                        + col
                                    )
                                else:
                                    take = True
                                    raw = 0
                                    sb = stock
                                dstw = cg * 128 + cc * 4 + hh * 2 + nst * (nk * 128)
                                if take:
                                    # Raw bytes come from the container; encoded bytes this
                                    # launch left undecoded come from the prepared slab.
                                    if raw:
                                        _cp8seg(cp8, mBlobW, sfb_w, sb, dstw)
                                    else:
                                        _cp8seg(cp8, mSFB, sfb_w, stock, dstw)
                        else:
                            for it in cutlass.range_constexpr(reps_b):
                                sidx = (tid % nsfb) + it * NTHR
                                cg = sidx // BN
                                m = sidx % BN
                                dst = (
                                    (m % 32) * 4
                                    + (m // 32)
                                    + cg * 128
                                    + nst * (nk * 128)
                                )
                                nrow = n0 + I32(m)
                                col = I64(nxt * nk + cg) * 128 + I64(
                                    (nrow % 32) * 4 + ((nrow // 32) % 4)
                                )
                                blk = I64(nrow // 128) * (NKT * 128)
                                if cutlass.const_expr(csf_on):
                                    # The same choice as the 8-byte and 16-byte sites: raw
                                    # bytes live in the container, undecoded encoded bytes
                                    # live in the prepared slab.
                                    if _csf_raw(dw[4]):
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mBlobW,
                                                    U32,
                                                    (raw_a + rb * (NKT * 128) + col)
                                                    * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                                    else:
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mSFB,
                                                    U32,
                                                    (sfb_exp + blk + col) * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                                else:
                                    cute.copy(
                                        cp4,
                                        cute.make_tensor(
                                            _gp(
                                                mSFB, U32, (sfb_exp + blk + col) * 4, 4
                                            ),
                                            cute.make_layout(1),
                                        ),
                                        cute.make_tensor(
                                            sfb_w.iterator + dst, cute.make_layout(1)
                                        ),
                                    )
                    cute.arch.cp_async_commit_group()
                    st = kt % ST
                    for kb in cutlass.range_constexpr(KB):
                        cute.copy(
                            sm_cp_A, tCsA_v[None, None, kb, st], tCrA_v[None, None, kb]
                        )
                        cute.copy(
                            sm_cp_B, tCsB_v[None, None, kb, st], tCrB_v[None, None, kb]
                        )
                        cute.copy(
                            sm_cp_SFA,
                            cute.filter_zeros(tCsSFA_v[None, None, None, kt])[
                                None, None, kb
                            ],
                            cute.filter_zeros(tCrSFA_v)[None, None, kb],
                        )
                        cute.copy(
                            sm_cp_SFB,
                            cute.filter_zeros(tCsSFB_v[None, None, None, st])[
                                None, None, kb
                            ],
                            cute.filter_zeros(tCrSFB_v)[None, None, kb],
                        )
                        cute.gemm(
                            tiled_mma,
                            acc,
                            [tCrA[None, None, kb], tCrSFA[None, None, kb]],
                            [tCrB[None, None, kb], tCrSFB[None, None, kb]],
                            acc,
                        )

                scale = mGsW[e] / mGsA[0]
                if cutlass.const_expr(fuse):
                    MN = BN // 32
                    VM = (BM * BN // NTHR) // MN
                    cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(2 * VM):
                        gv = acc[i] * scale
                        uv = acc[i + 2 * VM] * scale
                        av = (gv / (cute.exp(-gv) + F32(1.0))) * uv
                        sEp[idt[i][0], idt[i][1]] = av.to(BF16)
                    cute.arch.sync_threads()
                    mq = tid // 4
                    bq = tid % 4
                    if mq < rows:
                        g2 = mG2[0]
                        rv = cute.make_rmem_tensor(cute.make_layout(16), BF16)
                        cute.autovec_copy(
                            cute.make_tensor(
                                sEp.iterator + (mq * 64 + bq * 16), cute.make_layout(16)
                            ),
                            rv,
                        )
                        vq = cute.make_rmem_tensor(cute.make_layout(16), F32)
                        am = F32(0.0)
                        for j in cutlass.range_constexpr(16):
                            vq[j] = rv[j].to(F32)
                            am = cute.arch.fmax(am, cute.arch.fmax(vq[j], -vq[j]))
                        sc = -cute.arch.fmax(-(am * (g2 * F32(1.0 / 6.0))), F32(-448.0))
                        sbb = _e4m3_byte(sc)
                        sreg = cute.make_rmem_tensor(cute.make_layout(1), E4M3)
                        cute.recast_tensor(sreg, U8)[0] = U8(sbb)
                        mQs[I64(r0 + mq) * (I // 16) + I64(n0 // 16 + bq)] = U8(sbb)
                        ratio = g2 / cute.arch.fmax(sreg[0].to(F32), F32(1.0e-20))
                        wb = I64(r0 + mq) * (I // 8) + I64(n0 // 8 + bq * 2)
                        for w in cutlass.range_constexpr(2):
                            mQw[wb + w] = _pack_fp4x8(vq, w * 8, ratio)
                elif cutlass.const_expr(is2):
                    obase = mOut.iterator.toint()
                    if tid < I32(BM):
                        rwv = F32(0.0)
                        tkv = I32(0)
                        if tid < rows:
                            rwv = mPw[r0 + tid] * scale
                            tkv = mPt[r0 + tid]
                        srw[tid] = rwv
                        stk[tid] = tkv
                    for hf in cutlass.range_constexpr(NHALF):
                        cute.arch.sync_threads()
                        for i in cutlass.range_constexpr(hf * HALFV, (hf + 1) * HALFV):
                            m = idt[i][0]
                            sEp2[m, idt[i][1] - hf * 64] = (acc[i] * srw[m]).to(BF16)
                        cute.arch.sync_threads()
                        for ch in cutlass.range_constexpr(NCH):
                            ii = tid + ch * NTHR
                            m = ii // CPR
                            j = ii % CPR
                            if m < rows:
                                rv = cute.make_rmem_tensor(cute.make_layout(4), I32)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        _sw(sEp2.iterator, m * 32 + j * 4, 16),
                                        cute.make_layout(4),
                                    ),
                                    rv,
                                )
                                adr = (
                                    obase
                                    + (I64(stk[m]) * NCOL + I64(n0 + hf * 64 + j * 8))
                                    * 2
                                )
                                _red_v4(adr, rv[0], rv[1], rv[2], rv[3])
                else:
                    gC = cute.make_tensor(
                        _gp(mOut, F32, (I64(r0) * NCOL + I64(n0)) * 4),
                        cute.make_layout((BM, BN), stride=(NCOL, 1)),
                    )
                    tCgC = thr_mma.partition_C(gC)
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        m = idt[i][0]
                        if m < rows:
                            tCgC[i] = acc[i] * scale

        return kern

    # GEMM2's twin of the grouped GEMM below: the donor's lines, its K order, its
    # staging sites and its epilogue, at the geometry bound two lines in.
    def gemm_kernel2(
        TK, ST, K, NPAD, NCOL, is2, fuse=False, gath=False, epad=0, NT=1, dbase=0
    ):
        # GEMM2's own row height, thread count and slice width, bound once here
        # so that every quantity derived below -- the copy layouts, the stage
        # counts, the fragment shapes, the epilogue's per-thread value count,
        # the staging's and the debug dump's thread count -- is the donor's own
        # arithmetic read at 16 rows on four warps.  The donor's gemm_kernel,
        # untouched, is traced by neither projection here: GEMM1 has its own
        # twin above, and this one is GEMM2's.
        BM, NTHR, SLICE = BM2, NT2_T, SL2
        sfa_words_total = (K // 64) * BM
        sfb_words_total = (TK // 64) * BN * ST
        nk = TK // 64
        NKT = K // 64
        KB = TK // 64
        tpr = max(4, TK // 32)
        rows_pass = NTHR // tpr
        cp_per = TK // tpr
        rows_passA = min(BM, rows_pass)
        tprA = NTHR // rows_passA
        cp_perA = TK // tprA
        npassA = BM // rows_passA
        alA = min(16, max(4, cp_perA // 2))
        k_tiles = K // TK
        nsfa = BM * (K // 64)
        nsfb = BN * nk
        reps_a = (nsfa + NTHR - 1) // NTHR
        reps_b = max(1, nsfb // NTHR)
        NPB = NPAD // 128
        NVAL = BM * BN // NTHR  # accumulator values per thread
        HALFV = NVAL * 64 // BN  # values belonging to one 64-wide N half
        NHALF = BN // 64  # number of 64-wide N halves
        NCH = (BM * 8) // NTHR  # 16B output chunks per thread per half
        CPR = 64 // 8  # 16B chunks per row in a half
        nfuse = 64 * nk
        reps_f = max(1, nfuse // NTHR)
        sfb_flat = (NCOL % 128 == 0) and not fuse
        nb16 = nk * 32

        # ---- experimental compressed block-scale staging geometry ----
        # One 32-byte physical group per warp and 16 groups per 512 B swizzled
        # scale block, so one pipeline stage decodes (2 if fused else 1) * 16 * nk
        # groups and every warp takes the same number of them.
        # The mask is per projection *and per scale order*, not per launch: 1 gate,
        # 2 up, 4 down decode a physically ordered container, 8 gate / 16 up decode a
        # tile-ordered one.  GEMM1 (the fused SwiGLU path) is compiled with a staging
        # loop for each order it was asked to read, GEMM2 only when down is, and
        # inside GEMM1 each half of the fused pair is enabled on its own -- a launch
        # that decodes gate and copies up with cp.async is a legal, different thing
        # from either extreme.  Bits 8/16 belong to the fused staging alone, so no
        # other tactic can be handed tile-ordered data.
        csf_a = (csf >> (CSF_GATE if fuse else CSF_DOWN)) & 1
        csf_b = (csf >> CSF_UP) & 1 if fuse else csf_a
        csf_c = (csf >> CSF_GATE_TILE) & 1 if fuse else 0
        csf_d = (csf >> CSF_UP_TILE) & 1 if fuse else 0
        csf_on = bool(csf_a or csf_b or csf_c or csf_d)
        if csf_on and not (fuse or sfb_flat):
            raise NotImplementedError(
                "CSF staging covers the fused SwiGLU and flat NCOL % 128 paths only."
            )
        kind0 = CSF_GATE if fuse else CSF_DOWN
        perk = CSF_GROUPS * nk
        grpw = (2 if fuse else 1) * perk // (NTHR // 32)
        # one tile-order group per lane, 16 lanes per warp per round, gate and up in
        # opposite half-warps: nk groups of each kind per warp, so ceil(nk/16) rounds
        trnd = max(1, (CSF_TGROUPS * nk // (NTHR // 32) + 15) // 16)
        sfb_stage = nk * CSF_PHYS

        @cute.kernel
        def kern2(
            mA: cute.Tensor,
            mSFA: cute.Tensor,
            mB: cute.Tensor,
            mSFB: cute.Tensor,
            mGsW: cute.Tensor,
            mGsA: cute.Tensor,
            mWk: cute.Tensor,
            mMeta: cute.Tensor,
            mOut: cute.Tensor,
            mPw: cute.Tensor,
            mPt: cute.Tensor,
            mQw: cute.Tensor,
            mQs: cute.Tensor,
            mG2: cute.Tensor,
            mBlob: cute.Tensor,
            mBlobW: cute.Tensor,
            mDesc: cute.Tensor,
            mDbg: cute.Tensor,
        ):
            tid, _, _ = cute.arch.thread_idx()
            ntile, widx0, _ = cute.arch.block_idx()

            perm = sm120_utils.get_permutation_mnk((BM, BN, TK), 16, False)
            tiled_mma = cute.make_tiled_mma(
                mma_op_cls(FP4, F32, E4M3), cute.make_layout(WM2), permutation_mnk=perm
            )
            a_lay = ab_smem_layout(TK, ST, BM)
            b_lay = ab_smem_layout(TK, ST, BN)
            # Expert weights and their block scales are pure streaming traffic: no CTA
            # ever revisits a byte, so bypass L1 (.cg) and leave the whole L1 working
            # set to the gathered activations.  cache=global only accepts 128b cp.async
            # on SM12x, hence the width gate.
            wop = (
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
                if cp_per * 4 >= 128
                else cpasync.CopyG2SOp()
            )
            cp_atom = cute.make_copy_atom(wop, FP4, num_bits_per_copy=cp_per * 4)
            cp_atomA = cute.make_copy_atom(
                cpasync.CopyG2SOp(), FP4, num_bits_per_copy=cp_perA * 4
            )
            cp4 = cute.make_copy_atom(cpasync.CopyG2SOp(), U32, num_bits_per_copy=32)
            cp16 = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                U32,
                num_bits_per_copy=128,
            )
            cp8 = cute.make_copy_atom(cpasync.CopyG2SOp(), U32, num_bits_per_copy=64)
            tiled_cp = cute.make_tiled_copy_tv(
                cp_atom,
                cute.make_ordered_layout((rows_pass, tpr), order=(1, 0)),
                cute.make_layout((1, cp_per)),
            )
            tiled_cpA = cute.make_tiled_copy_tv(
                cp_atomA,
                cute.make_ordered_layout((rows_passA, tprA), order=(1, 0)),
                cute.make_layout((1, cp_perA)),
            )
            ldm_atom = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), FP4
            )
            sf_cp_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), E4M3)
            sm_cp_A = cute.make_tiled_copy_A(ldm_atom, tiled_mma)
            sm_cp_B = cute.make_tiled_copy_B(ldm_atom, tiled_mma)
            sm_cp_SFA = cute.make_tiled_copy(
                sf_cp_atom,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            sm_cp_SFB = cute.make_tiled_copy(
                sf_cp_atom,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )

            smem = utils.SmemAllocator()
            sA = smem.allocate_tensor(
                FP4, a_lay.outer, byte_alignment=1024, swizzle=a_lay.inner
            )
            sB = smem.allocate_tensor(
                FP4, b_lay.outer, byte_alignment=1024, swizzle=b_lay.inner
            )
            if cutlass.const_expr(gath):
                stok = smem.allocate_tensor(
                    I32, cute.make_layout(BM), byte_alignment=16
                )
            if cutlass.const_expr(is2):
                srw = smem.allocate_tensor(F32, cute.make_layout(BM), byte_alignment=16)
                stk = smem.allocate_tensor(I32, cute.make_layout(BM), byte_alignment=16)
            sfa_w = smem.allocate_tensor(
                U32, cute.make_layout(sfa_words_total), byte_alignment=1024
            )
            sfb_w = smem.allocate_tensor(
                U32, cute.make_layout(sfb_words_total), byte_alignment=16
            )
            if cutlass.const_expr(epad > 0):
                smem.allocate_tensor(
                    U32, cute.make_layout(epad // 4), byte_alignment=16
                )
            if cutlass.const_expr(fuse):
                sEp = cute.make_tensor(
                    cute.recast_ptr(sfa_w.iterator, dtype=BF16),
                    cute.make_layout((BM, 64), stride=(64, 1)),
                )
            if cutlass.const_expr(is2):
                sEp2 = cute.make_tensor(
                    cute.recast_ptr(sfa_w.iterator, dtype=BF16),
                    cute.make_layout((BM, 64), stride=(64, 1)),
                )
            # The activation scales of one work item are staged for the whole K at
            # once: a k-tile window of this layout is bit-identical to the per-stage
            # layout, so the mainloop simply indexes k-tile kt instead of kt % ST.
            sSFA = cute.make_tensor(
                cute.recast_ptr(sfa_w.iterator, dtype=E4M3),
                _sf_mma_layout(BM, TK, k_tiles),
            )
            sSFB = cute.make_tensor(
                cute.recast_ptr(sfb_w.iterator, dtype=E4M3), _sf_mma_layout(BN, TK, ST)
            )
            # Byte view of the same staging tile: the compressed path writes its
            # decoded scales into the positions the donor's cp.async copies use,
            # so no shared memory is added and the variant compiles at the raw
            # control's own TK/ST.
            if cutlass.const_expr(csf_on or dbg):
                sfb_b = cute.make_tensor(
                    cute.recast_ptr(sfb_w.iterator, dtype=U8),
                    cute.make_layout(sfb_stage * ST),
                )
                wln = tid >> 5
                ln = tid & 31
                par = ntile & I32(1)

            thr_mma = tiled_mma.get_slice(tid)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            vv = thr_mma.thr_layout_vmnk.get_flat_coord(tid)
            fa = cute.make_tensor(
                sSFA.iterator,
                sm120_utils.thrfrg_SFA(sSFA[None, None, 0].layout, thr_mma),
            )
            tCrSFA = coop_frag(fa[(vv[0], (vv[1], vv[3])), (None, None)])
            fb = cute.make_tensor(
                sSFB.iterator,
                sm120_utils.thrfrg_SFB(sSFB[None, None, 0].layout, thr_mma),
            )
            tCrSFB = coop_frag(fb[(vv[0], (vv[2], vv[3])), (None, None)])

            ta = sm_cp_A.get_slice(tid)
            tb = sm_cp_B.get_slice(tid)
            tsa = sm_cp_SFA.get_slice(tid)
            tsb = sm_cp_SFB.get_slice(tid)
            tCsA_v = ta.partition_S(sA)
            tCrA_v = ta.retile(tCrA)
            tCsB_v = tb.partition_S(sB)
            tCrB_v = tb.retile(tCrB)
            tCsSFA_v = tsa.partition_S(sSFA)
            tCrSFA_v = tsa.retile(tCrSFA)
            tCsSFB_v = tsb.partition_S(sSFB)
            tCrSFB_v = tsb.retile(tCrSFB)
            thr_cp = tiled_cp.get_slice(tid)
            thr_cpA = tiled_cpA.get_slice(tid)
            srcl = cute.make_layout(((cp_perA, 1),), stride=((1, 0),))

            for widx in cutlass.range(widx0, mMeta[0], GY, unroll=1):
                # Only a reused CTA needs to fence the preceding epilogue before its
                # next prologue overwrites the shared A/B/scale stages.
                if widx != widx0:
                    cute.arch.sync_threads()
                e = mWk[0, widx]
                r0 = mWk[1, widx]
                rows = mWk[2, widx]
                if cutlass.const_expr(fuse):
                    n0 = I32(ntile) * 64
                else:
                    n0 = I32(ntile) * BN
                    if n0 > I32(NCOL - BN):
                        n0 = I32(NCOL - BN)

                if cutlass.const_expr(csf_on):
                    # The container offsets of the matrices this kernel stages, read
                    # once per work item: the first set is kind0 (gate, or down), the
                    # second is the up half and a duplicate of the first otherwise.
                    # Bit 8 of the flags word says compressed, which is also the
                    # skip bit of the donor's cp.async staging for that matrix.
                    rb = n0 // 128
                    dw = _csf_dw2(mDesc, e, kind0, 1 if fuse else 0)
                    # A raw matrix's prepared bytes are inside the container, at the
                    # offset its descriptor names in word 0 (where an encoded matrix
                    # keeps its code offset): the layer released its prepared scale
                    # tensors, so the donor's expert-slab base is not resident to copy
                    # from.  Word offsets, so shift the byte offset by two.
                    raw_a = I64(dw[0]) >> 2
                    raw_b = I64(dw[5]) >> 2
                    # the runtime raw-fallback flag, and'd with the mask bit of the
                    # order this matrix was actually packed in: a matrix inside an
                    # enabled projection can still be flagged raw by the packer, a
                    # matrix in a disabled projection is cp.async'd however the
                    # descriptor reads, and a tile-ordered matrix in a launch that only
                    # enabled the physical-order bit is cp.async'd too
                    skpa = (((dw[4] >> 8) & 1) & csf_a) | (((dw[4] >> 9) & 1) & csf_c)
                    skpb = (((dw[9] >> 8) & 1) & csf_b) | (((dw[9] >> 9) & 1) & csf_d)

                if cutlass.const_expr(gath):
                    if tid < I32(BM):
                        tkv = I32(0)
                        if tid < rows:
                            tkv = mPt[r0 + tid]
                        stok[tid] = tkv
                    cute.arch.sync_threads()
                # This work item's live rows in consecutive slices of SLICE rows, as
                # in the FC1 arm: the trip count comes from the work list, so it is
                # the same in every thread and the barrier below cannot be partly
                # taken.  GEMM2 has no pair gather, so the barrier the gather carries
                # there rides here, ahead of the slice's first shared write, and the
                # accumulator, the A-side bases and the epilogue's srw/stk/atomics
                # are re-derived from r0s, which keeps each row in its original
                # packed slot and leaves the atomics the control's.
                for slc in cutlass.range(0, (rows + SLICE - 1) // SLICE, 1, unroll=1):
                    rows_s = rows - slc * SLICE
                    if rows_s > I32(SLICE):
                        rows_s = I32(SLICE)
                    r0s = r0 + slc * SLICE
                    if slc > I32(0):
                        cute.arch.sync_threads()
                    gA_u8 = cute.make_tensor(
                        _gp(mA, U8, I64(r0s) * (K // 2)),
                        cute.make_layout((BM, K // 2), stride=(K // 2, 1)),
                    )
                    gA = cute.local_tile(
                        cute.recast_tensor(gA_u8, FP4), (BM, TK), (0, None)
                    )
                    abase = mA.iterator.toint() + I64((tid % tprA) * (cp_perA // 2))
                    arow = tid // tprA
                    if cutlass.const_expr(fuse):
                        gB_u8 = cute.make_tensor(
                            _gp(mB, U8, (I64(e) * NCOL + I64(n0)) * (K // 2)),
                            cute.make_layout(
                                ((64, 2), K // 2), stride=((K // 2, I * (K // 2)), 1)
                            ),
                        )
                    else:
                        gB_u8 = cute.make_tensor(
                            _gp(mB, U8, (I64(e) * NCOL + I64(n0)) * (K // 2)),
                            cute.make_layout((BN, K // 2), stride=(K // 2, 1)),
                        )
                    gB = cute.local_tile(
                        cute.recast_tensor(gB_u8, FP4), (BN, TK), (0, None)
                    )
                    tAg = thr_cpA.partition_S(gA)
                    tAs = thr_cpA.partition_D(sA)
                    tBg = thr_cp.partition_S(gB)
                    tBs = thr_cp.partition_D(sB)

                    sfa_row0 = I64(0)
                    if cutlass.const_expr(not gath):
                        sfa_row0 = I64(r0s) * NKT
                    sfb_exp = I64(e) * (NPB * NKT * 128)

                    # Activation block scales for the whole K in one coalesced pass.  The
                    # k-groups of a row are adjacent words, so walking them inside a thread
                    # group gives every warp a contiguous run instead of BM distinct
                    # rows of one 32 B sector each.
                    for it in cutlass.range_constexpr(reps_a):
                        sidx = tid + it * NTHR
                        m = sidx // NKT
                        g = sidx % NKT
                        if cutlass.const_expr(gath):
                            mr0 = I64(stok[m % BM])
                        else:
                            mr0 = I64(m)
                        if I32(m) < rows_s:
                            cute.copy(
                                cp4,
                                cute.make_tensor(
                                    _gp(
                                        mSFA,
                                        U32,
                                        (sfa_row0 + mr0 * NKT + I64(g)) * 4,
                                        4,
                                    ),
                                    cute.make_layout(1),
                                ),
                                cute.make_tensor(
                                    sfa_w.iterator
                                    # one row's four scale bytes per K group in one word
                                    + (
                                        (m % 32) * max(1, BM // 32) + (m // 32) + g * BM
                                    ),
                                    cute.make_layout(1),
                                ),
                            )
                    cute.arch.cp_async_commit_group()

                    for s in cutlass.range_constexpr(ST - 1):
                        if cutlass.const_expr(s < k_tiles):
                            if cutlass.const_expr(gath):
                                for ip in cutlass.range_constexpr(npassA):
                                    mrw = arow + I32(ip * rows_passA)
                                    if mrw < rows_s:
                                        cute.copy(
                                            cp_atomA,
                                            cute.make_tensor(
                                                cute.recast_ptr(
                                                    cute.make_ptr(
                                                        U8,
                                                        abase
                                                        + I64(stok[mrw]) * (K // 2)
                                                        + I64(s * (TK // 2)),
                                                        cute.AddressSpace.gmem,
                                                        assumed_align=alA,
                                                    ),
                                                    dtype=FP4,
                                                ),
                                                srcl,
                                            ),
                                            tAs[None, ip, 0, s],
                                        )
                            else:
                                if I32(tid // tprA) < rows_s:
                                    cute.copy(
                                        cp_atomA,
                                        tAg[None, None, None, s],
                                        tAs[None, None, None, s],
                                    )
                            cute.copy(
                                cp_atom,
                                tBg[None, None, None, s],
                                tBs[None, None, None, s],
                            )
                            if cutlass.const_expr((csf_a or csf_b) and sfb_flat):
                                _csf_stage_down(
                                    mBlob,
                                    mBlobW,
                                    sfb_w,
                                    dw,
                                    s,
                                    s * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    grpw,
                                    4,
                                    NTHR,
                                    sfb_stage,
                                    False,
                                    csf_a,
                                    csf_b,
                                )

                            if cutlass.const_expr(sfb_flat):
                                lim = nb16 * (1 - skpa) if csf_on else nb16
                                if tid < I32(lim):
                                    wof = tid * 4
                                    cgf = wof // 128
                                    off = wof % 128
                                    blk16 = I64(n0 // 128) * (NKT * 128)
                                    col16 = I64(s * nk + cgf) * 128 + I64(off)
                                    dst16 = cgf * 128 + off + s * (nk * 128)
                                    if cutlass.const_expr(csf_on):
                                        # A raw matrix's own prepared bytes are inside the
                                        # container, at the word offset its descriptor names,
                                        # and an encoded matrix this launch left undecoded is
                                        # still in the prepared slab the donor addressed; the
                                        # shared-memory destination is the same either way.
                                        if _csf_raw(dw[4]):
                                            _cp16seg(
                                                cp16,
                                                mBlobW,
                                                sfb_w,
                                                raw_a + blk16 + col16,
                                                dst16,
                                            )
                                        else:
                                            _cp16seg(
                                                cp16,
                                                mSFB,
                                                sfb_w,
                                                sfb_exp + blk16 + col16,
                                                dst16,
                                            )
                                    else:
                                        _cp16seg(
                                            cp16,
                                            mSFB,
                                            sfb_w,
                                            sfb_exp + blk16 + col16,
                                            dst16,
                                        )
                            elif cutlass.const_expr(fuse):
                                if cutlass.const_expr(csf_a or csf_b):
                                    _csf_stage(
                                        mBlob,
                                        mBlobW,
                                        sfb_b,
                                        dw,
                                        s,
                                        s * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        grpw,
                                        sfb_stage,
                                        True,
                                        csf_a,
                                        csf_b,
                                    )
                                if cutlass.const_expr(csf_c or csf_d):
                                    _csf_stage_tile(
                                        mBlob,
                                        mBlobW,
                                        sfb_w,
                                        dw,
                                        s,
                                        s * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        trnd,
                                        sfb_stage,
                                        csf_c,
                                        csf_d,
                                    )

                                for it in cutlass.range_constexpr(reps_f):
                                    fidx = (tid % nfuse) + it * NTHR
                                    hh = fidx // (32 * nk)
                                    cg = (fidx // 32) % nk
                                    cc = fidx % 32
                                    # gate rows start at n0 and up rows at I + n0; each
                                    # half has its own 64-row slot in its 128-row block
                                    nrow = I32(n0) + hh * I
                                    hb8 = ((nrow % 128) // 64) * 2
                                    col = I64(s * nk + cg) * 128 + I64(cc * 4 + hb8)
                                    stock = (
                                        sfb_exp + (I64(nrow) // 128) * (NKT * 128) + col
                                    )
                                    if cutlass.const_expr(csf_on):
                                        # One base per matrix of the fused pair, and the block
                                        # index inside that matrix: the donor's ``nrow`` carries
                                        # the kind offset, which for a raw half-segment of an
                                        # encoded container belongs to the matrix's own rows.
                                        # ``rb`` is it exactly, because the geometry gate
                                        # requires an intermediate size that is a multiple of
                                        # 128 and an even split of the prepared w13 grid.
                                        take = (skpa + (skpb - skpa) * hh) == 0
                                        raw = (
                                            _csf_raw(dw[4])
                                            + (_csf_raw(dw[9]) - _csf_raw(dw[4])) * hh
                                        )
                                        sb = (
                                            raw_a
                                            + (raw_b - raw_a) * hh
                                            + rb * (NKT * 128)
                                            + col
                                        )
                                    else:
                                        take = True
                                        raw = 0
                                        sb = stock
                                    dstw = cg * 128 + cc * 4 + hh * 2 + s * (nk * 128)
                                    if take:
                                        # Raw bytes come from the container; encoded bytes this
                                        # launch left undecoded come from the prepared slab.
                                        if raw:
                                            _cp8seg(cp8, mBlobW, sfb_w, sb, dstw)
                                        else:
                                            _cp8seg(cp8, mSFB, sfb_w, stock, dstw)
                            else:
                                for it in cutlass.range_constexpr(reps_b):
                                    sidx = (tid % nsfb) + it * NTHR
                                    cg = sidx // BN
                                    m = sidx % BN
                                    dst = (
                                        (m % 32) * 4
                                        + (m // 32)
                                        + cg * 128
                                        + s * (nk * 128)
                                    )
                                    nrow = n0 + I32(m)
                                    col = I64(s * nk + cg) * 128 + I64(
                                        (nrow % 32) * 4 + ((nrow // 32) % 4)
                                    )
                                    blk = I64(nrow // 128) * (NKT * 128)
                                    if cutlass.const_expr(csf_on):
                                        # The same choice as the 8-byte and 16-byte sites: raw
                                        # bytes live in the container, undecoded encoded bytes
                                        # live in the prepared slab.
                                        if _csf_raw(dw[4]):
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mBlobW,
                                                        U32,
                                                        (raw_a + rb * (NKT * 128) + col)
                                                        * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                        else:
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mSFB,
                                                        U32,
                                                        (sfb_exp + blk + col) * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                    else:
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mSFB,
                                                    U32,
                                                    (sfb_exp + blk + col) * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                        cute.arch.cp_async_commit_group()

                    idt = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
                    acc = cute.make_rmem_tensor(idt.shape, F32)
                    acc.fill(0.0)

                    # If the prologue already covers every K tile, nothing more is copied,
                    # so the per-tile barrier pair collapses into a single wait.
                    if cutlass.const_expr(k_tiles <= ST - 1):
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                    # A depth-two unroll exposes independent K iterations at a moderate
                    # code-size and register cost.
                    for kt in cutlass.range(0, k_tiles, 1, unroll=2):
                        if cutlass.const_expr(k_tiles > ST - 1):
                            cute.arch.cp_async_wait_group(ST - 2)
                            cute.arch.sync_threads()
                        if cutlass.const_expr(dbg):
                            # After the barrier that retires the stage's arrival, before
                            # the refill overwrites the slot: the exact bytes the MMA is
                            # about to read, for the raw and the compressed variant.
                            _dbg_tile(
                                mDbg,
                                sfb_b,
                                dbase,
                                NT,
                                k_tiles,
                                sfb_stage,
                                NTHR,
                                kt,
                                kt % ST,
                                widx,
                                ntile,
                                tid,
                            )
                        nxt = kt + (ST - 1)
                        if nxt < I32(k_tiles):
                            nst = nxt % ST
                            if cutlass.const_expr(gath):
                                for ip in cutlass.range_constexpr(npassA):
                                    mrw = arow + I32(ip * rows_passA)
                                    if mrw < rows_s:
                                        cute.copy(
                                            cp_atomA,
                                            cute.make_tensor(
                                                cute.recast_ptr(
                                                    cute.make_ptr(
                                                        U8,
                                                        abase
                                                        + I64(stok[mrw]) * (K // 2)
                                                        + I64(nxt) * (TK // 2),
                                                        cute.AddressSpace.gmem,
                                                        assumed_align=alA,
                                                    ),
                                                    dtype=FP4,
                                                ),
                                                srcl,
                                            ),
                                            tAs[None, ip, 0, nst],
                                        )
                            else:
                                if I32(tid // tprA) < rows_s:
                                    cute.copy(
                                        cp_atomA,
                                        tAg[None, None, None, nxt],
                                        tAs[None, None, None, nst],
                                    )
                            cute.copy(
                                cp_atom,
                                tBg[None, None, None, nxt],
                                tBs[None, None, None, nst],
                            )
                            if cutlass.const_expr((csf_a or csf_b) and sfb_flat):
                                _csf_stage_down(
                                    mBlob,
                                    mBlobW,
                                    sfb_w,
                                    dw,
                                    nst,
                                    nxt * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    grpw,
                                    4,
                                    NTHR,
                                    sfb_stage,
                                    False,
                                    csf_a,
                                    csf_b,
                                )

                            if cutlass.const_expr(sfb_flat):
                                lim = nb16 * (1 - skpa) if csf_on else nb16
                                if tid < I32(lim):
                                    wof = tid * 4
                                    cgf = wof // 128
                                    off = wof % 128
                                    blk16 = I64(n0 // 128) * (NKT * 128)
                                    col16 = I64(nxt * nk + cgf) * 128 + I64(off)
                                    dst16 = cgf * 128 + off + nst * (nk * 128)
                                    if cutlass.const_expr(csf_on):
                                        # A raw matrix's own prepared bytes are inside the
                                        # container, at the word offset its descriptor names,
                                        # and an encoded matrix this launch left undecoded is
                                        # still in the prepared slab the donor addressed; the
                                        # shared-memory destination is the same either way.
                                        if _csf_raw(dw[4]):
                                            _cp16seg(
                                                cp16,
                                                mBlobW,
                                                sfb_w,
                                                raw_a + blk16 + col16,
                                                dst16,
                                            )
                                        else:
                                            _cp16seg(
                                                cp16,
                                                mSFB,
                                                sfb_w,
                                                sfb_exp + blk16 + col16,
                                                dst16,
                                            )
                                    else:
                                        _cp16seg(
                                            cp16,
                                            mSFB,
                                            sfb_w,
                                            sfb_exp + blk16 + col16,
                                            dst16,
                                        )
                            elif cutlass.const_expr(fuse):
                                if cutlass.const_expr(csf_a or csf_b):
                                    _csf_stage(
                                        mBlob,
                                        mBlobW,
                                        sfb_b,
                                        dw,
                                        nst,
                                        nxt * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        grpw,
                                        sfb_stage,
                                        True,
                                        csf_a,
                                        csf_b,
                                    )
                                if cutlass.const_expr(csf_c or csf_d):
                                    _csf_stage_tile(
                                        mBlob,
                                        mBlobW,
                                        sfb_w,
                                        dw,
                                        nst,
                                        nxt * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        trnd,
                                        sfb_stage,
                                        csf_c,
                                        csf_d,
                                    )

                                for it in cutlass.range_constexpr(reps_f):
                                    fidx = (tid % nfuse) + it * NTHR
                                    hh = fidx // (32 * nk)
                                    cg = (fidx // 32) % nk
                                    cc = fidx % 32
                                    # gate rows start at n0 and up rows at I + n0; each
                                    # half has its own 64-row slot in its 128-row block
                                    nrow = I32(n0) + hh * I
                                    hb8 = ((nrow % 128) // 64) * 2
                                    col = I64(nxt * nk + cg) * 128 + I64(cc * 4 + hb8)
                                    stock = (
                                        sfb_exp + (I64(nrow) // 128) * (NKT * 128) + col
                                    )
                                    if cutlass.const_expr(csf_on):
                                        # One base per matrix of the fused pair, and the block
                                        # index inside that matrix: the donor's ``nrow`` carries
                                        # the kind offset, which for a raw half-segment of an
                                        # encoded container belongs to the matrix's own rows.
                                        # ``rb`` is it exactly, because the geometry gate
                                        # requires an intermediate size that is a multiple of
                                        # 128 and an even split of the prepared w13 grid.
                                        take = (skpa + (skpb - skpa) * hh) == 0
                                        raw = (
                                            _csf_raw(dw[4])
                                            + (_csf_raw(dw[9]) - _csf_raw(dw[4])) * hh
                                        )
                                        sb = (
                                            raw_a
                                            + (raw_b - raw_a) * hh
                                            + rb * (NKT * 128)
                                            + col
                                        )
                                    else:
                                        take = True
                                        raw = 0
                                        sb = stock
                                    dstw = cg * 128 + cc * 4 + hh * 2 + nst * (nk * 128)
                                    if take:
                                        # Raw bytes come from the container; encoded bytes this
                                        # launch left undecoded come from the prepared slab.
                                        if raw:
                                            _cp8seg(cp8, mBlobW, sfb_w, sb, dstw)
                                        else:
                                            _cp8seg(cp8, mSFB, sfb_w, stock, dstw)
                            else:
                                for it in cutlass.range_constexpr(reps_b):
                                    sidx = (tid % nsfb) + it * NTHR
                                    cg = sidx // BN
                                    m = sidx % BN
                                    dst = (
                                        (m % 32) * 4
                                        + (m // 32)
                                        + cg * 128
                                        + nst * (nk * 128)
                                    )
                                    nrow = n0 + I32(m)
                                    col = I64(nxt * nk + cg) * 128 + I64(
                                        (nrow % 32) * 4 + ((nrow // 32) % 4)
                                    )
                                    blk = I64(nrow // 128) * (NKT * 128)
                                    if cutlass.const_expr(csf_on):
                                        # The same choice as the 8-byte and 16-byte sites: raw
                                        # bytes live in the container, undecoded encoded bytes
                                        # live in the prepared slab.
                                        if _csf_raw(dw[4]):
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mBlobW,
                                                        U32,
                                                        (raw_a + rb * (NKT * 128) + col)
                                                        * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                        else:
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mSFB,
                                                        U32,
                                                        (sfb_exp + blk + col) * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                    else:
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mSFB,
                                                    U32,
                                                    (sfb_exp + blk + col) * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                        cute.arch.cp_async_commit_group()
                        st = kt % ST
                        for kb in cutlass.range_constexpr(KB):
                            cute.copy(
                                sm_cp_A,
                                tCsA_v[None, None, kb, st],
                                tCrA_v[None, None, kb],
                            )
                            cute.copy(
                                sm_cp_B,
                                tCsB_v[None, None, kb, st],
                                tCrB_v[None, None, kb],
                            )
                            cute.copy(
                                sm_cp_SFA,
                                cute.filter_zeros(tCsSFA_v[None, None, None, kt])[
                                    None, None, kb
                                ],
                                cute.filter_zeros(tCrSFA_v)[None, None, kb],
                            )
                            cute.copy(
                                sm_cp_SFB,
                                cute.filter_zeros(tCsSFB_v[None, None, None, st])[
                                    None, None, kb
                                ],
                                cute.filter_zeros(tCrSFB_v)[None, None, kb],
                            )
                            cute.gemm(
                                tiled_mma,
                                acc,
                                [tCrA[None, None, kb], tCrSFA[None, None, kb]],
                                [tCrB[None, None, kb], tCrSFB[None, None, kb]],
                                acc,
                            )

                    scale = mGsW[e] / mGsA[0]
                    if cutlass.const_expr(fuse):
                        MN = BN // 32
                        VM = (BM * BN // NTHR) // MN
                        cute.arch.sync_threads()
                        for i in cutlass.range_constexpr(2 * VM):
                            gv = acc[i] * scale
                            uv = acc[i + 2 * VM] * scale
                            av = (gv / (cute.exp(-gv) + F32(1.0))) * uv
                            sEp[idt[i][0], idt[i][1]] = av.to(BF16)
                        cute.arch.sync_threads()
                        mq = tid // 4
                        bq = tid % 4
                        if mq < rows_s:
                            g2 = mG2[0]
                            rv = cute.make_rmem_tensor(cute.make_layout(16), BF16)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    sEp.iterator + (mq * 64 + bq * 16),
                                    cute.make_layout(16),
                                ),
                                rv,
                            )
                            vq = cute.make_rmem_tensor(cute.make_layout(16), F32)
                            am = F32(0.0)
                            for j in cutlass.range_constexpr(16):
                                vq[j] = rv[j].to(F32)
                                am = cute.arch.fmax(am, cute.arch.fmax(vq[j], -vq[j]))
                            sc = -cute.arch.fmax(
                                -(am * (g2 * F32(1.0 / 6.0))), F32(-448.0)
                            )
                            sbb = _e4m3_byte(sc)
                            sreg = cute.make_rmem_tensor(cute.make_layout(1), E4M3)
                            cute.recast_tensor(sreg, U8)[0] = U8(sbb)
                            mQs[I64(r0s + mq) * (I // 16) + I64(n0 // 16 + bq)] = U8(
                                sbb
                            )
                            ratio = g2 / cute.arch.fmax(sreg[0].to(F32), F32(1.0e-20))
                            wb = I64(r0s + mq) * (I // 8) + I64(n0 // 8 + bq * 2)
                            for w in cutlass.range_constexpr(2):
                                mQw[wb + w] = _pack_fp4x8(vq, w * 8, ratio)
                    elif cutlass.const_expr(is2):
                        obase = mOut.iterator.toint()
                        if tid < I32(BM):
                            rwv = F32(0.0)
                            tkv = I32(0)
                            if tid < rows_s:
                                rwv = mPw[r0s + tid] * scale
                                tkv = mPt[r0s + tid]
                            srw[tid] = rwv
                            stk[tid] = tkv
                        for hf in cutlass.range_constexpr(NHALF):
                            cute.arch.sync_threads()
                            for i in cutlass.range_constexpr(
                                hf * HALFV, (hf + 1) * HALFV
                            ):
                                m = idt[i][0]
                                sEp2[m, idt[i][1] - hf * 64] = (acc[i] * srw[m]).to(
                                    BF16
                                )
                            cute.arch.sync_threads()
                            for ch in cutlass.range_constexpr(NCH):
                                ii = tid + ch * NTHR
                                m = ii // CPR
                                j = ii % CPR
                                if m < rows_s:
                                    rv = cute.make_rmem_tensor(cute.make_layout(4), I32)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            _sw(sEp2.iterator, m * 32 + j * 4, 16),
                                            cute.make_layout(4),
                                        ),
                                        rv,
                                    )
                                    adr = (
                                        obase
                                        + (
                                            I64(stk[m]) * NCOL
                                            + I64(n0 + hf * 64 + j * 8)
                                        )
                                        * 2
                                    )
                                    _red_v4(adr, rv[0], rv[1], rv[2], rv[3])
                    else:
                        gC = cute.make_tensor(
                            _gp(mOut, F32, (I64(r0s) * NCOL + I64(n0)) * 4),
                            cute.make_layout((BM, BN), stride=(NCOL, 1)),
                        )
                        tCgC = thr_mma.partition_C(gC)
                        for i in cutlass.range_constexpr(cute.size(acc)):
                            m = idt[i][0]
                            if m < rows_s:
                                tCgC[i] = acc[i] * scale

        return kern2

    # FC1's twin of the grouped GEMM below: the donor's lines, its K order, its
    # staging sites and its epilogue, at the geometry bound two lines in.
    def gemm_kernel1(
        TK, ST, K, NPAD, NCOL, is2, fuse=False, gath=False, epad=0, NT=1, dbase=0
    ):
        # GEMM1's own row height, thread count and slice width, bound once here so
        # that every quantity derived below -- the copy layouts, the stage counts,
        # the fragment shapes, the epilogue's per-thread value count -- is the
        # donor's own arithmetic read at 16 rows on four warps.  The donor's
        # gemm_kernel, untouched, is traced by neither projection here: GEMM2
        # has its own twin below, and this one is GEMM1's.
        BM, NTHR, SLICE = BM1, NT1_T, SL1
        sfa_words_total = (K // 64) * BM
        sfb_words_total = (TK // 64) * BN * ST
        nk = TK // 64
        NKT = K // 64
        KB = TK // 64
        tpr = max(4, TK // 32)
        rows_pass = NTHR // tpr
        cp_per = TK // tpr
        rows_passA = min(BM, rows_pass)
        tprA = NTHR // rows_passA
        cp_perA = TK // tprA
        npassA = BM // rows_passA
        alA = min(16, max(4, cp_perA // 2))
        k_tiles = K // TK
        nsfa = BM * (K // 64)
        nsfb = BN * nk
        reps_a = (nsfa + NTHR - 1) // NTHR
        reps_b = max(1, nsfb // NTHR)
        NPB = NPAD // 128
        NVAL = BM * BN // NTHR  # accumulator values per thread
        HALFV = NVAL * 64 // BN  # values belonging to one 64-wide N half
        NHALF = BN // 64  # number of 64-wide N halves
        NCH = (BM * 8) // NTHR  # 16B output chunks per thread per half
        CPR = 64 // 8  # 16B chunks per row in a half
        nfuse = 64 * nk
        reps_f = max(1, nfuse // NTHR)
        sfb_flat = (NCOL % 128 == 0) and not fuse
        nb16 = nk * 32

        # ---- experimental compressed block-scale staging geometry ----
        # One 32-byte physical group per warp and 16 groups per 512 B swizzled
        # scale block, so one pipeline stage decodes (2 if fused else 1) * 16 * nk
        # groups and every warp takes the same number of them.
        # The mask is per projection *and per scale order*, not per launch: 1 gate,
        # 2 up, 4 down decode a physically ordered container, 8 gate / 16 up decode a
        # tile-ordered one.  GEMM1 (the fused SwiGLU path) is compiled with a staging
        # loop for each order it was asked to read, GEMM2 only when down is, and
        # inside GEMM1 each half of the fused pair is enabled on its own -- a launch
        # that decodes gate and copies up with cp.async is a legal, different thing
        # from either extreme.  Bits 8/16 belong to the fused staging alone, so no
        # other tactic can be handed tile-ordered data.
        csf_a = (csf >> (CSF_GATE if fuse else CSF_DOWN)) & 1
        csf_b = (csf >> CSF_UP) & 1 if fuse else csf_a
        csf_c = (csf >> CSF_GATE_TILE) & 1 if fuse else 0
        csf_d = (csf >> CSF_UP_TILE) & 1 if fuse else 0
        csf_on = bool(csf_a or csf_b or csf_c or csf_d)
        if csf_on and not (fuse or sfb_flat):
            raise NotImplementedError(
                "CSF staging covers the fused SwiGLU and flat NCOL % 128 paths only."
            )
        kind0 = CSF_GATE if fuse else CSF_DOWN
        perk = CSF_GROUPS * nk
        grpw = (2 if fuse else 1) * perk // (NTHR // 32)
        # one tile-order group per lane, 16 lanes per warp per round, gate and up in
        # opposite half-warps: nk groups of each kind per warp, so ceil(nk/16) rounds
        trnd = max(1, (CSF_TGROUPS * nk // (NTHR // 32) + 15) // 16)
        sfb_stage = nk * CSF_PHYS

        @cute.kernel
        def kern1(
            mA: cute.Tensor,
            mSFA: cute.Tensor,
            mB: cute.Tensor,
            mSFB: cute.Tensor,
            mGsW: cute.Tensor,
            mGsA: cute.Tensor,
            mWk: cute.Tensor,
            mMeta: cute.Tensor,
            mOut: cute.Tensor,
            mPw: cute.Tensor,
            mPt: cute.Tensor,
            mQw: cute.Tensor,
            mQs: cute.Tensor,
            mG2: cute.Tensor,
            mBlob: cute.Tensor,
            mBlobW: cute.Tensor,
            mDesc: cute.Tensor,
            mDbg: cute.Tensor,
        ):
            tid, _, _ = cute.arch.thread_idx()
            ntile, widx0, _ = cute.arch.block_idx()

            # C1 FC1: the stock permutation helper is not usable for the swapped
            # operand (it hardcodes an N perm size of 32, but the swap puts only the
            # 8 token rows on N).  A literal (128, 8, 64) permutation is used instead:
            # the 128-channel tile on M (four 16-channel warps, perm_m spans the two
            # m16 repeats that split gate from up), the 8 tokens on N and native K64.
            if cutlass.const_expr(c1_swap):
                perm = (BN, BM, 64)
            else:
                perm = sm120_utils.get_permutation_mnk((BM, BN, TK), 16, False)
            tiled_mma = cute.make_tiled_mma(
                mma_op_cls(FP4, F32, E4M3), cute.make_layout(WM1), permutation_mnk=perm
            )
            a_lay = ab_smem_layout(TK, ST, BM)
            b_lay = ab_smem_layout(TK, ST, BN)
            # Expert weights and their block scales are pure streaming traffic: no CTA
            # ever revisits a byte, so bypass L1 (.cg) and leave the whole L1 working
            # set to the gathered activations.  cache=global only accepts 128b cp.async
            # on SM12x, hence the width gate.
            wop = (
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
                if cp_per * 4 >= 128
                else cpasync.CopyG2SOp()
            )
            cp_atom = cute.make_copy_atom(wop, FP4, num_bits_per_copy=cp_per * 4)
            cp_atomA = cute.make_copy_atom(
                cpasync.CopyG2SOp(), FP4, num_bits_per_copy=cp_perA * 4
            )
            cp4 = cute.make_copy_atom(cpasync.CopyG2SOp(), U32, num_bits_per_copy=32)
            cp16 = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                U32,
                num_bits_per_copy=128,
            )
            cp8 = cute.make_copy_atom(cpasync.CopyG2SOp(), U32, num_bits_per_copy=64)
            tiled_cp = cute.make_tiled_copy_tv(
                cp_atom,
                cute.make_ordered_layout((rows_pass, tpr), order=(1, 0)),
                cute.make_layout((1, cp_per)),
            )
            tiled_cpA = cute.make_tiled_copy_tv(
                cp_atomA,
                cute.make_ordered_layout((rows_passA, tprA), order=(1, 0)),
                cute.make_layout((1, cp_perA)),
            )
            ldm_atom = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), FP4
            )
            sf_cp_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), E4M3)
            # Under the C1 swap the MMA A operand is the weights (a 16-channel slice per
            # warp of the 128-channel tile) and needs the x4 ldmatrix; the B operand is
            # the 8 gathered tokens and needs the narrower x2 ldmatrix.
            sm_cp_A = cute.make_tiled_copy_A(ldm_atom, tiled_mma)
            if cutlass.const_expr(c1_swap):
                ldm_atom_b = cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2),
                    FP4,
                )
                sm_cp_B = cute.make_tiled_copy_B(ldm_atom_b, tiled_mma)
            else:
                sm_cp_B = cute.make_tiled_copy_B(ldm_atom, tiled_mma)
            sm_cp_SFA = cute.make_tiled_copy(
                sf_cp_atom,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            sm_cp_SFB = cute.make_tiled_copy(
                sf_cp_atom,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )

            smem = utils.SmemAllocator()
            sA = smem.allocate_tensor(
                FP4, a_lay.outer, byte_alignment=1024, swizzle=a_lay.inner
            )
            sB = smem.allocate_tensor(
                FP4, b_lay.outer, byte_alignment=1024, swizzle=b_lay.inner
            )
            if cutlass.const_expr(gath):
                stok = smem.allocate_tensor(
                    I32, cute.make_layout(BM), byte_alignment=16
                )
            if cutlass.const_expr(is2):
                srw = smem.allocate_tensor(F32, cute.make_layout(BM), byte_alignment=16)
                stk = smem.allocate_tensor(I32, cute.make_layout(BM), byte_alignment=16)
            sfa_w = smem.allocate_tensor(
                U32, cute.make_layout(sfa_words_total), byte_alignment=1024
            )
            sfb_w = smem.allocate_tensor(
                U32, cute.make_layout(sfb_words_total), byte_alignment=16
            )
            if cutlass.const_expr(epad > 0):
                smem.allocate_tensor(
                    U32, cute.make_layout(epad // 4), byte_alignment=16
                )
            if cutlass.const_expr(fuse):
                sEp = cute.make_tensor(
                    cute.recast_ptr(sfa_w.iterator, dtype=BF16),
                    cute.make_layout((BM, 64), stride=(64, 1)),
                )
            if cutlass.const_expr(is2):
                sEp2 = cute.make_tensor(
                    cute.recast_ptr(sfa_w.iterator, dtype=BF16),
                    cute.make_layout((BM, 64), stride=(64, 1)),
                )
            # The activation scales of one work item are staged for the whole K at
            # once: a k-tile window of this layout is bit-identical to the per-stage
            # layout, so the mainloop simply indexes k-tile kt instead of kt % ST.
            sSFA = cute.make_tensor(
                cute.recast_ptr(sfa_w.iterator, dtype=E4M3),
                _sf_mma_layout(BM, TK, k_tiles),
            )
            sSFB = cute.make_tensor(
                cute.recast_ptr(sfb_w.iterator, dtype=E4M3), _sf_mma_layout(BN, TK, ST)
            )
            # Byte view of the same staging tile: the compressed path writes its
            # decoded scales into the positions the donor's cp.async copies use,
            # so no shared memory is added and the variant compiles at the raw
            # control's own TK/ST.
            if cutlass.const_expr(csf_on or dbg):
                sfb_b = cute.make_tensor(
                    cute.recast_ptr(sfb_w.iterator, dtype=U8),
                    cute.make_layout(sfb_stage * ST),
                )
                wln = tid >> 5
                ln = tid & 31
                par = ntile & I32(1)

            thr_mma = tiled_mma.get_slice(tid)
            vv = thr_mma.thr_layout_vmnk.get_flat_coord(tid)
            # The C1 swap keeps the producer roles -- sA tokens, sB weights -- and only
            # rebinds the MMA consumers: the A (M) fragment and its scales (SFA) read
            # the weights (sB / sSFB, per pipeline stage st), the B (N) fragment and its
            # scales (SFB) read the tokens (sA / sSFA, whole-K index kt).  The scale
            # fragment sources swap here; the kb loop's staging index follows them.
            if cutlass.const_expr(c1_swap):
                tCsA = thr_mma.partition_A(sB)
                tCsB = thr_mma.partition_B(sA)
                fa_s, fb_s = sSFB, sSFA
            else:
                tCsA = thr_mma.partition_A(sA)
                tCsB = thr_mma.partition_B(sB)
                fa_s, fb_s = sSFA, sSFB
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            fa = cute.make_tensor(
                fa_s.iterator,
                sm120_utils.thrfrg_SFA(fa_s[None, None, 0].layout, thr_mma),
            )
            tCrSFA = coop_frag(fa[(vv[0], (vv[1], vv[3])), (None, None)])
            fb = cute.make_tensor(
                fb_s.iterator,
                sm120_utils.thrfrg_SFB(fb_s[None, None, 0].layout, thr_mma),
            )
            tCrSFB = coop_frag(fb[(vv[0], (vv[2], vv[3])), (None, None)])

            ta = sm_cp_A.get_slice(tid)
            tb = sm_cp_B.get_slice(tid)
            tsa = sm_cp_SFA.get_slice(tid)
            tsb = sm_cp_SFB.get_slice(tid)
            if cutlass.const_expr(c1_swap):
                tCsA_v = ta.partition_S(sB)
                tCsB_v = tb.partition_S(sA)
                tCsSFA_v = tsa.partition_S(sSFB)
                tCsSFB_v = tsb.partition_S(sSFA)
            else:
                tCsA_v = ta.partition_S(sA)
                tCsB_v = tb.partition_S(sB)
                tCsSFA_v = tsa.partition_S(sSFA)
                tCsSFB_v = tsb.partition_S(sSFB)
            tCrA_v = ta.retile(tCrA)
            tCrB_v = tb.retile(tCrB)
            tCrSFA_v = tsa.retile(tCrSFA)
            tCrSFB_v = tsb.retile(tCrSFB)
            thr_cp = tiled_cp.get_slice(tid)
            thr_cpA = tiled_cpA.get_slice(tid)
            srcl = cute.make_layout(((cp_perA, 1),), stride=((1, 0),))

            for widx in cutlass.range(widx0, mMeta[0], GY, unroll=1):
                # Only a reused CTA needs to fence the preceding epilogue before its
                # next prologue overwrites the shared A/B/scale stages.
                if widx != widx0:
                    cute.arch.sync_threads()
                e = mWk[0, widx]
                r0 = mWk[1, widx]
                rows = mWk[2, widx]
                if cutlass.const_expr(fuse):
                    n0 = I32(ntile) * 64
                else:
                    n0 = I32(ntile) * BN
                    if n0 > I32(NCOL - BN):
                        n0 = I32(NCOL - BN)

                if cutlass.const_expr(csf_on):
                    # The container offsets of the matrices this kernel stages, read
                    # once per work item: the first set is kind0 (gate, or down), the
                    # second is the up half and a duplicate of the first otherwise.
                    # Bit 8 of the flags word says compressed, which is also the
                    # skip bit of the donor's cp.async staging for that matrix.
                    rb = n0 // 128
                    dw = _csf_dw2(mDesc, e, kind0, 1 if fuse else 0)
                    # A raw matrix's prepared bytes are inside the container, at the
                    # offset its descriptor names in word 0 (where an encoded matrix
                    # keeps its code offset): the layer released its prepared scale
                    # tensors, so the donor's expert-slab base is not resident to copy
                    # from.  Word offsets, so shift the byte offset by two.
                    raw_a = I64(dw[0]) >> 2
                    raw_b = I64(dw[5]) >> 2
                    # the runtime raw-fallback flag, and'd with the mask bit of the
                    # order this matrix was actually packed in: a matrix inside an
                    # enabled projection can still be flagged raw by the packer, a
                    # matrix in a disabled projection is cp.async'd however the
                    # descriptor reads, and a tile-ordered matrix in a launch that only
                    # enabled the physical-order bit is cp.async'd too
                    skpa = (((dw[4] >> 8) & 1) & csf_a) | (((dw[4] >> 9) & 1) & csf_c)
                    skpb = (((dw[9] >> 8) & 1) & csf_b) | (((dw[9] >> 9) & 1) & csf_d)

                # This work item's live rows in consecutive slices of SLICE rows.  The
                # trip count comes from the work list, so it is the same in every thread
                # and the barriers inside cannot be partly taken.  The pair gather and
                # its CTA barrier are inside the loop, so a later slice's cp.async
                # cannot overwrite a stage an earlier slice's MMA has not read, and the
                # accumulator, the staging base and the epilogue's output slots are
                # re-derived from r0s, which keeps each row in its original packed slot.
                for slc in cutlass.range(0, (rows + SLICE - 1) // SLICE, 1, unroll=1):
                    rows_s = rows - slc * SLICE
                    if rows_s > I32(SLICE):
                        rows_s = I32(SLICE)
                    r0s = r0 + slc * SLICE
                    if cutlass.const_expr(gath):
                        if tid < I32(BM):
                            tkv = I32(0)
                            if tid < rows_s:
                                tkv = mPt[r0s + tid]
                            stok[tid] = tkv
                        cute.arch.sync_threads()
                    gA_u8 = cute.make_tensor(
                        _gp(mA, U8, I64(r0s) * (K // 2)),
                        cute.make_layout((BM, K // 2), stride=(K // 2, 1)),
                    )
                    gA = cute.local_tile(
                        cute.recast_tensor(gA_u8, FP4), (BM, TK), (0, None)
                    )
                    abase = mA.iterator.toint() + I64((tid % tprA) * (cp_perA // 2))
                    arow = tid // tprA
                    if cutlass.const_expr(fuse):
                        gB_u8 = cute.make_tensor(
                            _gp(mB, U8, (I64(e) * NCOL + I64(n0)) * (K // 2)),
                            cute.make_layout(
                                ((64, 2), K // 2), stride=((K // 2, I * (K // 2)), 1)
                            ),
                        )
                    else:
                        gB_u8 = cute.make_tensor(
                            _gp(mB, U8, (I64(e) * NCOL + I64(n0)) * (K // 2)),
                            cute.make_layout((BN, K // 2), stride=(K // 2, 1)),
                        )
                    gB = cute.local_tile(
                        cute.recast_tensor(gB_u8, FP4), (BN, TK), (0, None)
                    )
                    tAg = thr_cpA.partition_S(gA)
                    tAs = thr_cpA.partition_D(sA)
                    tBg = thr_cp.partition_S(gB)
                    tBs = thr_cp.partition_D(sB)

                    sfa_row0 = I64(0)
                    if cutlass.const_expr(not gath):
                        sfa_row0 = I64(r0s) * NKT
                    sfb_exp = I64(e) * (NPB * NKT * 128)

                    # Activation block scales for the whole K in one coalesced pass.  The
                    # k-groups of a row are adjacent words, so walking them inside a thread
                    # group gives every warp a contiguous run instead of BM distinct
                    # rows of one 32 B sector each.
                    for it in cutlass.range_constexpr(reps_a):
                        sidx = tid + it * NTHR
                        m = sidx // NKT
                        g = sidx % NKT
                        if cutlass.const_expr(gath):
                            mr0 = I64(stok[m % BM])
                        else:
                            mr0 = I64(m)
                        if I32(m) < rows_s:
                            cute.copy(
                                cp4,
                                cute.make_tensor(
                                    _gp(
                                        mSFA,
                                        U32,
                                        (sfa_row0 + mr0 * NKT + I64(g)) * 4,
                                        4,
                                    ),
                                    cute.make_layout(1),
                                ),
                                cute.make_tensor(
                                    sfa_w.iterator
                                    # one row's four scale bytes per K group in one word
                                    + (
                                        (m % 32) * max(1, BM // 32) + (m // 32) + g * BM
                                    ),
                                    cute.make_layout(1),
                                ),
                            )
                    cute.arch.cp_async_commit_group()

                    for s in cutlass.range_constexpr(ST - 1):
                        if cutlass.const_expr(s < k_tiles):
                            if cutlass.const_expr(gath):
                                for ip in cutlass.range_constexpr(npassA):
                                    mrw = arow + I32(ip * rows_passA)
                                    if mrw < rows_s:
                                        cute.copy(
                                            cp_atomA,
                                            cute.make_tensor(
                                                cute.recast_ptr(
                                                    cute.make_ptr(
                                                        U8,
                                                        abase
                                                        + I64(stok[mrw]) * (K // 2)
                                                        + I64(s * (TK // 2)),
                                                        cute.AddressSpace.gmem,
                                                        assumed_align=alA,
                                                    ),
                                                    dtype=FP4,
                                                ),
                                                srcl,
                                            ),
                                            tAs[None, ip, 0, s],
                                        )
                            else:
                                if I32(tid // tprA) < rows_s:
                                    cute.copy(
                                        cp_atomA,
                                        tAg[None, None, None, s],
                                        tAs[None, None, None, s],
                                    )
                            cute.copy(
                                cp_atom,
                                tBg[None, None, None, s],
                                tBs[None, None, None, s],
                            )
                            if cutlass.const_expr((csf_a or csf_b) and sfb_flat):
                                _csf_stage_down(
                                    mBlob,
                                    mBlobW,
                                    sfb_w,
                                    dw,
                                    s,
                                    s * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    grpw,
                                    4,
                                    NTHR,
                                    sfb_stage,
                                    False,
                                    csf_a,
                                    csf_b,
                                )

                            if cutlass.const_expr(sfb_flat):
                                lim = nb16 * (1 - skpa) if csf_on else nb16
                                if tid < I32(lim):
                                    wof = tid * 4
                                    cgf = wof // 128
                                    off = wof % 128
                                    blk16 = I64(n0 // 128) * (NKT * 128)
                                    col16 = I64(s * nk + cgf) * 128 + I64(off)
                                    dst16 = cgf * 128 + off + s * (nk * 128)
                                    if cutlass.const_expr(csf_on):
                                        # A raw matrix's own prepared bytes are inside the
                                        # container, at the word offset its descriptor names,
                                        # and an encoded matrix this launch left undecoded is
                                        # still in the prepared slab the donor addressed; the
                                        # shared-memory destination is the same either way.
                                        if _csf_raw(dw[4]):
                                            _cp16seg(
                                                cp16,
                                                mBlobW,
                                                sfb_w,
                                                raw_a + blk16 + col16,
                                                dst16,
                                            )
                                        else:
                                            _cp16seg(
                                                cp16,
                                                mSFB,
                                                sfb_w,
                                                sfb_exp + blk16 + col16,
                                                dst16,
                                            )
                                    else:
                                        _cp16seg(
                                            cp16,
                                            mSFB,
                                            sfb_w,
                                            sfb_exp + blk16 + col16,
                                            dst16,
                                        )
                            elif cutlass.const_expr(fuse):
                                if cutlass.const_expr(csf_a or csf_b):
                                    _csf_stage(
                                        mBlob,
                                        mBlobW,
                                        sfb_b,
                                        dw,
                                        s,
                                        s * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        grpw,
                                        sfb_stage,
                                        True,
                                        csf_a,
                                        csf_b,
                                    )
                                if cutlass.const_expr(csf_c or csf_d):
                                    _csf_stage_tile16(
                                        mBlob,
                                        mBlobW,
                                        sfb_w,
                                        dw,
                                        s,
                                        s * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        trnd,
                                        NTHR,
                                        sfb_stage,
                                        csf_c,
                                        csf_d,
                                    )

                                for it in cutlass.range_constexpr(reps_f):
                                    fidx = (tid % nfuse) + it * NTHR
                                    hh = fidx // (32 * nk)
                                    cg = (fidx // 32) % nk
                                    cc = fidx % 32
                                    # gate rows start at n0 and up rows at I + n0; each
                                    # half has its own 64-row slot in its 128-row block
                                    nrow = I32(n0) + hh * I
                                    hb8 = ((nrow % 128) // 64) * 2
                                    col = I64(s * nk + cg) * 128 + I64(cc * 4 + hb8)
                                    stock = (
                                        sfb_exp + (I64(nrow) // 128) * (NKT * 128) + col
                                    )
                                    if cutlass.const_expr(csf_on):
                                        # One base per matrix of the fused pair, and the block
                                        # index inside that matrix: the donor's ``nrow`` carries
                                        # the kind offset, which for a raw half-segment of an
                                        # encoded container belongs to the matrix's own rows.
                                        # ``rb`` is it exactly, because the geometry gate
                                        # requires an intermediate size that is a multiple of
                                        # 128 and an even split of the prepared w13 grid.
                                        take = (skpa + (skpb - skpa) * hh) == 0
                                        raw = (
                                            _csf_raw(dw[4])
                                            + (_csf_raw(dw[9]) - _csf_raw(dw[4])) * hh
                                        )
                                        sb = (
                                            raw_a
                                            + (raw_b - raw_a) * hh
                                            + rb * (NKT * 128)
                                            + col
                                        )
                                    else:
                                        take = True
                                        raw = 0
                                        sb = stock
                                    dstw = cg * 128 + cc * 4 + hh * 2 + s * (nk * 128)
                                    if take:
                                        # Raw bytes come from the container; encoded bytes this
                                        # launch left undecoded come from the prepared slab.
                                        if raw:
                                            _cp8seg(cp8, mBlobW, sfb_w, sb, dstw)
                                        else:
                                            _cp8seg(cp8, mSFB, sfb_w, stock, dstw)
                            else:
                                for it in cutlass.range_constexpr(reps_b):
                                    sidx = (tid % nsfb) + it * NTHR
                                    cg = sidx // BN
                                    m = sidx % BN
                                    dst = (
                                        (m % 32) * 4
                                        + (m // 32)
                                        + cg * 128
                                        + s * (nk * 128)
                                    )
                                    nrow = n0 + I32(m)
                                    col = I64(s * nk + cg) * 128 + I64(
                                        (nrow % 32) * 4 + ((nrow // 32) % 4)
                                    )
                                    blk = I64(nrow // 128) * (NKT * 128)
                                    if cutlass.const_expr(csf_on):
                                        # The same choice as the 8-byte and 16-byte sites: raw
                                        # bytes live in the container, undecoded encoded bytes
                                        # live in the prepared slab.
                                        if _csf_raw(dw[4]):
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mBlobW,
                                                        U32,
                                                        (raw_a + rb * (NKT * 128) + col)
                                                        * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                        else:
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mSFB,
                                                        U32,
                                                        (sfb_exp + blk + col) * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                    else:
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mSFB,
                                                    U32,
                                                    (sfb_exp + blk + col) * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                        cute.arch.cp_async_commit_group()

                    if cutlass.const_expr(c1_swap):
                        idt = thr_mma.partition_C(cute.make_identity_tensor((BN, BM)))
                    else:
                        idt = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
                    acc = cute.make_rmem_tensor(idt.shape, F32)
                    acc.fill(0.0)

                    # If the prologue already covers every K tile, nothing more is copied,
                    # so the per-tile barrier pair collapses into a single wait.
                    if cutlass.const_expr(k_tiles <= ST - 1):
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                    # A depth-two unroll exposes independent K iterations at a moderate
                    # code-size and register cost.
                    for kt in cutlass.range(0, k_tiles, 1, unroll=2):
                        if cutlass.const_expr(k_tiles > ST - 1):
                            cute.arch.cp_async_wait_group(ST - 2)
                            cute.arch.sync_threads()
                        if cutlass.const_expr(dbg):
                            # After the barrier that retires the stage's arrival, before
                            # the refill overwrites the slot: the exact bytes the MMA is
                            # about to read, for the raw and the compressed variant.
                            _dbg_tile(
                                mDbg,
                                sfb_b,
                                dbase,
                                NT,
                                k_tiles,
                                sfb_stage,
                                NTHR,
                                kt,
                                kt % ST,
                                widx,
                                ntile,
                                tid,
                            )
                        nxt = kt + (ST - 1)
                        if nxt < I32(k_tiles):
                            nst = nxt % ST
                            if cutlass.const_expr(gath):
                                for ip in cutlass.range_constexpr(npassA):
                                    mrw = arow + I32(ip * rows_passA)
                                    if mrw < rows_s:
                                        cute.copy(
                                            cp_atomA,
                                            cute.make_tensor(
                                                cute.recast_ptr(
                                                    cute.make_ptr(
                                                        U8,
                                                        abase
                                                        + I64(stok[mrw]) * (K // 2)
                                                        + I64(nxt) * (TK // 2),
                                                        cute.AddressSpace.gmem,
                                                        assumed_align=alA,
                                                    ),
                                                    dtype=FP4,
                                                ),
                                                srcl,
                                            ),
                                            tAs[None, ip, 0, nst],
                                        )
                            else:
                                if I32(tid // tprA) < rows_s:
                                    cute.copy(
                                        cp_atomA,
                                        tAg[None, None, None, nxt],
                                        tAs[None, None, None, nst],
                                    )
                            cute.copy(
                                cp_atom,
                                tBg[None, None, None, nxt],
                                tBs[None, None, None, nst],
                            )
                            if cutlass.const_expr((csf_a or csf_b) and sfb_flat):
                                _csf_stage_down(
                                    mBlob,
                                    mBlobW,
                                    sfb_w,
                                    dw,
                                    nst,
                                    nxt * nk,
                                    rb,
                                    wln,
                                    ln,
                                    par,
                                    nk,
                                    NKT,
                                    kind0,
                                    grpw,
                                    4,
                                    NTHR,
                                    sfb_stage,
                                    False,
                                    csf_a,
                                    csf_b,
                                )

                            if cutlass.const_expr(sfb_flat):
                                lim = nb16 * (1 - skpa) if csf_on else nb16
                                if tid < I32(lim):
                                    wof = tid * 4
                                    cgf = wof // 128
                                    off = wof % 128
                                    blk16 = I64(n0 // 128) * (NKT * 128)
                                    col16 = I64(nxt * nk + cgf) * 128 + I64(off)
                                    dst16 = cgf * 128 + off + nst * (nk * 128)
                                    if cutlass.const_expr(csf_on):
                                        # A raw matrix's own prepared bytes are inside the
                                        # container, at the word offset its descriptor names,
                                        # and an encoded matrix this launch left undecoded is
                                        # still in the prepared slab the donor addressed; the
                                        # shared-memory destination is the same either way.
                                        if _csf_raw(dw[4]):
                                            _cp16seg(
                                                cp16,
                                                mBlobW,
                                                sfb_w,
                                                raw_a + blk16 + col16,
                                                dst16,
                                            )
                                        else:
                                            _cp16seg(
                                                cp16,
                                                mSFB,
                                                sfb_w,
                                                sfb_exp + blk16 + col16,
                                                dst16,
                                            )
                                    else:
                                        _cp16seg(
                                            cp16,
                                            mSFB,
                                            sfb_w,
                                            sfb_exp + blk16 + col16,
                                            dst16,
                                        )
                            elif cutlass.const_expr(fuse):
                                if cutlass.const_expr(csf_a or csf_b):
                                    _csf_stage(
                                        mBlob,
                                        mBlobW,
                                        sfb_b,
                                        dw,
                                        nst,
                                        nxt * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        grpw,
                                        sfb_stage,
                                        True,
                                        csf_a,
                                        csf_b,
                                    )
                                if cutlass.const_expr(csf_c or csf_d):
                                    _csf_stage_tile16(
                                        mBlob,
                                        mBlobW,
                                        sfb_w,
                                        dw,
                                        nst,
                                        nxt * nk,
                                        rb,
                                        wln,
                                        ln,
                                        par,
                                        nk,
                                        NKT,
                                        kind0,
                                        trnd,
                                        NTHR,
                                        sfb_stage,
                                        csf_c,
                                        csf_d,
                                    )

                                for it in cutlass.range_constexpr(reps_f):
                                    fidx = (tid % nfuse) + it * NTHR
                                    hh = fidx // (32 * nk)
                                    cg = (fidx // 32) % nk
                                    cc = fidx % 32
                                    # gate rows start at n0 and up rows at I + n0; each
                                    # half has its own 64-row slot in its 128-row block
                                    nrow = I32(n0) + hh * I
                                    hb8 = ((nrow % 128) // 64) * 2
                                    col = I64(nxt * nk + cg) * 128 + I64(cc * 4 + hb8)
                                    stock = (
                                        sfb_exp + (I64(nrow) // 128) * (NKT * 128) + col
                                    )
                                    if cutlass.const_expr(csf_on):
                                        # One base per matrix of the fused pair, and the block
                                        # index inside that matrix: the donor's ``nrow`` carries
                                        # the kind offset, which for a raw half-segment of an
                                        # encoded container belongs to the matrix's own rows.
                                        # ``rb`` is it exactly, because the geometry gate
                                        # requires an intermediate size that is a multiple of
                                        # 128 and an even split of the prepared w13 grid.
                                        take = (skpa + (skpb - skpa) * hh) == 0
                                        raw = (
                                            _csf_raw(dw[4])
                                            + (_csf_raw(dw[9]) - _csf_raw(dw[4])) * hh
                                        )
                                        sb = (
                                            raw_a
                                            + (raw_b - raw_a) * hh
                                            + rb * (NKT * 128)
                                            + col
                                        )
                                    else:
                                        take = True
                                        raw = 0
                                        sb = stock
                                    dstw = cg * 128 + cc * 4 + hh * 2 + nst * (nk * 128)
                                    if take:
                                        # Raw bytes come from the container; encoded bytes this
                                        # launch left undecoded come from the prepared slab.
                                        if raw:
                                            _cp8seg(cp8, mBlobW, sfb_w, sb, dstw)
                                        else:
                                            _cp8seg(cp8, mSFB, sfb_w, stock, dstw)
                            else:
                                for it in cutlass.range_constexpr(reps_b):
                                    sidx = (tid % nsfb) + it * NTHR
                                    cg = sidx // BN
                                    m = sidx % BN
                                    dst = (
                                        (m % 32) * 4
                                        + (m // 32)
                                        + cg * 128
                                        + nst * (nk * 128)
                                    )
                                    nrow = n0 + I32(m)
                                    col = I64(nxt * nk + cg) * 128 + I64(
                                        (nrow % 32) * 4 + ((nrow // 32) % 4)
                                    )
                                    blk = I64(nrow // 128) * (NKT * 128)
                                    if cutlass.const_expr(csf_on):
                                        # The same choice as the 8-byte and 16-byte sites: raw
                                        # bytes live in the container, undecoded encoded bytes
                                        # live in the prepared slab.
                                        if _csf_raw(dw[4]):
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mBlobW,
                                                        U32,
                                                        (raw_a + rb * (NKT * 128) + col)
                                                        * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                        else:
                                            cute.copy(
                                                cp4,
                                                cute.make_tensor(
                                                    _gp(
                                                        mSFB,
                                                        U32,
                                                        (sfb_exp + blk + col) * 4,
                                                        4,
                                                    ),
                                                    cute.make_layout(1),
                                                ),
                                                cute.make_tensor(
                                                    sfb_w.iterator + dst,
                                                    cute.make_layout(1),
                                                ),
                                            )
                                    else:
                                        cute.copy(
                                            cp4,
                                            cute.make_tensor(
                                                _gp(
                                                    mSFB,
                                                    U32,
                                                    (sfb_exp + blk + col) * 4,
                                                    4,
                                                ),
                                                cute.make_layout(1),
                                            ),
                                            cute.make_tensor(
                                                sfb_w.iterator + dst,
                                                cute.make_layout(1),
                                            ),
                                        )
                        cute.arch.cp_async_commit_group()
                        st = kt % ST
                        for kb in cutlass.range_constexpr(KB):
                            cute.copy(
                                sm_cp_A,
                                tCsA_v[None, None, kb, st],
                                tCrA_v[None, None, kb],
                            )
                            cute.copy(
                                sm_cp_B,
                                tCsB_v[None, None, kb, st],
                                tCrB_v[None, None, kb],
                            )
                            if cutlass.const_expr(c1_swap):
                                sfa_i, sfb_i = st, kt
                            else:
                                sfa_i, sfb_i = kt, st
                            cute.copy(
                                sm_cp_SFA,
                                cute.filter_zeros(tCsSFA_v[None, None, None, sfa_i])[
                                    None, None, kb
                                ],
                                cute.filter_zeros(tCrSFA_v)[None, None, kb],
                            )
                            cute.copy(
                                sm_cp_SFB,
                                cute.filter_zeros(tCsSFB_v[None, None, None, sfb_i])[
                                    None, None, kb
                                ],
                                cute.filter_zeros(tCrSFB_v)[None, None, kb],
                            )
                            cute.gemm(
                                tiled_mma,
                                acc,
                                [tCrA[None, None, kb], tCrSFA[None, None, kb]],
                                [tCrB[None, None, kb], tCrSFB[None, None, kb]],
                                acc,
                            )

                    scale = mGsW[e] / mGsA[0]
                    if cutlass.const_expr(fuse):
                        MN = BN // 32
                        VM = (BM * BN // NTHR) // MN
                        cute.arch.sync_threads()
                        for i in cutlass.range_constexpr(2 * VM):
                            gv = acc[i] * scale
                            uv = acc[i + 2 * VM] * scale
                            av = (gv / (cute.exp(-gv) + F32(1.0))) * uv
                            if cutlass.const_expr(c1_swap):
                                sEp[idt[i][1], idt[i][0]] = av.to(BF16)
                            else:
                                sEp[idt[i][0], idt[i][1]] = av.to(BF16)
                        cute.arch.sync_threads()
                        mq = tid // 4
                        bq = tid % 4
                        if mq < rows_s:
                            g2 = mG2[0]
                            rv = cute.make_rmem_tensor(cute.make_layout(16), BF16)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    sEp.iterator + (mq * 64 + bq * 16),
                                    cute.make_layout(16),
                                ),
                                rv,
                            )
                            vq = cute.make_rmem_tensor(cute.make_layout(16), F32)
                            am = F32(0.0)
                            for j in cutlass.range_constexpr(16):
                                vq[j] = rv[j].to(F32)
                                am = cute.arch.fmax(am, cute.arch.fmax(vq[j], -vq[j]))
                            sc = -cute.arch.fmax(
                                -(am * (g2 * F32(1.0 / 6.0))), F32(-448.0)
                            )
                            sbb = _e4m3_byte(sc)
                            sreg = cute.make_rmem_tensor(cute.make_layout(1), E4M3)
                            cute.recast_tensor(sreg, U8)[0] = U8(sbb)
                            mQs[I64(r0s + mq) * (I // 16) + I64(n0 // 16 + bq)] = U8(
                                sbb
                            )
                            ratio = g2 / cute.arch.fmax(sreg[0].to(F32), F32(1.0e-20))
                            wb = I64(r0s + mq) * (I // 8) + I64(n0 // 8 + bq * 2)
                            for w in cutlass.range_constexpr(2):
                                mQw[wb + w] = _pack_fp4x8(vq, w * 8, ratio)
                    elif cutlass.const_expr(is2):
                        obase = mOut.iterator.toint()
                        if tid < I32(BM):
                            rwv = F32(0.0)
                            tkv = I32(0)
                            if tid < rows_s:
                                rwv = mPw[r0s + tid] * scale
                                tkv = mPt[r0s + tid]
                            srw[tid] = rwv
                            stk[tid] = tkv
                        for hf in cutlass.range_constexpr(NHALF):
                            cute.arch.sync_threads()
                            for i in cutlass.range_constexpr(
                                hf * HALFV, (hf + 1) * HALFV
                            ):
                                m = idt[i][0]
                                sEp2[m, idt[i][1] - hf * 64] = (acc[i] * srw[m]).to(
                                    BF16
                                )
                            cute.arch.sync_threads()
                            for ch in cutlass.range_constexpr(NCH):
                                ii = tid + ch * NTHR
                                m = ii // CPR
                                j = ii % CPR
                                if m < rows_s:
                                    rv = cute.make_rmem_tensor(cute.make_layout(4), I32)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            _sw(sEp2.iterator, m * 32 + j * 4, 16),
                                            cute.make_layout(4),
                                        ),
                                        rv,
                                    )
                                    adr = (
                                        obase
                                        + (
                                            I64(stk[m]) * NCOL
                                            + I64(n0 + hf * 64 + j * 8)
                                        )
                                        * 2
                                    )
                                    _red_v4(adr, rv[0], rv[1], rv[2], rv[3])
                    else:
                        gC = cute.make_tensor(
                            _gp(mOut, F32, (I64(r0s) * NCOL + I64(n0)) * 4),
                            cute.make_layout((BM, BN), stride=(NCOL, 1)),
                        )
                        tCgC = thr_mma.partition_C(gC)
                        for i in cutlass.range_constexpr(cute.size(acc)):
                            m = idt[i][0]
                            if m < rows_s:
                                tCgC[i] = acc[i] * scale

        return kern1

    # One capture buffer covers both grouped GEMMs: the second gets its own
    # trailing region so the two staged tiles never share an index.
    DBG_BYTES = [
        NT1 * WMAX * (H // TK1) * (TK1 // 64) * 512,
        NT2 * WMAX * (I // TK2) * (TK2 // 64) * 512,
    ]
    k_gemm1 = gemm_kernel1(
        TK1, ST1, H, N13_PAD, N13, False, fuse=swiglu, gath=True, epad=EPI1, NT=NT1
    )
    k_gemm2 = gemm_kernel2(
        TK2, ST2, I, H, H, True, epad=EPI2, NT=NT2, dbase=DBG_BYTES[0]
    )

    @cute.jit
    def prog(
        mIds,
        mW,
        mX,
        mW13,
        mW13sf,
        mW13gs,
        mW2,
        mW2sf,
        mW2gs,
        mA13,
        mA2,
        mPt,
        mPw,
        mWk,
        mMeta,
        mAq1W,
        mAq1B,
        mSf1W,
        mSf1B,
        mHb,
        mAq2W,
        mAq2B,
        mSf2W,
        mSf2B,
        mOut,
        mBlob,
        mBlobW,
        mDesc,
        mDbg,
        stream: cuda.CUstream,
    ):
        npz = (NZ + NQ + NTHR - 1) // NTHR
        # bit 2 of ``parts``: skip the routing kernel so an experiment can freeze one
        # prepared work list and pair scatter under both arms (k_prep also zero-fills
        # the output and quantizes the activations, which is why the arms that skip it
        # reuse a workspace that already has them).
        if cutlass.const_expr(parts & 4):
            k_prep(mIds, mW, mPt, mPw, mWk, mMeta, mX, mA13, mAq1W, mSf1B, mOut).launch(
                grid=[1 + npz, 1, 1], block=[NTHR, 1, 1], stream=stream
            )
        if cutlass.const_expr(parts & 1):
            k_gemm1(
                mAq1B,
                mSf1W,
                mW13,
                mW13sf,
                mW13gs,
                mA13,
                mWk,
                mMeta,
                mHb,
                mPw,
                mPt,
                mAq2W,
                mSf2B,
                mA2,
                mBlob,
                mBlobW,
                mDesc,
                mDbg,
            ).launch(
                grid=[NT1, GY, 1],
                block=[NT1_T, 1, 1],
                max_number_threads=[NT1_T, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        if cutlass.const_expr(not swiglu and parts & 2):
            na = (P * (I // 32) + NTHR - 1) // NTHR
            k_act(mHb, mA2, mAq2W, mSf2B).launch(
                grid=[na, 1, 1], block=[NTHR, 1, 1], stream=stream
            )
        if cutlass.const_expr(parts & 2):
            k_gemm2(
                mAq2B,
                mSf2W,
                mW2,
                mW2sf,
                mW2gs,
                mA2,
                mWk,
                mMeta,
                mOut,
                mPw,
                mPt,
                mAq2W,
                mSf2B,
                mA2,
                mBlob,
                mBlobW,
                mDesc,
                mDbg,
            ).launch(grid=[NT2, GY, 1], block=[NT2_T, 1, 1], stream=stream)

    return prog, dict(P=P, PA=PA, WMAX=WMAX, DBG=DBG_BYTES)


# Plans and compiled kernels only: scratch belongs to the caller (see
# ``allocate_workspace``) so layers and concurrent streams never share it.
_COMPILED: dict = {}


def _check_shape(H: int, I: int, N13: int) -> None:
    if H % 128 or I % 64:
        raise ValueError(
            f"SM12x W4A4 MoE needs hidden_size % 128 == 0 and "
            f"intermediate_size % 64 == 0, got {H} and {I}."
        )
    if N13 not in (I, 2 * I):
        raise ValueError(f"w13 must have I or 2*I rows, got {N13} for I={I}.")
    if N13 == I and I < BN:
        # unfused GEMM1 clamps its last N tile to NCOL - BN, negative below BN
        raise ValueError(
            f"SM12x W4A4 ReLU2 MoE needs intermediate_size >= {BN}, got {I}."
        )


def _entry(T, H, I, N13, E, TOPK, dev, csf=0, dbg=0, parts=3, standin=0):
    """Compile plan for one (device, geometry, format, parts, capture) tuple.

    The key carries the scale *format* and which multiplies are launched, never
    the number of layers, how many experts share one container or how big that
    container is: every layer of a model and every expert of a layer share one
    compilation of the same (geometry, tactic, format) kernel.  It carries the
    stand-in flag too, because that flag decides whether the two prepared-scale
    arguments are bound with a static length or a dynamic one -- a kernel compiled
    against a slab's baked-in length must not be handed a 16-byte stand-in.
    """
    _check_shape(H, I, N13)
    key = (dev, T, H, I, N13, E, TOPK, csf, dbg, parts, bool(standin))
    entry = _COMPILED.get(key)
    if entry is None:
        swiglu = N13 == 2 * I
        prog, meta = _build(T, H, I, N13, E, TOPK, swiglu, csf, dbg, parts)
        P, PA, WMAX = meta["P"], meta["PA"], meta["WMAX"]
        shapes = (
            ((P,), torch.int32),  # token of each expert-major pair
            ((P,), torch.float32),  # router weight of each pair
            ((3, WMAX), torch.int32),  # M-tile work list: expert, first row, rows
            ((4,), torch.int32),  # work-list length
            ((T * (H // 2),), torch.uint8),  # NVFP4 hidden states
            ((T * (H // 16),), torch.uint8),  # their block scales
            ((1 if swiglu else P * N13,), torch.float32),  # ReLU2 GEMM1 output
            ((PA * (I // 2),), torch.uint8),  # NVFP4 intermediate
            ((PA * (I // 16),), torch.uint8),  # its block scales
        )
        entry = [prog, shapes, None, meta["DBG"]]
        _COMPILED[key] = entry
    return entry


def allocate_workspace(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    is_gated: bool,
    device: torch.device,
    csf: int = 0,
    dbg: int = 0,
    parts: int = 7,
) -> list[torch.Tensor]:
    """Scratch for one ``run_moe_csf`` token count; byte-identical to the donor's.

    Every byte is rewritten from the inputs on each call, but a workspace must
    not be used by two launches that can run concurrently.  The container is a
    weight-side input rather than scratch, so it needs no workspace slot.
    """
    N13 = intermediate_size * (2 if is_gated else 1)
    _, shapes, _, _ = _entry(
        num_tokens,
        hidden_size,
        intermediate_size,
        N13,
        num_experts,
        top_k,
        torch.device(device),
        csf,
        dbg,
        parts,
    )
    return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in shapes]


def capture_plan(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    is_gated: bool,
) -> list[tuple[int, int, int, int]]:
    """Capture layout of the ``dbg`` byte dump, one tuple per grouped GEMM.

    ``(nt, wmax, k_tiles, stage_bytes)``: the kernel writes the staged scale tile
    it is about to consume at ``((widx * nt + ntile) * k_tiles + kt) *
    stage_bytes``, so a capture buffer needs ``nt * wmax * k_tiles * stage_bytes``
    bytes per grouped GEMM.  What it writes is the swizzled shared-memory tile
    itself, which is exactly what the raw and the compressed staging must agree
    on; the index does not depend on the scale format.
    """
    N13 = intermediate_size * (2 if is_gated else 1)
    BM, TK1, _, TK2, _, _, _ = tactics(
        num_tokens, hidden_size, intermediate_size, N13, num_experts, top_k, is_gated
    )
    P = num_tokens * top_k
    WMAX = min(num_experts, P) + (P + BM - 1) // BM
    NT1 = (intermediate_size // 64) if is_gated else ((N13 + BN - 1) // BN)
    NT2 = hidden_size // BN
    return [
        (
            NT1,
            WMAX,
            hidden_size // TK1,
            (TK1 // 64) * 512,
            NT1 * WMAX * (hidden_size // TK1) * (TK1 // 64) * 512,
        ),
        (
            NT2,
            WMAX,
            intermediate_size // TK2,
            (TK2 // 64) * 512,
            NT2 * WMAX * (intermediate_size // TK2) * (TK2 // 64) * 512,
        ),
    ]


# The three launch controls the kernel always binds -- the container, its descriptor table
# and the staged-byte dump -- for a launch that reads none of them. They are read-only,
# device-resident and never written by a launch that did not ask for the dump, so they are
# made once per device rather than per call: an allocation on the launch critical path is
# exactly what the donor went to some trouble to avoid. Sizes match what the experiment
# passed: a 16-byte blob (16-byte aligned, a multiple of 4 long, so its int32 alias is
# legal) and a 4-word descriptor.
_DUMMY_CONTROLS: dict = {}


def donor_controls(dev, experts: int, blob, desc, capture):
    """Stand in for whichever of the three launch controls the caller did not supply.

    The packed decode launch supplies the container and its descriptor, and a debug launch
    supplies its own capture buffer; whatever is missing comes from the per-device cache.
    """
    if blob is None or desc is None or capture is None:
        key = (dev, int(experts))
        entry = _DUMMY_CONTROLS.get(key)
        if entry is None:
            entry = (
                torch.zeros(16, dtype=torch.uint8, device=dev),
                torch.zeros(4, dtype=torch.int32, device=dev),
                torch.zeros(16, dtype=torch.uint8, device=dev),
            )
            _DUMMY_CONTROLS[key] = entry
        blob, desc, capture = (
            entry[0] if blob is None else blob,
            entry[1] if desc is None else desc,
            entry[2] if capture is None else capture,
        )
    return blob, desc, capture


# Launch-critical zeros for the arguments the donor leaves unset. The packed-scale path
# needs five of them, and they are read-only, device-resident and never captured into a
# graph — a launch only ever writes its own output tile and the counters it is given, so
# a write to the zeros would not be observable here either way. They are made once per
# device: an allocation on a launch critical path is exactly what the donor went to some
# trouble to avoid.
_DONOR_DUMMY: dict = {}


def donor_dummies(dev, experts: int, scale_a_placeholder, capture):
    """Return ``(w2_sf_off, w13_sf_off, w2_alpha, w13_alpha, capture)`` for one launch.

    The first two are this layer's own prepared global-scale tensors, so the caller
    supplies them; the three that are genuinely dummy come from the per-device cache.
    """
    key = (dev, int(experts))
    entry = _DONOR_DUMMY.get(key)
    if entry is None:
        entry = (
            torch.zeros(1, dtype=torch.float32, device=dev),
            torch.ones(1, dtype=torch.float32, device=dev),
            torch.zeros(experts, dtype=torch.int32, device=dev),
        )
        _DONOR_DUMMY[key] = entry
    w2_alpha, w13_alpha, capture_fallback = entry
    return (
        scale_a_placeholder,
        scale_a_placeholder,
        w2_alpha,
        w13_alpha,
        capture if capture is not None else capture_fallback,
    )


@torch.no_grad()
def run_moe_w4a4(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,
    a13_gs: torch.Tensor,
    a2_gs: torch.Tensor,
    out: torch.Tensor,
    workspace: Optional[list[torch.Tensor]] = None,
    *,
    csf: int = 0,
    blob: Optional[torch.Tensor] = None,
    desc: Optional[torch.Tensor] = None,
    csf_verified: int = 0,
    capture: Optional[torch.Tensor] = None,
    parts: int = 7,
) -> torch.Tensor:
    """Routed-expert W4A4 MoE forward into ``out``, with a scale container.

    The donor's contract, plus: ``csf`` is the bitmask of expert-scale staging to
    enable (1 gate, 2 up, 4 down decode a physically ordered container, 8 gate / 16 up
    decode a tile-ordered one; 0 keeps the donor's cp.async staging everywhere, 3
    decodes only GEMM1's gate/up halves, 4 only GEMM2's, 24 only GEMM1's halves in tile
    order), ``blob`` and ``desc`` are the container and its
    descriptor table from ``codec.pack_matrices``, ``parts`` selects which grouped
    GEMMs launch (bit 0 GEMM1, bit 1 GEMM2, bit 2 the routing and
    activation-quantization kernel; 7 is the donor's sequence) and ``capture``,
    when given, receives the staged scale bytes of every work item and K tile.
    Routing is an ``atomicAdd`` scatter, so two launches of the same logical routes
    can put a pair in a different slot: prepare once with bit 2 set, then drive the
    arms with the rest cleared on the same workspace before comparing anything
    downstream of it.

    Args:
        hidden_states: BF16 ``[T, H]``; quantized to NVFP4 inside the op.
        topk_ids: int32 ``[T, TOPK]`` expert ids; slots with an id outside
            ``[0, E)`` contribute nothing.
        topk_weights: FP32 ``[T, TOPK]`` router weights.
        w13: uint8 ``[E, N13, H/2]``; ``N13 == 2*I`` is SwiGLU with gate rows
            first, ``N13 == I`` is ReLU2.
        w13_sf: E4M3 ``[E, pad128(N13), pad4(H/16)]`` 128x4-swizzled scales.  For a mask
            that decodes every projection this may be a 16-byte stand-in instead, which is
            all a packed layer still publishes (see ``_csf_covers_scales``).
        w13_gs: FP32 ``[E]`` global scales.
        w2, w2_sf, w2_gs: the same for the ``[E, H, I/2]`` down projection.
        a13_gs: FP32 one-element activation global scale of the GEMM1 input
            (the quantization multiplier, i.e. ``1 / input_scale``).
        a2_gs: the same for the GEMM2 input.
        out: BF16 ``[T, H]`` output; overwritten.
        workspace: from ``allocate_workspace`` for this token count; a fresh
            one is allocated when omitted.

    Keyword additions, all defaulting to the donor's behaviour: ``csf`` is the
    expert-scale staging mask (1 gate, 2 up and 4 down decode a physically ordered
    container, 8 gate and 16 up a tile-ordered one; 0 keeps the donor's cp.async
    staging everywhere), ``blob`` and ``desc`` are the container and its descriptor
    table, ``csf_verified`` is the mask the caller checked the container's stored orders
    against and the only thing that lets ``w13_sf``/``w2_sf`` be stand-ins (it must equal
    ``csf`` and cover every projection; 0, the default, demands the prepared slabs),
    ``capture`` asks for the ``dbg`` staged-byte dump (see ``capture_plan``)
    and ``parts`` selects which multiplies launch (bit 0 GEMM1, bit 1 GEMM2, bit 2
    routing and activation quantization; 7 is the donor's sequence).

    Requires ``H % 128 == 0`` and ``I % 64 == 0``, and for a nonzero ``csf`` also
    ``N13 == 2 * I``, ``I % 128 == 0`` and ``H % 128 == 0``: the two stagings CSF
    implements. Kernels are specialized and cached per token count, geometry,
    tactic, scale format, launched multiplies and capture flag -- never per layer, per
    expert count or per container length -- and the first call for a new key compiles,
    which must not happen under CUDA graph capture.  A matrix the container flags raw
    is staged from its own prepared bytes *inside the container*, at the offset its
    descriptor names, so a fallback costs that one matrix and no prepared scale slab
    has to stay resident to catch it.
    """
    T, H = hidden_states.shape
    E, N13, _ = w13.shape
    I = w2.shape[2] * 2
    TOPK = topk_ids.shape[1]
    dev = hidden_states.device
    pad = lambda n, m: (n + m - 1) // m * m  # noqa: E731
    # A 16-byte stand-in for a prepared scale slab is legal only on a path that can never
    # read it -- every projection decodes *and* the caller checked the container's stored
    # orders against that same mask -- because an order-incompatible mask falls through to
    # the donor's cp.async out of those bytes. ``csf_verified`` is the mask the caller
    # proved, not a re-derivation: the nibbles that would answer it live behind the
    # descriptor on the device, and reading them back per launch is the thing this avoids.
    # Zero (every stock and every partial-mask call) keeps the donor's exact-shape rule.
    wants = (
        (E, pad(N13, 128), pad(H // 16, 4)),
        (E, pad(H, 128), pad(I // 16, 4)),
    )
    standin = bool(csf_verified)
    if standin and (csf_verified != csf or not _csf_covers_scales(csf)):
        raise ValueError(
            f"csf_verified={csf_verified} proves the stored orders of another mask than "
            f"csf={csf}, or of a mask that leaves a projection to the donor's cp.async "
            "staging: either way an encoded matrix would be read out of the prepared slab, "
            f"so a {tuple(w13_sf.shape)} stand-in is not enough. Hand this launch its "
            "prepared scale tensors."
        )
    for sf, want in zip((w13_sf, w2_sf), wants):
        if tuple(sf.shape) == want:
            continue
        if (
            not standin
            or not sf.is_contiguous()
            or sf.numel() < 16
            or sf.numel() % 4
            or sf.data_ptr() % 16
        ):
            raise ValueError("w13_sf / w2_sf must be [E, pad128(rows), pad4(K/16)].")
    # The staged-byte dump is the caller's ask, read out of the caller's argument before
    # anything stands in for it: a launch that did not ask for it compiles the donor's
    # no-dump kernel, and one that did gets its own buffer rather than a placeholder.
    dbg = 1 if capture is not None else 0
    if csf:
        if blob is None or desc is None:
            raise ValueError("csf needs the packed container and its descriptor table")
        if N13 != 2 * I or I % 128 or H % 128:
            raise NotImplementedError(
                "CSF staging implements the fused SwiGLU and flat-N down stagings only."
            )
        if blob.data_ptr() % 16 or blob.numel() % 4 or not blob.is_contiguous():
            raise ValueError(
                "csf blob must be a contiguous uint8 tensor, 16-byte aligned, with a "
                f"length that is a multiple of 4; got {tuple(blob.shape)} {blob.dtype} "
                f"at 0x{blob.data_ptr():x}"
            )
        if (
            desc.data_ptr() % 16
            or not desc.is_contiguous()
            or desc.numel() < E * 3 * CSF_DESC
        ):
            raise ValueError(
                f"csf desc must be a contiguous int32 table of at least "
                f"{E * 3 * CSF_DESC} words, 16-byte aligned; got {tuple(desc.shape)} "
                f"{desc.dtype}"
            )
    blob, desc, capture = donor_controls(dev, E, blob, desc, capture)
    entry = _entry(T, H, I, N13, E, TOPK, dev, csf, dbg, parts, standin)
    prog, shapes, compiled, dbg_bytes = entry
    if compiled is None and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "SM12x W4A4 MoE must be compiled for this shape before graph capture."
        )
    if dbg and capture.numel() < sum(dbg_bytes):
        raise ValueError(
            f"capture needs {sum(dbg_bytes)} bytes for this shape, got {capture.numel()}"
        )
    if workspace is None:
        workspace = allocate_workspace(
            T, H, I, E, TOPK, N13 == 2 * I, dev, csf, dbg, parts
        )
    elif [tuple(t.shape) for t in workspace] != [s for s, _ in shapes]:
        raise ValueError("workspace was allocated for a different shape.")
    pt, pw, wk, mt, aq1, sf1, hb, aq2, sf2 = workspace

    args = (
        topk_ids.reshape(-1),
        topk_weights.reshape(-1),
        hidden_states,
        w13.reshape(-1),
        w13_sf.view(torch.uint8).reshape(-1).view(torch.int32),
        w13_gs,
        w2.reshape(-1),
        w2_sf.view(torch.uint8).reshape(-1).view(torch.int32),
        w2_gs,
        a13_gs.reshape(1),
        a2_gs.reshape(1),
        pt,
        pw,
        wk,
        mt,
        aq1.view(torch.int32),
        aq1,
        sf1.view(torch.int32),
        sf1,
        hb,
        aq2.view(torch.int32),
        aq2,
        sf2.view(torch.int32),
        sf2,
        out,
        blob.reshape(-1),
        blob.view(torch.int32).reshape(-1),
        desc.reshape(-1),
        capture.reshape(-1),
    )
    if compiled is None:
        # The container, its word alias and the capture buffer are marked dynamic;
        # the descriptor table's length follows from the expert count, which is in
        # the key.  A static shape would bake the container's length into the
        # compilation -- trace_check.py shows that it does -- which would either
        # have to join the key (one compilation per layer's literal count, which is
        # what the key is supposed to avoid) or silently misbind the next
        # checkpoint.  All three are 1-D contiguous, as the marker requires.
        # A stand-in binding adds the two scale arguments: a layer that released its
        # prepared slab hands 16 bytes and one that kept it hands the slab, so neither
        # length may be baked in (the kernel takes only the address).  Under every other
        # call the donor's static bindings stay exactly as they were.
        tail = len(args) - 4  # the four added tensors, in prog's order
        dynamic = (tail, tail + 1, tail + 3)  # blob bytes, blob words, capture
        if standin:
            dynamic += (4, 7)  # w13_sf, w2_sf
        fake = []
        for i, t in enumerate(args):
            d = from_dlpack(t, assumed_align=16, enable_tvm_ffi=True)
            # 16-byte alignment is divisibility 16 measured in bytes and 4 measured
            # in the int32 alias; ask for 16 words and the real DLPack binder rejects
            # the 16-byte dummy the raw control passes (check_binder in test_codec.py
            # binds that very tensor)
            div = 4 if i in dynamic and i in (tail + 1, 4, 7) else 16
            fake.append(
                d.mark_compact_shape_dynamic(0, divisibility=div) if i in dynamic else d
            )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        compiled = cute.compile(prog, *fake, stream, options="--enable-tvm-ffi")
        entry[2] = compiled
    compiled(*args)
    return out
