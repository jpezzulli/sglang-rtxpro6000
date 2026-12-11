# Penny Royal 3.2.2

*Release candidate. No tag, image or digest exists yet — the published release
remains [3.2.1](RELEASE_NOTES_3.2.1.md). A new version does not change a server
that is already running; you relaunch to pick it up.*

## Faster Flash-Next starts on one GPU

Penny Royal 3.2.1 already packed the model's FP8 expert scales losslessly, but every
start re-encoded them on the host, the serialized target expert weights were
materialized and copied tensor by tensor, and the host PLE table waited until the
target weights had finished. 3.2.2 reuses or overlaps all three on the maintained
single-GPU FR-Spec recipe.

- **Packed scales survive a restart.** The validated packed payload for each of the
  48 expert layers is stored beside the identity that produced it and restored on the
  next start: the encode is skipped, the verification is not. Another checkpoint or
  layout is a clean miss, never a wrong reuse. `SGLANG_SM12X_PACKED_SCALE_CACHE`
- **Bulk expert placement.** Routed-expert weights arrive as aligned extents into
  pinned slots with one batched descriptor scatter, and the scatter plan is cached
  (16 MiB for the qualified checkpoint). `SGLANG_MOE_BULK_LOAD`, with
  `SGLANG_MOE_BULK_PAGE_CACHE` on a host with RAM to spare; a topology that is not
  covered logs one reason and stays on the stock loader.
- **Early RAM PLE reads.** Reader threads plan, map and stream the host PLE table
  while the launch builds the model and reads the target weights, and host
  page-locking waits until the rows are in place. `SGLANG_PLE_EARLY_READ`. Direct I/O
  of PLE shards stays a separate opt-in for standalone launches, `SGLANG_PLE_DIRECT_FILL`.

These are the defaults on the qualified single-GPU launch and every override is
preserved; two-GPU startup is unchanged. Two warm boots of the qualified source were
replying over the LAN in **2:47.6** and **2:13.8**, with 48 cached packed-scale entries
(3.88 GiB) and one 16 MiB plan on disk. Thanks to **aiueo52**, whose Hyperburst v6
reader and bulk expert loader this is adapted from, with the two-GPU destination
geometry and the completion handoff added here.
[Source lineage](PROVENANCE.md#322-startup-and-prefill-source)

## One process to start FR-Spec

The recipe used to start two extra Python interpreters before serving: one to ask
PyTorch how many GPUs the launch was granted, one to derive the NIXL FILE namespace.
Both now run in the interpreter that then calls the SGLang CLI, and the bundled FR-Spec
token map is hashed as it sits on disk for that namespace. This covers the native
recipe and the container's built-in startup; a startup file you mount yourself keeps
the existing route.

## Two kernel selections and two upstream fixes

- **Packed M64 gate/up at 4,096 rows.** The 4,096-row prefill dispatch of the packed
  SM12x path takes the 64-row gate/up tile. In the paired cold-prefix runs behind that
  choice the 489,921-token scheduler prefill went from **44.462 s with the 32-row tile
  to 40.261 s with the 64-row tile**, and the 63,906-token one from **4.686 s to 4.888
  s**: 4.2 s gained on the long prefill, 0.2 s given up on the short one, so the tile
  is scoped to that dispatch rather than made a general rule. The 64-row output
  matched the qualified 32-row bytes bit for bit on balanced and skewed routing.
  [Measurements](RESULTS.md#penny-royal-322)
- **Block-exit completion on SM120.** The HyperConnection MIX2 and FP8 GEMV Triton
  kernels drop the explicit dependent-launch trigger, because CUDA fires it once every
  block of the primary kernel has exited; they still wait. Nothing changes until you
  enable `SGLANG_TRITON_PDL=1`, which stays off by default.
- **QSA draft rows valid-first.** Jim Smith (**@jhsmith409**) ported
  [sgl-project/sglang#56455](https://github.com/sgl-project/sglang/pull/56455)
  ([#228](https://github.com/jpezzulli/sglang-rtxpro6000/pull/228)). The native MTP draft
  wrote its own drafted positions into the frozen selection's padding slots, so whenever
  the context was shorter than the frozen top-k it lost its own positions in attention.
  They now follow the valid entries.
- **Packed varlen PLE prefill.** Jim Smith also ported
  [sgl-project/sglang#43032](https://github.com/sgl-project/sglang/pull/43032)
  ([#229](https://github.com/jpezzulli/sglang-rtxpro6000/pull/229)). An ordinary BF16
  prefill of the Flash-Next PLE short convolution runs packed variable-length kernels
  instead of padding every request in the batch to the longest one; decode, target
  verification and other cases keep the existing path.

## What was measured

December 11 on one 96 GB RTX PRO 6000, packed scales, native NEXTN with FR-Spec,
adaptive width at xhigh, six request slots, 36 Mamba slots and the 37 GB host cache:
**1,335,936** GPU KV tokens, decode mean **206.53 tok/s** at one request and **652.89
tok/s** aggregate across six. A cold 63,906-token prompt, kernels warm, reached first
token 5.16 s after submission and then replied `READY`; a cold 489,921-token prompt
reached first token in 42.94 s and returned all three needle answers. A fresh process
restored **31,936 of 31,940 KV tokens** with its Mamba state and returned those same
three answers. The dependent tool-call and vision checks passed. This was focused
testing of the changed startup path; two-GPU coverage here is CPU launch checks.
[Settings, interval counts and the tile
pairing](RESULTS.md#penny-royal-322) · [Release record](release-3.2.2.json)

## Updating

Use the launch files that match your image. For native installs, follow the build guide
to install the matching runtime and FlashInfer kernels before restarting; the packed-scale
and bulk-plan caches are keyed by checkpoint identity, so a changed checkpoint simply
misses. [Container guide](docker/pennyroyal/README.md) · [Native
upgrade](BUILD.md#update-an-existing-install)

<details>
<summary>Pull requests in Penny Royal 3.2.2</summary>

- [#228](https://github.com/jpezzulli/sglang-rtxpro6000/pull/228) QSA MTP draft rows valid-first — Jim Smith, port of upstream #56455
- [#229](https://github.com/jpezzulli/sglang-rtxpro6000/pull/229) Packed varlen PLE short-conv prefill — Jim Smith, port of upstream #43032
- [#231](https://github.com/jpezzulli/sglang-rtxpro6000/pull/231) Signal SM120 dependent launches at block exit
- [#232](https://github.com/jpezzulli/sglang-rtxpro6000/pull/232) Select M64 gate/up for 4,096-row packed expert prefill
- [#233](https://github.com/jpezzulli/sglang-rtxpro6000/pull/233) Support direct reads for Flash-Next host PLE shards
- [#234](https://github.com/jpezzulli/sglang-rtxpro6000/pull/234) Reuse validated packed expert scales on warm starts
- [#235](https://github.com/jpezzulli/sglang-rtxpro6000/pull/235) Overlap early RAM PLE reads with target weight loading
- [#236](https://github.com/jpezzulli/sglang-rtxpro6000/pull/236) Load TP1 Flash-Next experts in bulk — adapted from aiueo52's Hyperburst loader
- [#237](https://github.com/jpezzulli/sglang-rtxpro6000/pull/237) Parallelize RAM PLE reads and defer host pinning
- [#238](https://github.com/jpezzulli/sglang-rtxpro6000/pull/238) Start native and built-in Docker FR-Spec in one Python process

All ten are incorporated in the qualified candidate source and remain open until the
release merges them.

</details>
