# Penny Royal 3.2.2

## Faster Flash-Next starts on one GPU

With FR-Spec, Penny now saves two pieces of work from the first start. It keeps
the model’s losslessly packed expert scales and a plan for loading the expert
weights in bulk. On restart, Penny checks both against the checkpoint and reuses
valid entries. On our Flash-Next model, the scales used **3.88 GiB** of disk
space and the plan used **16 MiB**.

Keep your existing cache directory across restarts. Native installs use
`$CACHE_BASE/sglang/` and Docker uses `/cache/sglang/`. Both caches work with
NIXL off. No new settings are required.

Penny also starts reading the RAM-backed embedding table (PLE) while the GPU
weights load. The loader pins the table in memory once the reads finish and
uses the system page cache for expert weights when there’s enough free RAM.
Two-GPU startup defaults stay the same.

Thanks to **aiueo52** for the [Hyperburst bulk loader and parallel reader](PROVENANCE.md#322-startup-and-prefill-source)
that these changes build on.

## One process to start FR-Spec

The native and built-in Docker launchers now check GPU access and derive the
NIXL cache identity in the Python process that starts the server. This saves two
interpreter launches. The bundled FR-Spec token map is part of that identity.

## Prefill and draft attention

- **Packed expert prefill.** At 4,096 rows, the gate and up projections now
  process 64 rows per tile. In paired runs, prefill fell from 44.46 to 40.26
  seconds at 489,921 tokens and rose from 4.69 to 4.89 seconds at 63,906 tokens.
  The output matched the previous 32-row kernel byte for byte on both tested
  routing patterns. [Measurements](RESULTS.md#penny-royal-322)
- **Draft attention.** On short contexts, QSA could hide new draft positions in
  unused slots. Penny now places them directly after the valid entries.
  [#228](https://github.com/jpezzulli/sglang-rtxpro6000/pull/228)
- **Mixed-length prompts.** The PLE short convolution processes ordinary BF16
  prefill batches in packed form, saving the work of padding each prompt to
  the length of the longest one. [#229](https://github.com/jpezzulli/sglang-rtxpro6000/pull/229)
- **Blackwell kernels.** With `SGLANG_TRITON_PDL=1`, the MIX2 and FP8
  matrix-vector kernels now let CUDA signal completion when the last block
  exits. This option stays off by default.

Thanks to **Jim Smith (@jhsmith409)** for bringing both the draft attention
fix and packed PLE prefill to Penny Royal from upstream SGLang
[#56455](https://github.com/sgl-project/sglang/pull/56455) and
[#43032](https://github.com/sgl-project/sglang/pull/43032).

## What we tested

On December 11, Flash-Next on one RTX PRO 6000 recovered all three keys from
a 489,921-token prompt. After a restart, NIXL restored 31,936 of 31,940 prompt
tokens with the Mamba state and the model returned all three keys again.
Dependent tool calls and vision passed. The local and GitHub Actions images both
reused all 48 packed-scale files and the bulk loading plan after a restart
with NIXL off. Two-GPU coverage was limited to CPU
launch checks. [Native results and settings](RESULTS.md#penny-royal-322)

## Updating

**Native 3.2.1 users** should [refresh the FlashInfer Python wheel](BUILD.md#from-321)
even though its version stays the same. This picks up the new packed expert
kernel selection and reuses the compiled SM120 module.

For [older native versions](BUILD.md#update-an-existing-install), follow the
upgrade for your release. For [Docker](docker/pennyroyal/README.md), update
the image and launch files together. Restart Penny to use 3.2.2.

[Release record](release-3.2.2.json)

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
- [#239](https://github.com/jpezzulli/sglang-rtxpro6000/pull/239) Update release documentation, package pins and version references
- [#240](https://github.com/jpezzulli/sglang-rtxpro6000/pull/240) Enable automatic single-GPU startup caching and parallel loading

</details>
