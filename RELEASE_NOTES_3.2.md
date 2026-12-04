# Penny Royal 3.2

Penny Royal 3.2 supports **Qwen3.8 Flash-Next NVFP4 with its native NEXTN head**. The default recipe uses FR-Spec, sizes the shared GPU cache at startup, and serves up to 524,288 tokens per request. The 27B model and all DFlash2 recipes are now deprecated. Existing configurations keep their saved profile choices.

## A Blackwell MoE backend for Flash-Next

The default single-GPU FR-Spec recipe now runs Flash-Next’s NVFP4 experts on FlashInfer’s SM12x backend. Penny prepares the expert weights and scales in the layout the kernel expects and keeps one resident copy per layer. The native NEXTN head keeps its BF16 CUTLASS path. The container and native build pair FlashInfer 0.7.5.post1 with CuTe DSL 4.8.0.

On one RTX PRO 6000, the shared GPU KV pool grew from **1,079,872 to 1,140,672 tokens**. With six warm 128K requests generating together, mean throughput rose from **496.44 to 526.31 tok/s**, a **6.0% gain**. Single-request mean throughput was essentially flat (205.41 to 203.32 tok/s). [Backend measurements](RESULTS.md#flashinfer-sm12x-on-one-rtx-pro-6000) · [Implementation](https://github.com/jpezzulli/sglang-rtxpro6000/pull/192)

## Faster decode with six active requests

Six requests drafting four tokens each give Flash-Next 24 token positions to verify at once. That exceeded the old fast kernels’ 16-row limit. The wider kernels handle all 24 rows in the dense projections, HyperConnection mix, and output head.

On one RTX PRO 6000, our warm 128K comparison averaged **526.31 aggregate tok/s** on that SM12x build and **722.10 tok/s** on the wide-verify build, a **37.2% increase**. With grouped sparse-attention scoring added, the same workload averaged **743.47 tok/s**. The separate December 3 release qualification averaged **676.31 tok/s** at six requests on short prompts. [Measurements and run settings](RESULTS.md#warm-128k-decode-with-six-requests)

Thanks to **Jim Smith** for pointing us to **Lesilva’s work**. Penny used Lesilva’s kernels for wider verification and grouped sparse-attention scoring. [Lesilva’s repository](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv) · [Penny’s integration](PROVENANCE.md#wide-verification-and-grouped-qsa)

## Faster startup for the target and the NEXTN head

Flash-Next stores the target model and its native prediction head in one checkpoint. The old draft loader read the checkpoint again to find the head’s weights. Penny now checks each file’s safetensors header first and reads weight data only from the files the head needs. On the tested Flash-Next checkpoint, that narrowed the draft load to **3 of 206 shards**. [NEXTN loader change](https://github.com/jpezzulli/sglang-rtxpro6000/pull/187)

The target load uses FastSafetensors and an index of expert weight names. Shards that contain RAM-backed PLE embedding rows use the buffered CPU reader. Penny also releases FastSafetensors shard buffers after each loader pass. [Loader details](BACKENDS.md#precision-and-weight-loading)

## Serving and operations

- **Native NEXTN supports `min_p` sampling.** Thanks to aiueo52 for the original implementation. [PR #47](https://github.com/jpezzulli/sglang-rtxpro6000/pull/47)
- **Conversation caching.** Each request reports how much history it reused from GPU, host RAM, and disk. If a disk write stops partway through a prefix, HiCache records how far it got and can write the rest later. Waiting requests get another chance to run when a host backup finishes. [Memory and persistence](MEMORY-AND-PERSISTENCE.md)
- **Persistent cache recovery.** A refused cache restore releases its reserved Mamba slot. Storage attachment checks that native page hashing works before accepting traffic. NIXL also warns as disk usage approaches its configured cleanup threshold.
- **Sparse attention.** Flash-Next avoids unnecessary GPU synchronization when extending a prompt. Captured graphs use page-table metadata sized to the allocated storage.
- **Deployment settings.** Set `SERVED_MODEL_NAME` to choose the name API clients see, as requested by partizanna. WSL2 users can explicitly disable CUDA expandable segments on a single GPU using the override reported by lordfist. [Model identity](CONFIGURATION.md#models-paths-and-identity) · [WSL2 report](https://github.com/jpezzulli/sglang-rtxpro6000/issues/177)
- **Container metrics.** Prometheus workers now share their metrics directory on the container’s shared-memory mount. Thanks to Ray Chang (@CJRChang). [PR #181](https://github.com/jpezzulli/sglang-rtxpro6000/pull/181)
- **API compatibility.** This release removes the direct tensor-update endpoint, `/update_weights_from_tensor`. The disk, distributed, and IPC weight-update routes remain available.

## Updating

The 3.2 image pins the FlashInfer, CuTe DSL, and FastSafetensors versions used for native qualification. Both the local and hosted images passed streaming generation and parallel tool calls on the RTX PRO 6000.

When updating the container, use the launch files that match your image. For a native 3.1.7 installation, follow the dependency upgrade instructions before restarting. The public defaults remain tiered speculation and medium reasoning. [Container guide](docker/pennyroyal/README.md) · [Native upgrade](BUILD.md#update-an-existing-install) · [Verified image digest](release-3.2.json)

The release was tested on one RTX PRO 6000. If you run two cards, we’d welcome a report covering startup, CUDA graph capture, and a served request. [TP2 field reports](https://github.com/jpezzulli/sglang-rtxpro6000/issues/161)

<details>
<summary>Pull requests in Penny Royal 3.2</summary>

**Weight loading**

- [#186](https://github.com/jpezzulli/sglang-rtxpro6000/pull/186) Keep NVFP4 scale padding on the input device (upstream fix by Ziang Li)
- [#187](https://github.com/jpezzulli/sglang-rtxpro6000/pull/187) Select native NEXTN shards from checkpoint headers
- [#188](https://github.com/jpezzulli/sglang-rtxpro6000/pull/188) Index expert weight names during loading
- [#189](https://github.com/jpezzulli/sglang-rtxpro6000/pull/189) Release FastSafetensors buffers after each loader pass
- [#190](https://github.com/jpezzulli/sglang-rtxpro6000/pull/190) Read RAM-backed PLE rows with the CPU loader

**GPU execution and sampling**

- [#191](https://github.com/jpezzulli/sglang-rtxpro6000/pull/191) Update FlashInfer and CuTe DSL
- [#192](https://github.com/jpezzulli/sglang-rtxpro6000/pull/192) Run target experts on SM12x
- [#198](https://github.com/jpezzulli/sglang-rtxpro6000/pull/198) Remove unnecessary QSA stream synchronizations
- [#199](https://github.com/jpezzulli/sglang-rtxpro6000/pull/199) Fix captured QSA page-table sizing
- [#200](https://github.com/jpezzulli/sglang-rtxpro6000/pull/200) Widen FP8 projections, HyperConnection mix, and output-head verification
- [#201](https://github.com/jpezzulli/sglang-rtxpro6000/pull/201) Group QSA scoring for four-token verification
- [#202](https://github.com/jpezzulli/sglang-rtxpro6000/pull/202) Apply min_p during native NEXTN verification
- [#203](https://github.com/jpezzulli/sglang-rtxpro6000/pull/203) Run grouped-QSA dispatch tests directly
- [#208](https://github.com/jpezzulli/sglang-rtxpro6000/pull/208) Select target and draft backends for each GPU topology

**Cache and scheduling**

- [#193](https://github.com/jpezzulli/sglang-rtxpro6000/pull/193) Track the written NIXL prefix and handle storage worker failures
- [#194](https://github.com/jpezzulli/sglang-rtxpro6000/pull/194) Release the Mamba slot after a refused restore
- [#195](https://github.com/jpezzulli/sglang-rtxpro6000/pull/195) Check native page hashing before attaching storage
- [#196](https://github.com/jpezzulli/sglang-rtxpro6000/pull/196) Reopen admission when a host backup finishes
- [#206](https://github.com/jpezzulli/sglang-rtxpro6000/pull/206) Report cache reuse by tier for each request
- [#207](https://github.com/jpezzulli/sglang-rtxpro6000/pull/207) Warn before NIXL reaches its cleanup threshold

**API, container, and release**

- [#181](https://github.com/jpezzulli/sglang-rtxpro6000/pull/181) Move Prometheus worker metrics to shared memory (Ray Chang)
- [#197](https://github.com/jpezzulli/sglang-rtxpro6000/pull/197) Remove the direct tensor-update endpoint
- [#204](https://github.com/jpezzulli/sglang-rtxpro6000/pull/204) Honor the single-GPU CUDA allocator override
- [#205](https://github.com/jpezzulli/sglang-rtxpro6000/pull/205) Allow a custom served model name
- [#209](https://github.com/jpezzulli/sglang-rtxpro6000/pull/209) Pin the container to the qualified packages
- [#210](https://github.com/jpezzulli/sglang-rtxpro6000/pull/210) Mark legacy profiles deprecated in setup and launch output
- [#211](https://github.com/jpezzulli/sglang-rtxpro6000/pull/211) Update the release version, documentation, and results

</details>

[Compare 3.1.7 with the tested 3.2 image source](https://github.com/jpezzulli/sglang-rtxpro6000/compare/pennyroyal-v3.1.7...f51946489275906880cb8dde2ba3587073f18f24)
