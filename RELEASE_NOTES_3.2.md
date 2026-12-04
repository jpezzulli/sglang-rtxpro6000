# Penny Royal 3.2

Penny Royal 3.2 supports **Qwen3.8 Flash-Next NVFP4 with its native NEXTN head**. The default recipe uses FR-Spec, sizes the shared GPU cache at startup, and serves up to 524,288 tokens per request. The 27B model and all DFlash2 recipes are now deprecated. Existing configurations keep their saved profile choices.

## Faster decode with six active requests

Six requests drafting four tokens each give Flash-Next 24 token positions to verify at once. That exceeded the old fast kernels’ 16-row limit. The wider kernels handle all 24 rows in the dense projections, HyperConnection mix, and output head.

On one RTX PRO 6000, our warm 128K comparison averaged **526.31 aggregate tok/s** on the earlier 3.2 build and **722.10 tok/s** on the wide-verify build, a **37.2% increase**. With grouped sparse-attention scoring added, the same workload averaged **743.47 tok/s**. The separate December 3 release qualification averaged **676.31 tok/s** at six requests on short prompts. [Measurements and run settings](RESULTS.md#warm-128k-decode-with-six-requests)

Thanks to **Jim Smith** for pointing us to **Lesilva’s work**. Penny used Lesilva’s kernels for wider verification and grouped sparse-attention scoring. [Lesilva’s repository](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv) · [Penny’s integration](PROVENANCE.md#wide-verification-and-grouped-qsa)

## Other changes

- **Faster weight loading** with FastSafetensors. On one GPU, the default FR-Spec recipe also uses FlashInfer SM12x NVFP4 for the target model’s experts. The native NEXTN head uses CUTLASS for its BF16 experts. [Backend guide](BACKENDS.md)
- **Native NEXTN supports `min_p` sampling.** Thanks to aiueo52 for the original implementation. [PR #47](https://github.com/jpezzulli/sglang-rtxpro6000/pull/47)
- **Conversation caching.** Each request reports how much history it reused from GPU, host RAM, and disk. If a disk write stops partway through a prefix, HiCache records how far it got and can write the rest later. Waiting requests get another chance to run when a host backup finishes. [Memory and persistence](MEMORY-AND-PERSISTENCE.md)
- **Deployment settings.** Set `SERVED_MODEL_NAME` to choose the name API clients see, as requested by partizanna. WSL2 users can explicitly disable CUDA expandable segments on a single GPU using the override reported by lordfist. [Model identity](CONFIGURATION.md#models-paths-and-identity) · [WSL2 report](https://github.com/jpezzulli/sglang-rtxpro6000/issues/177)
- **Container metrics.** Prometheus workers now share their metrics directory on the container’s shared-memory mount. Thanks to Ray Chang (@CJRChang). [PR #181](https://github.com/jpezzulli/sglang-rtxpro6000/pull/181)
- **API compatibility.** This release removes the direct tensor-update endpoint, `/update_weights_from_tensor`. The disk, distributed, and IPC weight-update routes remain available.

## Updating

When updating the container, use the launch files that match your image. For a native 3.1.7 installation, follow the dependency upgrade instructions before restarting. The public defaults remain tiered speculation and medium reasoning. [Container guide](docker/pennyroyal/README.md) · [Native upgrade](BUILD.md#update-an-existing-install) · [Verified image digest](release-3.2.json)

The release was tested on one RTX PRO 6000. If you run two cards, we’d welcome a report covering startup, CUDA graph capture, and a served request. [TP2 field reports](https://github.com/jpezzulli/sglang-rtxpro6000/issues/161)
