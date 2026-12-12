# Flash-Next backends on RTX PRO 6000

Penny Royal 3.2 serves Qwen3.8 Flash-Next NVFP4 with its native NEXTN prediction head. The target and the prediction head use different expert weights and kernels. The table shows what each launch selects on SM120.

## Qwen3.8 Flash-Next

| Recipe | Target MoE | Native NEXTN MoE | Proposal vocabulary |
|---|---|---|---|
| `next`, one GPU (default) | FlashInfer SM12x NVFP4 with packed FP8 expert scales | FlashInfer CUTLASS, BF16 routed experts | 65,536 FR-Spec IDs |
| `next-plain`, one GPU | FlashInfer CUTLASS | FlashInfer CUTLASS, BF16 routed experts | Full vocabulary |
| `next`, two GPUs | FlashInfer SM12x NVFP4 with the model’s default scales and four wider verification paths | FlashInfer CUTLASS | 65,536 FR-Spec IDs |
| `next-plain`, two GPUs | FlashInfer CUTLASS | FlashInfer CUTLASS | Full vocabulary |

On one GPU, FR-Spec selects `flashinfer_sm12x_nvfp4_penny`. Its kernels
reconstruct the original FP8 scale bytes as they use them. The loader frees
its packing buffer before Penny sizes the GPU KV pool. For the model’s
default scales, set `PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4`.

On two GPUs, FR-Spec uses the model’s default scales and a 0.94 static memory
fraction. You can also select CUTLASS. [Community members](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)
tested `3.2.0-tp2-test` and 3.2.1 on two GPUs. For 3.2.2 we checked the
two-GPU launch settings on CPU and tested serving on one GPU.
[Launch selection](configs/pennyroyal/qfn-execution.sh) · [Results](RESULTS.md#penny-royal-322) · [Discussion #215](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/215)

## Attention and speculative verification

| Phase | Backend and work |
|---|---|
| Qwen sparse attention (QSA) prefill | Triton sparse grouped-query attention. Chunked prefill uses the packed path when a prefix is present. |
| QSA decode and verification | Triton gathers the selected KV rows. FlashInfer paged XQA attends to those rows on SM120, including target verification and native draft extension on the paged path. |
| QSA index scoring | TileLang scores compressed BF16 index keys. During uniform four-token target verification on TP1, four index heads can share a key tile across rows. Each row retains its own visibility mask and top-k selection. Decode, eight-token verification, and ragged batches use per-row scoring. |
| QSA index selection | The measured checkpoint selects 512 compressed blocks using SGLang’s JIT top-k. Native draft decode reuses target-aligned indices. |
| Gated DeltaNet (GDN) prefill and decode | FlashInfer handles both phases with BF16 recurrent state. The SM12x prefill kernel uses FP16 matrix operations with FP32 carry. |
| GDN verification and recovery | With intermediate SSM storage disabled, FlashInfer WY computes verification outputs. A separate FlashInfer replay writes recurrent state for the accepted steps. Full/tree state-writing verification uses Triton on SM120. |
| Vocabulary and sampling | FR-Spec selects rows of the output head, including their scales when using FP8. It maps draft IDs back to target IDs before verification. The target uses its full vocabulary. Native NEXTN accepts `min_p` sampling. |

[QSA attention](python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py) · [QSA index scoring](python/sglang/srt/layers/attention/qsa/qsa_indexer.py) · [GDN dispatch](python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py) · [Accepted-state recovery](python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py)

## Precision and weight loading

Single-GPU FR-Spec groups adjacent expert weights into large reads and
transfers each group to the GPU together. The loader reads the remaining
tensors by name on the CPU. It skips shards that the bulk plan covered in
full. When host RAM permits, the reads use the filesystem page cache.
Otherwise the loader requests direct I/O where the filesystem supports it.

If the loader declines a plan before writing weights, it logs the reason
and uses ordinary placement. A failed transfer after placement begins stops
startup because the destination may contain only part of the weights.

With RAM-backed PLE, the loader reads the embedding table in parallel with
the target weights and pins the memory once the rows are in place. It
rereads the table on every start. The [two startup caches](CONFIGURATION.md#startup-caching)
save the bulk plan and the packed scales. [Weight loader](python/sglang/srt/model_loader/loader.py)

Ordinary target loading uses FastSafetensors 0.5.0 with host staging and
a buffered CPU reader for RAM-backed PLE shards. The native NEXTN head
uses FastSafetensors too. It checks shard headers first and reads only the
shards containing draft weights, **3 of 206** on our checkpoint. The build
pairs FlashInfer 0.7.5.post1 with CuTe DSL 4.8.0. [Build guide](BUILD.md)

[Online FP8](FP8.md) converts eligible dense projections, HyperConnection
mix weights and the output head at load time. Expert scale packing is a
separate choice. Both single-GPU recipes enable wider verification kernels.
On two GPUs only FR-Spec enables them by default. Eligible batches of 17–64
rows can use the wider projection, output-head and Triton HC MIX2 kernels.
The two-GPU MIX2 path also requires the standard two-rank layout and
non-deterministic execution.

The December 3 run enabled programmatic dependent launch
(`SGLANG_TRITON_PDL=1`) and adaptive target autotuning
(`SGLANG_ADAPTIVE_TARGET_AUTOTUNE=1`). Both default off.
[Launch controls](BUILD.md#operator-tuning)

## Qualified configuration matrix

These single-GPU FR-Spec runs used different settings.
[December 11 results](RESULTS.md#penny-royal-322) · [December 3 results](RESULTS.md#penny-royal-32-december-3-2026)

| Setting | Public default in 3.2.2 | December 11, 3.2.2 | December 3, 3.2.0 |
|---|---|---|---|
| Expert scales | Packed | Packed | Model’s default scales |
| Width policy | Tiered, eight at one request and four at two or more | Adaptive | Adaptive |
| Request capacity / Mamba slots | 4 / 24 | 6 / 36 | 6 / 36 |
| Reasoning effort | Medium | Xhigh | Xhigh |
| Context per request | 524,288 tokens | 524,288 tokens | 524,288 tokens |
| Shared GPU KV capacity | Sized at startup | 1,335,936 tokens | 1,134,720 tokens |
| Host cache | 32 decimal GB | 37 decimal GB | 32 decimal GB |
| PLE table placement | RAM | RAM | RAM |

Target and native draft KV use FP8 E4M3 with 64-token pages. QSA keeps one compressed BF16 index row per four tokens. HiCache transfers packed KV and saves Mamba checkpoints with their PLE state and the corresponding QSA keys. The optional NIXL POSIX FILE tier persists that state on disk. The PLE embedding table can separately move to NVMe. [Memory and persistence](MEMORY-AND-PERSISTENCE.md) · [NVMe PLE](NVME-PLE.md)

### How the SM120 gates were handled

The launcher selects FlashInfer for GDN prefill and decode. SGLang dispatches the output-only verification and accepted-state replay separately, preserving the state-writing fallback. QSA uses FlashInfer’s XQA dispatch on SM120. The TRTLLM-Gen QSA cubin examined in the original bring-up targets SM100. [Source lineage](PROVENANCE.md) · [FlashInfer issue 3628](https://github.com/flashinfer-ai/flashinfer/issues/3628) · [TensorRT-LLM issue 11799](https://github.com/NVIDIA/TensorRT-LLM/issues/11799)

Earlier backend matrices remain available with the releases that used them. [3.1.7 backend reference](https://github.com/jpezzulli/sglang-rtxpro6000/blob/pennyroyal-v3.1.7/BACKENDS.md)
