# Flash-Next backends on RTX PRO 6000

Penny Royal 3.2 serves Qwen3.8 Flash-Next NVFP4 with its native NEXTN prediction head. The target and the prediction head use different expert weights and kernels. The table shows what each launch selects on SM120.

## Qwen3.8 Flash-Next

| Recipe | Target MoE | Native NEXTN MoE | Proposal vocabulary |
|---|---|---|---|
| `next`, one GPU (default) | FlashInfer SM12x NVFP4 with packed FP8 expert scales | FlashInfer CUTLASS, BF16 routed experts | 65,536 FR-Spec IDs |
| `next-plain`, one GPU | FlashInfer CUTLASS | FlashInfer CUTLASS, BF16 routed experts | Full vocabulary |
| `next`, two GPUs | FlashInfer SM12x NVFP4 with the model’s default scales and four wider verification paths | FlashInfer CUTLASS | 65,536 FR-Spec IDs |
| `next-plain`, two GPUs | FlashInfer CUTLASS | FlashInfer CUTLASS | Full vocabulary |

On TP1 FR-Spec, the default `flashinfer_sm12x_nvfp4_penny` uses lossless packed expert scales, and validated scales are reused across boots from the `packed_scales` directory under the runtime cache root ([startup caching](CONFIGURATION.md#startup-caching)). Set `PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4` to select the model’s default FP8 scales. The target reconstructs the original FP8 scale bytes, and the startup scratch is freed before the GPU KV pool is sized. On TP2, FR-Spec uses those default scales with a 0.94 static GPU memory fraction and accepts an explicit CUTLASS override. The TP2 GPU reports use the 3.2.0 test image. 3.2.2 carries TP2 CPU launch checks and TP1 serving evidence. [Launch selection](configs/pennyroyal/qfn-execution.sh) · [Results](RESULTS.md#penny-royal-322) · [Community reports](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/215)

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

The target uses FastSafetensors 0.5.0 for faster weight loading. Shards containing RAM-backed PLE n-gram rows use the buffered CPU reader. The remaining shards use FastSafetensors with host staging on the qualified system. The native NEXTN head shares this checkpoint. Its loader examines the safetensors headers for MTP weight names before reading any weight payloads. On the measured RAM-backed checkpoint, only 3 of 206 shards contained weights the head needed. The build pairs FlashInfer 0.7.5.post1 with CuTe DSL 4.8.0. [Build guide](BUILD.md) · [Weight loader](python/sglang/srt/model_loader/loader.py)

Eligible dense projections, HyperConnection mix weights and the output head use row-wise weight-only FP8 on SM120. For eligible verification batches with 17–64 rows, the single-GPU and two-GPU FR-Spec launches enable wide W8A16 projection and output-head kernels and Triton HC MIX2. Smaller batches retain the low-row paths. The qualified run also enabled PDL and adaptive target autotuning. Both switches default off. [Online FP8](FP8.md) · [Launch controls](BUILD.md#operator-tuning)

## Qualified configuration matrix

| Setting | Public default | December 3 TP1 qualification |
|---|---|---|
| Width policy | Tiered, eight draft tokens at one active request and four at two or more | Adaptive |
| Request capacity / Mamba slots | 4 / 24 | 6 / 36 |
| Reasoning effort | Medium | Xhigh |
| Context per request | 524,288 tokens | 524,288 tokens |
| Shared GPU KV capacity | Sized at startup | 1,134,720 tokens |
| Host cache | 32 decimal GB | 32 decimal GB |
| PLE table placement | RAM | RAM |

Target and native draft KV use FP8 E4M3 with 64-token pages. QSA keeps one compressed BF16 index row per four tokens. HiCache transfers packed KV and saves Mamba checkpoints with their PLE state and the corresponding QSA keys. The optional NIXL POSIX FILE tier persists that state on disk. The PLE embedding table can separately move to NVMe. [Memory and persistence](MEMORY-AND-PERSISTENCE.md) · [NVMe PLE](NVME-PLE.md)

### How the SM120 gates were handled

The launcher selects FlashInfer for GDN prefill and decode. SGLang dispatches the output-only verification and accepted-state replay separately, preserving the state-writing fallback. QSA uses FlashInfer’s XQA dispatch on SM120. The TRTLLM-Gen QSA cubin examined in the original bring-up targets SM100. [Source lineage](PROVENANCE.md) · [FlashInfer issue 3628](https://github.com/flashinfer-ai/flashinfer/issues/3628) · [TensorRT-LLM issue 11799](https://github.com/NVIDIA/TensorRT-LLM/issues/11799)

Earlier backend matrices remain available with the releases that used them. [3.1.7 backend reference](https://github.com/jpezzulli/sglang-rtxpro6000/blob/pennyroyal-v3.1.7/BACKENDS.md)
