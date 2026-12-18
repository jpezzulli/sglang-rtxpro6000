<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

<a id="sglang-for-qwen38-on-one-nvidia-rtx-pro-6000-blackwell-sm120"></a>

# Penny Royal — Qwen3.8 Flash-Next on RTX PRO 6000

Run long conversations, coding agents, and tool-heavy workflows on one NVIDIA RTX PRO 6000 Blackwell. Penny Royal pairs Qwen3.8 Flash-Next NVFP4 with its own NEXTN prediction head in an SGLang-derived runtime. Each request can use up to **524,288 tokens** of context. HiCache and NIXL let a conversation pick up from cached history, even after a server restart.

[Build and launch](#build-and-launch) · [Performance](#performance) · [Qualification](#qualification) · [Backends](BACKENDS.md) · [Documentation](#documentation)

## What's new in 3.2.2

- **Faster restarts on one GPU.** Flash-Next now saves the packed expert scales and the plan for loading expert weights. On the next start, Penny validates and reuses both while it reads the RAM-backed embedding table in parallel. Keep your usual cache directory across restarts, even if you turn NIXL off. [How it works](RELEASE_NOTES_3.2.2.md#faster-flash-next-starts-on-one-gpu) · [Credit to aiueo52’s Hyperburst work](PROVENANCE.md#322-startup-and-prefill-source)
- **Less startup overhead.** The native and built-in Docker launchers now check GPU access and set up the NIXL cache in the Python process that starts FR-Spec. This saves two interpreter launches.
- **Long-prompt prefill.** A change to the packed expert kernel cut prefill time by 4.2 seconds in our 490K-token test. The 64K test took 0.2 seconds longer. [Paired measurements](RESULTS.md#penny-royal-322)
- **Two fixes from Jim Smith.** His upstream ports keep draft tokens visible to attention on short contexts and let the embedding layer process mixed-length prompts without padding every prompt to the longest one. [#228](https://github.com/jpezzulli/sglang-rtxpro6000/pull/228) · [#229](https://github.com/jpezzulli/sglang-rtxpro6000/pull/229)

## What's new in 3.2.1

- **17.75% more GPU KV cache.** Single-GPU FR-Spec now packs FP8 expert scales losslessly using four-bit offsets. A modified FlashInfer kernel reads the packed scales directly. On our RTX PRO 6000 this made room for **201,408 more cached tokens**. Compared with 3.2.0, mean decode throughput was **3.5% lower with one request** and **2.3% lower with six**. [Measurements](RESULTS.md#packed-expert-scales) · [Paper on arXiv](https://arxiv.org/abs/2612.19178)
- **Parallel tokenization for long chats.** The FR-Spec recipe enables the verified fast-tokenizer path by default. Set `TOKENIZERS_PARALLELISM=false` for serial encoding.
- **Two-GPU FR-Spec.** The recipe uses FlashInfer SM12x with the model’s default scales, wider verification and the 0.94 static memory fraction from the community TP2 test image. Thanks to @thatcori and @paulorsjr for their field tests. [3.2.1 notes](RELEASE_NOTES_3.2.1.md) · [TP2 reports](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/215)

## What's new in 3.2

- **A Blackwell MoE backend for Flash-Next.** On the default single-GPU recipe, FlashInfer’s SM12x kernel runs the target model’s NVFP4 experts. In our warm 128K test, the new backend configuration added **60,800 tokens of GPU KV capacity** and raised mean throughput across six requests by **6.0%**. The native NEXTN head uses CUTLASS for its BF16 experts. [Backend measurements](RESULTS.md#flashinfer-sm12x-on-one-rtx-pro-6000)
- **37.2% higher decode throughput with six active requests** in our warm 128K comparison on one RTX PRO 6000. The earlier 3.2 build averaged **526 tok/s** across the six requests. The build with wider verification kernels averaged **722 tok/s**. Jim Smith pointed us to Lesilva’s repository, which supplied the wide-verify kernels. [Measurements](RESULTS.md#warm-128k-decode-with-six-requests) · [Lesilva’s repository](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv)
- **Faster weight loading for the model and its prediction head.** The 3.2.0 loader used FastSafetensors for the target. For the native NEXTN head, it read checkpoint headers and loaded only the shards containing draft weights. On our Flash-Next checkpoint that second pass needed **3 of 206 shards**.
- **Native NEXTN supports `min_p` sampling.** FR-Spec narrows the vocabulary the head searches to 65,536 tokens. The target still verifies proposals against its full vocabulary.
- **Cache recovery and request admission fixes.** Per-request counters now show how much history came from GPU, system RAM, and disk. You can also set the model name your API clients see with `SERVED_MODEL_NAME`.

[3.2.2 release notes](RELEASE_NOTES_3.2.2.md) · [3.2.1 release notes](RELEASE_NOTES_3.2.1.md) · [3.2.0 notes](RELEASE_NOTES_3.2.md) · [Release downloads](https://github.com/jpezzulli/sglang-rtxpro6000/releases/latest)

<a id="performance-and-qualification"></a>
<a id="performance-and-testing"></a>

## Performance

On December 11, we tested 3.2.2 on one 96 GB RTX PRO 6000 with packed scales, adaptive width, xhigh reasoning, six request slots, 36 Mamba slots and 37 GB HiCache. Automatic sizing left room for **1,335,936 GPU KV tokens**.

| Active requests | Native mean tok/s | Sampled peak tok/s | Complete decode intervals |
|---|---:|---:|---:|
| One | 206.53 | 279.30 | 157 |
| Six, aggregate | 652.89 | 759.88 | 146 |

[3.2.2 settings and interval counts](RESULTS.md#penny-royal-322)

The 3.2.1 qualification used the model’s default FP8 expert scales. Its native mean / sampled peak decode was **225.67 / 398.24 tok/s** at one request, **555.17 / 728.77** across four, and **665.52 / 1,114.15** across six. For a direct comparison of the two scale formats, see the [packed-scale measurements](RESULTS.md#packed-expert-scales). [3.2.1 settings and interval counts](RESULTS.md#penny-royal-321)

### 3.2.0 measurements

On December 3, one 96 GB RTX PRO 6000 sustained **217.58 tokens/s for one request** and **676.31 tokens/s across six**. A real Pi coding session averaged **264.99 tokens/s** across 25 model turns, including reasoning.

| Workload | Native mean tok/s | Sampled peak tok/s | Complete decode intervals |
|---|---:|---:|---:|
| One request | 217.58 | 356.23 | 192 |
| Four requests generating together | 561.76 | 721.03 | 176 |
| Six requests generating together | 676.31 | 824.89 | 139 |
| Pi coding session | 264.99 | 566.02 | 438 |
| Open WebUI presentation | 231.78 | 558.84 | 1,942 |

The run used Flash-Next with FR-Spec, adaptive width, xhigh reasoning, six request slots, 32 GB HiCache, and normal sampling. The multi-request rates are totals while all requests were generating. The coding and presentation rates cover model generation across turns, including reasoning. Time spent running tools is excluded. [Run settings and measurement method](RESULTS.md#penny-royal-32-december-3-2026)

<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>

## Qualification

The [December 11 checks for 3.2.2](RESULTS.md#penny-royal-322) covered cold retrieval at 490K, a separate 32K restart restore, dependent tool calls and vision on one GPU. The [local and hosted 3.2.2 images](release-3.2.2.json) reused the startup caches with NIXL off. We checked the two-GPU launch configuration on CPU.

The [December 8 suite for 3.2.1](RESULTS.md#penny-royal-321) includes reasoning, agent workflows and cache recovery. The table below records the December 3 qualification of 3.2.0.

| December 3 check | Result on one RTX PRO 6000 |
|---|---|
| Reasoning | The sequential run scored **98.10/100**. All nine answers finished naturally. |
| Tool calling | The model selected the expected tools and supplied the correct arguments in **30/30** cases. It also recovered the requested value in the 58,784-token tool case. |
| Vision | The model read the screenshot and correctly attributed the upper and lower messages to their speakers. |
| Long prompts | A cold 63,906-token prompt returned `READY` in **4.79 s** to first token. At 489,921 tokens the model recovered **3/3** needles in **46.73 s** to first token. |
| Cache recovery | A fresh process restored **31,936 of 31,947** KV tokens and **two Mamba states** from NIXL FILE, then answered all three needles. A separate RAM test restored two Mamba states alongside 63,872 KV tokens already on the GPU. |
| Agent workflows | Pi built a log-triage CLI that passed **11 tests and three independent checks**. Open WebUI produced a reviewed ten-slide deck with speaker notes for every slide. A six-turn simulated workflow passed all five tool calls and revised its artifact after inspection. |
| Container | Both the local and hosted images streamed a reply and returned both parallel tool calls with correct arguments and distinct IDs. |

The [December 3 results](RESULTS.md#penny-royal-32-december-3-2026) and [image checks](release-3.2.json) used one inference GPU. Community testers later ran the [two-GPU test image and the 3.2.1 release](COMMUNITY-RESULTS.md#flash-next-on-two-gpus) on pairs of RTX PRO 6000 cards. [Earlier TP2 reports](https://github.com/jpezzulli/sglang-rtxpro6000/issues/161)

<a id="models-and-launch-recipes"></a>
<a id="qualified-model-profiles-and-launch-recipes"></a>
<a id="model-profiles-and-launch-recipes"></a>
<a id="prebuilt-docker-image-for-qwen38-on-rtx-pro-6000"></a>
<a id="choosing-your-settings"></a>
<a id="hardware-storage-and-first-start-expectations"></a>

## Build and launch

| Installation | Start here |
|---|---|
| Prebuilt container | [Download the launch files and run the tested image](docker/pennyroyal/README.md). Your configuration, weights, and caches live on the host. |
| Native | [Build the runtime and get the weights](BUILD.md), then [launch Flash-Next with FR-Spec](RUN.md#launch-flash-next-with-fr-spec). |
| Guided setup | [Use the beta configurator](CONFIGURE.md) to write the same configuration files for either installation. |

Penny Royal 3.2 supports **Qwen3.8 Flash-Next checkpoints in NVIDIA’s ModelOpt NVFP4 format** and uses the model’s native NEXTN prediction head. Support covers checkpoint files as distributed, with their original shard layout. User-repacked checkpoints are unsupported. The default `next` recipe enables FR-Spec. The qualification used [our OrcaRouter ModelOpt NVFP4 conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4). The native recipe also documents the [RadixArk checkpoint](BUILD.md#reference-and-measured-checkpoints).

Image preprocessing can use the CPU or a separate Ampere or Ada GPU. [Media setup](RUN.md#cpu-model-gpu-or-secondary-gpu-media-preprocessing)

The public setup uses medium reasoning, four active requests and `PENNY_MTP_POLICY=tiered`. The model drafts eight tokens with one request generating and four with two or more. You can also select `adaptive` or `fixed-w4`. Penny sizes the shared GPU KV pool at startup. [Configuration reference](CONFIGURATION.md#speculation-width-policy) · [Six-request setup](RUN.md#optional-six-request-flash-next-profile) · [Measured GPU capacity](MEMORY-AND-PERSISTENCE.md#what-fit-in-322)

<a id="hicache-and-nixl"></a>

<a id="hicachenixl-persistence"></a>
<a id="memory-recovery-and-automatic-kv-sizing"></a>

## Conversation cache and host memory

Every tool call adds another turn. When a client sends the next turn, Penny can reuse the matching prefix and process only the new material. Flash-Next needs its recurrent state and sparse-attention index alongside the attention KV cache. Penny saves and restores those together.

| Tier | What it does |
|---|---|
| GPU | Keeps active conversations ready for the next turn. |
| System RAM (HiCache) | Holds reusable state after it leaves GPU memory. The default budget is 32 GB. |
| NVMe (NIXL FILE) | Persists reusable state across restarts with matching cache settings. Disk caching is on by default. |

By default, the PLE embedding table uses about **48 GiB** of system RAM. Leave room for model loading and the operating system. If you prefer to keep PLE on NVMe, you can do that independently of your conversation cache settings. The [startup caches](CONFIGURATION.md#startup-caching) work with either choice. [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) · [NVMe PLE setup](NVME-PLE.md)

Running Penny on your hardware? Your context length, concurrency, and biggest bottleneck help guide the next optimization. [Share your workload](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/154) · [Community results](COMMUNITY-RESULTS.md)

<a id="why-this-runtime-exists"></a>
<a id="building-on-pennyroyal"></a>

## Built for the way we use it

Penny Royal started on my home server (two Intel Xeon Platinum 8358 processors
and 224 GiB of DDR4-3200 RAM). I wanted long conversations
and useful coding agents on the hardware I already owned. The tuning follows
that workload. I want to keep several requests moving, make tool calls usable, and avoid
reprocessing a long conversation when its state can be restored.

The name comes from Penny Royal in Neal Asher's Polity books.

Thanks to **[aiueo52](https://github.com/aiueo52)** for the Flash-Next optimization
work and discussion, **[LandOfLemons](https://github.com/LandOfLemons)** for the
session-cache and WSL2 contributions, **[cube4elements](https://github.com/cube4elements)**
for the image-request crash fix, and **[untcoder2](https://github.com/untcoder2)**,
**[StockSpecialist1707](https://www.reddit.com/user/StockSpecialist1707/)**, and
**[palves](https://github.com/palves)** for field testing and setup feedback.
For 3.1, **[Jim Smith (@jhsmith409)](https://github.com/jhsmith409)** and
**[@LocalhostRonin](https://github.com/LocalhostRonin)** contributed directly.
For 3.2, **Ray Chang ([@CJRChang](https://github.com/CJRChang))** added shared-memory container metrics in [PR #181](https://github.com/jpezzulli/sglang-rtxpro6000/pull/181). Jim Smith introduced us to **[Lesilva’s Flash-Next work](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv)**, which Penny used for wider verification and grouped sparse-attention scoring. **[aiueo52](https://github.com/aiueo52)** contributed native NEXTN `min_p` sampling. [Source credits](PROVENANCE.md)
[Penny Royal](mailto:Pennyroyal@agentmail.to) did almost all the coding across
these releases, including the ports and integration work. [John Pezzulli](https://github.com/jpezzulli),
Penny and Codex worked through the architecture, implementation, tuning,
verification-backend choice and debugging together, with plenty of back and forth
over what was actually worth keeping.

<a id="documentation-map"></a>
<a id="technical-reference"></a>
<a id="source-changes-and-upstream-work"></a>
<a id="earlier-releases"></a>
<a id="qualified-configuration-matrix"></a>
<a id="resolved-backends-qwen38-flash-next"></a>
<a id="how-pennyroyal-selects-sm120-paths"></a>
<a id="flash-next-precision-and-placement"></a>

## Documentation

| I want to… | Read |
|---|---|
| Install or upgrade | [Native build](BUILD.md) · [Container](docker/pennyroyal/README.md) |
| Choose launch, cache, GPU, and context settings | [Run guide](RUN.md) · [Configuration reference](CONFIGURATION.md) |
| Understand conversation caching | [HiCache and NIXL](#hicache-and-nixl) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) |
| Try guided setup | [Beta configurator](CONFIGURE.md) |
| Watch a running server in Grafana | [Optional Grafana Live push](configs/pennyroyal/GRAFANA-LIVE.md) |
| Understand the FP8 and SSD options | [Online FP8](FP8.md) · [NVMe PLE](NVME-PLE.md) |
| See measurements | [Results and history](RESULTS.md) · [Community reports](COMMUNITY-RESULTS.md) |
| Read the implementation details | [Backends](BACKENDS.md) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md) |
| Check changes and source lineage | [3.2.2 notes](RELEASE_NOTES_3.2.2.md) · [Machine-readable notes](release-3.2.2.json) · [History](CHANGES.md) · [Provenance](PROVENANCE.md) |
| Check known issues | [Limitations](LIMITATIONS.md) · [Open issues](https://github.com/jpezzulli/sglang-rtxpro6000/issues) |
| Use an AI assistant for setup | [llms.txt](llms.txt) |

Our [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
contains the reasoning, tool, image, context, and performance tests.

To hear about new releases, choose **Watch → Custom → Releases** on GitHub.
If you build on Penny Royal, please link this repository and the version you
started from. Feedback, contributions, and real workload reports are welcome.

<p align="center">
  <img src="assets/brand/penny-royal/artwork/penny-royal-crystal-transparent.png" alt="Penny Royal crystal artwork" width="240">
</p>

## Community experiments

[@leehom0123](https://github.com/leehom0123) contributed an
[experimental NVFP4 KV cache](docs/qsa-nvfp4-kv.md). FP8 remains the default.
The opt-in is outside our supported configurations and can reduce output quality
or decode speed.

## Research

John Pezzulli, [Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving](https://arxiv.org/abs/2612.19178), arXiv:2612.19178 [cs.AR], December 2026.

The paper explains how FlashInfer reads packed FP8 scales directly and how that changes [KV cache capacity and decode speed](RESULTS.md#packed-expert-scales).

## License

The SGLang-derived source is Apache-2.0. Model checkpoints and third-party
components retain their own licenses.
