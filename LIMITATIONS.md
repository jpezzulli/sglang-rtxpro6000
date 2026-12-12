# Limitations

## Evidence scope

Penny Royal 3.2.2 supports **Qwen3.8 Flash-Next ModelOpt NVFP4** on RTX PRO
6000 Blackwell with the model’s native NEXTN prediction head. Use the
checkpoint files in their original shard layout. User-repacked checkpoints
are outside the supported configuration.

| Configuration | What we checked |
|---|---|
| One GPU, FR-Spec (`next`) | The [December 11 native run](RESULTS.md#penny-royal-322) covered generation, prefill, retrieval, NIXL restore, dependent tool calls and vision on one 96 GB card. The [local and hosted images](release-3.2.2.json) passed cold and warm starts, generation and dependent tools with NIXL off. |
| One GPU, full draft vocabulary (`next-plain`) | A maintained alternative. The 3.2.2 measurements above used FR-Spec. |
| Two GPUs (TP2) | 3.2.2 launch and configuration checks ran on CPU. [Community GPU results](COMMUNITY-RESULTS.md#flash-next-on-two-gpus) cover the earlier test image and the 3.2.1 release. |
| 27B and DFlash2 | Deprecated since 3.2. Older launchers and measurements remain available for [legacy setups](CONFIGURATION.md#legacy-profiles). |

## Memory and startup

- **The 524,288-token limit applies to one request.** All active requests
  share the GPU pool. More concurrent requests, extra recurrent state slots
  and image preprocessing on the model GPU can reduce the space available
  for long prompts. Check the capacity reported at startup.
- **Budget for the model as well as the cache.** The tested FP8 embedding
  table alone occupies 47.68 GiB of host RAM. The default 32 GB HiCache
  budget is additional. Leave room for loading and the rest of the system.
  [Sizing examples](MEMORY-AND-PERSISTENCE.md#planning-a-single-gpu-installation)
- **Packed expert scales require one GPU.** Two-GPU FR-Spec uses the model’s
  default scales. The packed backend cannot use CPU weight offload, CUDA IPC
  weight caching or live weight updates.
  [Backend choices](CONFIGURATION.md#flash-next-fr-spec-settings)
- **A first launch does extra work.** Kernel compilation, graph capture and
  packing the expert scales can delay the first reply. New input shapes
  may still trigger compilation later. Keep your [startup cache](CONFIGURATION.md#startup-caching)
  writable across restarts.
- **NVMe PLE** requires the matching reader and an immutable local snapshot.
  Invalid snapshots stop startup. If PLE and NIXL share a drive, they compete
  for I/O. The 3.2.2 startup checks used RAM-backed PLE.
  [SSD setup and earlier measurements](NVME-PLE.md)

## HiCache/NIXL

The client still needs to send conversation history. Penny can skip processing
the matching prefix while its complete state is available. A cache miss,
eviction, incomplete state or changed [namespace](MEMORY-AND-PERSISTENCE.md#representation-namespaces)
can require recomputation. Keep an independent copy of any conversation you
need to retain.

The 3.2.2 **489,921-token retrieval** and **31,936-token disk restore** were
separate checks. The first started cold. The second restored a 31,940-token
prompt except for four tokens, with its Mamba state, after a process restart.
The Docker restart checks exercised the model’s startup files with NIXL off.

[Issue #217](https://github.com/jpezzulli/sglang-rtxpro6000/issues/217)
tracks a TP2 report of short or missing disk writes when the host Mamba
pool filled on 3.1.7 and 3.2.0. On the same host, a
[3.2.1 follow-up](https://github.com/jpezzulli/sglang-rtxpro6000/issues/217#issuecomment-7590338593)
restored 24,064 tokens after a full-pool write. That successful run leaves
the cause of the earlier failures open. To check your own workload, compare
`cached_storage_len` with the prefix you expected to reuse after restart.

Filesystem watermarks include other data on the drive. The optional NIXL
byte budget applies to the active namespace and can be exceeded between
cleanup passes. [Disk cleanup](MEMORY-AND-PERSISTENCE.md#disk-cleanup)

## Reasoning, tools, and vision

The [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
measures the named checkpoint, settings and prompts. It does not establish
how much quality changes relative to the original higher-precision model or
unmodified upstream SGLang. Lossless reconstruction of expert scale bytes
answers a narrower question about how Penny stores the loaded model.

In the [December 8 suite](RESULTS.md#penny-royal-321), one concurrent answer
proposed a SQL update without restricting which rows it would change. The
report also covers tool-scoring exceptions and missing streamed token IDs.
The December 11 release used focused checks.
For your own tools, inspect the selected function and its arguments as well
as the final answer. A parseable call can still request the wrong operation.

### Reports under investigation

- [#84](https://github.com/jpezzulli/sglang-rtxpro6000/issues/84) reports
  different next-token log probabilities on repeated long prompts in older
  versions. The 3.2 replay did not isolate the cause.
- [#213](https://github.com/jpezzulli/sglang-rtxpro6000/issues/213) tracks
  a literal `</parameter>` inside a string argument.
  [#241](https://github.com/jpezzulli/sglang-rtxpro6000/issues/241) tracks
  argument types defined through local JSON Schema `$ref` references.
  Both are parser investigations prompted by outside reports. Neither
  establishes an end-to-end failure on Penny Royal 3.2.2.

### 3.1.4 compatibility scope

Custom-tool grammar descriptions guide the model’s input to a tool. Penny
does not enforce those descriptions through constrained decoding. The
[Responses API checks](RELEASE_NOTES_3.1.4.md) did not qualify native tool
search, complete subagent workflows, asynchronous Guardian or remote
compaction.

## Performance interpretation

Use the native **mean** to compare sustained generation. A sampled peak is
the highest eligible reporting interval. At four or six requests the rate is
the aggregate across the full batch. Client time to first token, cold prefill,
restored tokens and time spent running tools measure different parts of a
request. [Measurement method](RESULTS.md#how-we-measure-current-penny-performance)

Speculative decoding depends on how many proposals the target accepts. The
language, task, prompt history and sampling settings all affect that rate.
Compare the [same workload](RESULTS.md#packed-expert-scales) before attributing
a change to a particular optimization.

## Reproducibility

The [native build](BUILD.md) and [prebuilt image](docker/pennyroyal/README.md)
need a compatible driver and separately downloaded model files. The 3.2.2
package checks compared installed versions with the qualified host.
For a repeatable setup, record your checkpoint revision, launch settings,
GPU configuration and the source commit or image digest.

## Earlier release evidence

The [archived limitations page](https://github.com/jpezzulli/sglang-rtxpro6000/blob/pennyroyal-v3.2.2/LIMITATIONS.md)
retains the full test conditions and exceptions for earlier releases.

### v2.5.0 scope

#### Online FP8

The [original measurements](FP8.md) used an older KV pool and short test
windows. They do not predict current GPU headroom or output quality.

#### NVMe PLE

[Earlier SSD measurements](NVME-PLE.md) covered a local drive and one GPU.
The RAM and SSD runs had different cache and compilation histories.

#### Startup and media controls

The v2.5.0 image tests used an 824,384-token pool. The separate million-token
test used CPU media preprocessing. [Historical results](RESULTS.md#explicit-1000000-token-capacity-option)

### v2.4.1 scope

The focused PLE kernel result did not establish an end-to-end decode gain.

### v2.4.0 scope

The prefill comparison used server timing on one cold prompt per length.
Earlier client timings include other work. That release did not compare
general model quality or sampled output parity.

### v2.3.1 maintenance scope

The maintenance regressions reproduced a GDN rounding defect on GPU. The
original live failure was not reproduced. [Changes](CHANGES.md#v231--gdn-rounding-maintenance)

### v2.3 validation scope

The [original FR-Spec report](https://github.com/jpezzulli/pennyroyal-validation/blob/main/results/qwen38-flash-next-frspec-20260905.md)
covers the early single-GPU comparison and its scoring and collection limits.
The experiment did not measure bit-for-bit sampled-output parity.

### Early Flash-Next integration

The original sparse-prefill correction covered unit-scale FP8 cache data.
The broader calibrated-scale proposal in
[upstream #36644](https://github.com/sgl-project/sglang/pull/36644) closed
without merging. [Backend guide](BACKENDS.md)
