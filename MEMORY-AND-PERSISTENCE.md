<a id="memory-recovery-and-automatic-capacity-calculation"></a>

# Memory and persistence on Flash-Next

A long conversation uses several pools of memory. The **context limit** controls
how long one request can be. The **GPU key/value (KV) pool** holds tokens shared
across requests. **HiCache** keeps reusable conversation state in system RAM,
and **NIXL FILE** can save it to disk across restarts.

Two other kinds of data live outside those pools. The PLE embedding table holds
model weights. The startup caches save work when loading those weights. Turning
off NIXL leaves the embedding table, startup caches and RAM tier in place.

## Planning a single-GPU installation

These are the defaults for `next`, the Flash-Next ModelOpt NVFP4 recipe with
native NEXTN and FR-Spec, in Penny Royal 3.2.2.

| Resource | Default | What to plan for |
|---|---|---|
| Context | 524,288 tokens per request | The prompt, tool history and generated output share this limit. |
| GPU KV pool | Automatic | Check `max_total_num_tokens` after startup. The pool must serve all active requests. |
| Request and recurrent state capacity | 4 requests, 24 device Mamba slots | More slots reserve memory that could otherwise hold KV. |
| HiCache | 32 GB of host RAM | `PENNY_HICACHE_SIZE_GB` uses decimal GB. This budget covers cached KV, sparse index keys and recurrent state. |
| RAM-backed PLE | 47.68 GiB for the tested FP8 table | Allow this **in addition** to HiCache, or use the [NVMe option](NVME-PLE.md). |
| Startup files | Under `$CACHE_BASE/sglang` or `/cache/sglang` in Docker | The tested model used 3.88 GiB for packed scales and 16 MiB for a bulk loading plan, plus separate compiler caches. |
| Conversation storage | NIXL on | Use a writable local filesystem. [Disk cleanup](#disk-cleanup) depends on the selected recipe. |

On the tested checkpoint, 32 decimal GB of HiCache and the FP8 PLE table
together account for about **77.5 GiB of host RAM**. Leave additional room for
loading weights, server processes, media handling and the operating system.
The RAM check that selects buffered expert reads is separate from this budget.
When available memory is low the loader can use direct reads.

## Flash-Next GPU allocation

Penny sizes the GPU pool after loading the model. On one GPU, FR-Spec uses
losslessly [packed expert scales](https://arxiv.org/abs/2612.19178). The kernel reconstructs the original FP8
scale bytes during inference. Penny releases the packing scratch space before
sizing KV. Selecting the model’s default scales leaves less space for KV.

| Recipe | Static GPU memory fraction | Expert scales |
|---|---:|---|
| `next`, one GPU | 0.97 | Packed by default |
| `next`, two GPUs | 0.94 | Model’s default scales |
| `next-plain`, one or two GPUs | 0.981 | Model’s default scales with CUTLASS |

The static fraction covers model and cache allocations together.
`MAX_TOTAL_TOKENS` can cap the shared pool. Increasing it cannot extend
the context limit or guarantee that several maximum-length requests will fit
together.

The [matched December 8 comparison](RESULTS.md#packed-expert-scales) kept
six request slots and 36 Mamba slots throughout. The pool held 1,134,720
tokens with default scales, 1,336,128 with packed scales and 1,134,720 after
switching back. Packing made room for **201,408 more tokens (+17.75%)**.

### What fit in 3.2.2

| One 96 GB RTX PRO 6000, packed scales | Request / Mamba slots | HiCache | Shared GPU KV tokens |
|---|---:|---:|---:|
| [December 11 native run](RESULTS.md#penny-royal-322), adaptive width | 6 / 36 | 37 GB | 1,335,936 |
| [Local and hosted images](release-3.2.2.json), tiered width with NIXL off | 4 / 24 | 32 GB | 1,386,880 cold, 1,386,752 warm |

These are measured allocations. The launches used different settings. To
adjust concurrency, see the [six-request example](RUN.md#optional-six-request-flash-next-profile)
and check the pool and request limit your own server reports.

Flash-Next also needs recurrent state. The `none` setting for GDN MTP cache
mode skips intermediate speculative state snapshots. After verification,
Penny replays accepted steps to recover the state and keeps the corresponding
PLE data. The memory estimate still includes convolution rollback windows.
[Backend details](BACKENDS.md#attention-and-speculative-verification)

## HiCache and NIXL

A matching prefix lets Penny skip work it has already done. GPU memory serves
active requests. HiCache keeps reusable prefixes in host RAM using page-first
layout, kernel transfers and write-through. With NIXL enabled the POSIX FILE
backend also stores prefix state on local disk using `io_uring` and direct I/O.

A Flash-Next restore needs more than attention KV. It also needs the native
prediction head’s KV, compressed sparse-attention index keys, recurrent state
and matching PLE history. If a required part is missing, Penny can reuse a
shorter complete prefix and recompute the rest. Keep the conversation in
your client and send the history with the next turn. The disk cache is
disposable and cannot reconstruct a chat transcript for you.

### Three independent uses of disk

| Data | Location | When it helps |
|---|---|---|
| Conversation state | `NIXL_STORAGE_BASE`, or `/nixl` in Docker | A later request has the same prefix, including after a restart. |
| Expert placement plan and packed scales | `bulk_plan/` and `packed_scales/` under the [startup cache root](CONFIGURATION.md#startup-caching) | The next single-GPU FR-Spec launch can reuse verified model-loading work. |
| Optional NVMe PLE table | Prepared snapshot selected by `PENNY_PLE_NVME_MODEL` | Streams embedding rows from SSD instead of keeping the full table pinned in RAM. |

A warm model start can still have a cold conversation cache. In particular,
`NIXL=off` keeps the GPU and HiCache tiers active but removes disk-backed
conversation reuse. For mounted Docker startup files, pair that setting with
`--no-nixl` in `run.sh`. [Container instructions](docker/pennyroyal/README.md#optional-disk-caching)

## Representation namespaces

At startup the launcher prints `NIXL FILE namespace`. This is the directory
Penny will look in for compatible prefix data. The [namespace helper](scripts/pennyroyal/derive_namespace.py)
adds a 12-character hash suffix and checks the full identity in
`namespace-identity.json`. A conflicting manifest stops startup.

If a restart unexpectedly starts cold, compare the printed directory with the
previous one. These changes can select a new directory.

- Moving or changing the checkpoint, changing the checkout path, switching
  Git revisions or editing tracked files. Even a documentation-only commit
  changes the source identity.
- Changing GPU count, request or Mamba slots, context, page layout, precision,
  PLE placement or the NVMe overlay.
- Changing the chat template, media backend or device, FR-Spec token map,
  width policy or GDN prefill accumulation mode.

The [FR-Spec launcher](configs/pennyroyal/serve-flash-next-frspec.sh) and
[Python startup helper](scripts/pennyroyal/frspec_launch.py) supply the full
set of fields, including the effective online FP8 mode and PyTorch version.
Changing only `MAX_TOTAL_TOKENS` affects available capacity and leaves the
stored page format alone. Within a namespace, changing `SERVED_MODEL_NAME`
can also cause a miss. Slashes in the name become hyphens, so `team/model` and
`team-model` use the same key. [Model identity](CONFIGURATION.md#models-paths-and-identity)

### Disk cleanup

Two limits can trigger cleanup. The supplied [FR-Spec configuration](configs/pennyroyal/nixl-posix-frspec.toml)
starts cleanup at **85%** filesystem use and targets **80%**. The
[plain NEXTN example](configs/pennyroyal/nixl-posix.toml) uses **54.6% / 53%**,
chosen for a different volume. Other files on the same filesystem count
toward these thresholds.

You can also set `SGLANG_HICACHE_NIXL_MAX_CACHE_GB` to a soft budget in **GiB**
for the active namespace. At `200`, cleanup aims for 180 GiB after usage
exceeds 200 GiB. Writes can temporarily exceed the budget. Zero disables
the byte limit and leaves filesystem thresholds active. Neither mechanism
cleans up inactive namespaces. Before retiring one, check which directory
each running server uses. [Disk budget settings](RUN.md#limit-nixl-disk-use)

## Restart evidence

The [December 11 native checks](RESULTS.md#penny-royal-322) used two different
prompts. Cold retrieval found all three keys in **489,921 tokens**. A separate
fresh-process test restored **31,936 of 31,940 tokens** plus Mamba state from
NIXL and returned all three keys. The local and hosted images both reused
startup files with NIXL off.

To check a restore, restart with the same namespace and resend the same
serialized prefix. In the request timing log, `cached_storage_len` counts
tokens actually reused from disk. `storage_loaded_len` can include data
fetched but never used. The total cached-token count alone can also include
GPU and host hits. [Request counters](python/sglang/srt/managers/schedule_batch.py)

For field reports and limits, see [two-GPU results](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)
and [known limitations](LIMITATIONS.md#hicachenixl).

## Earlier measurements and implementation history

The [3.2.2 archive](https://github.com/jpezzulli/sglang-rtxpro6000/blob/pennyroyal-v3.2.2/MEMORY-AND-PERSISTENCE.md)
preserves the original allocation tables, commit references and test conditions.

The local FILE backend gives overlapping path registrations distinct device
IDs and splits large transfers to fit the staging buffer. The corresponding
upstream submissions [#36520](https://github.com/sgl-project/sglang/pull/36520)
and [#36524](https://github.com/sgl-project/sglang/pull/36524) closed without
merging.

### v2.3 FR-Spec allocation and cache identity

The early FR-Spec configuration held 824,384 KV tokens with a 65,536-row BF16
draft head. Its tests included two dependent turns on a restored 490K
conversation. The token-map content hash separates FR-Spec cache identities.

### v2.5.0 Flash-Next precision and PLE placement

The [online FP8 checks](FP8.md) and [NVMe PLE tests](NVME-PLE.md) used the
older 824,384-token pool. A separate explicit 1,000,000-token run kept the
same 524,288-token request limit. In one v2.5.0 online FP8 restart, Penny
restored 489,984 KV tokens and two Mamba states and recomputed five tokens.

### Earlier RecoverSSM measurements

Removing the 1.05 GiB of intermediate speculative state increased the measured
pool from 745,600 to 824,384 tokens at 24 Mamba slots. The earlier estimator
and static fraction differ from the current recipe.

### Qwen3.8-27B/DFlash2 GPU allocation

Penny Royal deprecated 27B and both DFlash2 profiles in 3.2. The historical
27B setup used 96 GB of host memory for target KV and Mamba state plus
24.83 GB for draft cache. [Legacy profiles](CONFIGURATION.md#legacy-profiles)
