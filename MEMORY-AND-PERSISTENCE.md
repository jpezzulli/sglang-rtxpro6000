# Memory Recovery and Automatic Capacity Calculation

In 3.2, Penny stores Flash-Next conversation state across GPU, host RAM, and optional disk. For current sizing see [Flash-Next GPU allocation](#flash-next-gpu-allocation). For what crosses each tier and how restart reuse works, see [HiCache and NIXL](#hicache-and-nixl).

## v2.3 FR-Spec allocation and cache identity

The 65,536-row BF16 draft head adds 320 MiB; startup also has a larger
temporary allocation while selecting its rows. The measured configuration
retains 824,384 target/native-MTP KV tokens, 524,288-token context, four
concurrent requests, 24 Mamba slots, CUDA graphs, and 32 GiB HiCache.

The token-map content hash is part of the NIXL namespace. Changing or removing
the map selects a separate cache representation. Tests covered new cache
writes, restart reuse, switching between FR-Spec and non-FR configurations,
concurrent restoration, and two dependent turns on a restored 490K conversation.

The FR-Spec recipe uses 85%/80% filesystem-usage thresholds for the NIXL
cleaner. Review these thresholds for your storage. The existing non-FR and
27B sample configurations are unchanged.

## v2.5.0 Flash-Next precision and PLE placement

The two v2.5.0 options affect different memory surfaces:

| Option | GPU effect | Host/storage effect | Cache identity |
|---|---|---|---|
| Online FP8 | On eligible Flash-Next SM120 launches, otherwise-BF16 transformer projections, HyperConnection mix weights and `lm_head` occupy less resident GPU memory. A measured boot left 7.52 GiB available after graphs versus 3.66 GiB in the earlier matching option-off boot. | PLE placement and HiCache are unchanged. | `online_mxfp8` is part of the NIXL namespace and records the EFFECTIVE precision (rowwise-FP8 runs carry the `rowwise_fp8` identity, never the legacy mixed-MXFP8 `true`; off stays `false`). |
| NVMe PLE | The qualified 824,384-token KV pool and CUDA graphs were retained. | The 47.68 GiB FP8 PLE table lives in a prepared immutable SSD overlay, with bounded staging buffers and reclaimable filesystem cache. | Backend and overlay-manifest identity select a separate NIXL namespace. |

The online-FP8 difference is about 3.86 GiB of post-graph available VRAM; the
7.52 GiB value is the total remaining, not the amount newly freed. Those runs
carried the 824,384-token cap the FR-Spec recipe then defaulted to; the recipe
now leaves KV sizing to the allocator unless `MAX_TOTAL_TOKENS` is supplied. A
separate `MAX_TOTAL_TOKENS=1000000` run allocated the full requested pool,
retained 524,288-token context and graphs, and passed the selected
long-context, concurrency and CPU-media checks. It left 5.21 GiB after graphs
and a minimum sampled 1,187 MiB during media work. The setting changes KV
capacity; served
context remains 524,288 tokens, and no speed comparison was run. The test used
CPU media preprocessing.

NVMe PLE's structural change removes the fixed 51,200,245,760-byte table from
pinned host residency, apart from bounded reader buffers. Separate snapshots
showed about 54–56 GiB more host memory available with NVMe. Process state,
filesystem cache, and other host activity also changed between snapshots. The
original checkpoint and prepared table must remain immutable while serving.

Online FP8 keeps the existing persisted QSA and recurrent-state formats. The
NVFP4 expert, router, and FP8 PLE-table formats remain unchanged; GDN recurrent
state remains BF16, KV remains FP8 E4M3, and FR-Spec target/draft scale
alignment is preserved. See [FP8.md](FP8.md) and
[NVME-PLE.md](NVME-PLE.md).

## Flash-Next GPU allocation

The 3.2 FR-Spec recipe uses a 0.97 static fraction and sizes the shared KV pool at startup. The December 3 six-request run resolved **1,134,720 tokens**. RecoverSSM `none` skips intermediate speculative SSM snapshots on the maintained non-unified pool. The estimator still budgets convolution rollback windows. [3.2 measurements](RESULTS.md#penny-royal-32-december-3-2026)

### Earlier RecoverSSM measurements

| Configuration | Intermediate SSM | Mamba slots | GPU KV capacity |
|---|---:|---:|---:|
| BF16 before RecoverSSM | 1.05 GiB | 24 | 745,600 tokens |
| RecoverSSM `none` mode | 0 | 24 | 824,384 tokens |

Moving recurrent state to BF16 first reduced bytes per Mamba slot. Automatic
Mamba sizing then increased the slot count from 21 to 49 and consumed much of
that saving. The workload did not need 49 slots, so the launcher fixed the pool
at 24—above observed demand—and allowed the remaining budget to flow to KV.

The PR #30967 integration then removed the 1.05 GiB intermediate speculative
SSM pool. Accepted state is reconstructed by replaying accepted steps after output-only verification
and committed with the required Qwen4 PLE siblings. The measured KV pool grew
by 78,784 tokens, from 745,600 to 824,384 (+10.6%). No fixed KV-token count was
supplied.

That earlier estimator still reserved space for intermediate SSM after the physical allocation was removed. The measured launcher increased the static fraction to 0.981 to expose the recovered capacity.

The final startup allocation was:

- target FP8 KV: 4.72 GiB K + 4.72 GiB V;
- native-MTP FP8 KV: 0.39 GiB K + 0.39 GiB V;
- Mamba/PLE pool: 24 slots, BF16 recurrent and convolution state;
- intermediate speculative SSM: 0;
- recovery graphs: batch buckets 1-4.

Peak physical use was 95,817 of 97,887 MiB, leaving 1,475 MiB. The final full
suite recorded no OOM, CUDA error, or retraction.

## Qwen3.8-27B/DFlash2 GPU allocation

The dated 2026-08-24 performance release and the later current-launcher
confirmation used different recurrent-state safety margins:

| 27B configuration | Mamba slots | States/path | Target/draft KV capacity |
|---|---:|---:|---:|
| Dated performance release | 16 | 3 | 1,194,496 tokens |
| Current launcher confirmation | 24 | 5 | 1,118,784 tokens |

The current configuration intentionally spends part of the token-pool headroom
on recurrent-state concurrency. Its startup allocation was:

- target FP8 KV: 17.07 GiB K + 17.07 GiB V;
- DFlash2 FP8 KV: 5.34 GiB K + 5.34 GiB V;
- Mamba convolution state: 0.07 GiB;
- Mamba SSM state: 3.52 GiB;
- speculative intermediate SSM: 5.62 GiB;
- intermediate convolution window: 0.05 GiB.

The full suite used at most 10 of 24 Mamba entries. The five-state path cap
provides retained-prefix correctness and concurrency headroom.

## HiCache and NIXL

The deployed hierarchy is:

```text
GPU radix state
  -> HiCache host RAM (page-first, kernel I/O, write-through)
  -> NIXL POSIX FILE storage (io_uring + O_DIRECT)
```

Optional NVMe-backed PLE sits beside this cache hierarchy as the read-only
source for embedding rows. HiCache and NIXL continue to store prefix state.

Flash-Next uses a 32 GB configured host tier. Its hybrid pool persists packed
target/native-MTP KV, complete GDN state, Qwen4 PLE accepted/pending/ngram
siblings, and compressed QSA index keys. The legacy 27B launch allocated 96 GB for target KV and Mamba, plus **24.83 GB** for its separate draft cache.

Two portable NIXL corrections are in this runtime and open upstream:

- `8b786639e4` / PR #36520 assigns overlapping path registrations distinct
  device IDs;
- `067c639c0a` / PR #36524 chunks bounce-backed hybrid transfers at staging
  capacity and fails closed on malformed result vectors.

Flash-Next additionally required the PLE/QSA persistence sequence
`516e42a2ee..7b5cfb728d`: preserve every state sibling, align mixed bounce I/O,
restore PLE ngram before use, defer Mamba copy-on-write until after load, and
persist compressed QSA keys.

## Representation namespaces

NIXL's selected FILE root contains the persistent payload; process-local radix
and registry metadata are rebuilt on startup. The included namespace helper
derives a readable directory plus a 12-character SHA-256 suffix from:

- checkpoint revision/content identity and relevant metadata;
- exact SGLang source HEAD and tracked diff;
- context, topology, page geometry, dtypes, speculative shape, attention and
  recurrent-state modes;
- the resolved Flash-Next GDN prefill accumulation mode (`gdn_fp16_accum_mma`,
  on or off): the FP16-accumulate and FP32-accumulate kernels write different
  numbers into the same pages, so the two modes get separate roots. The raw
  environment string is not hashed, only the mode it resolves to;
- PyTorch version and CUDA architecture.

The v2.5.0 Flash-Next launchers also distinguish online-FP8 state, PLE backend,
and prepared-overlay manifest identity when applicable. An explicit KV-token
cap changes capacity without changing the stored page representation, so it is
excluded from the identity. Representation changes require a new namespace.

Within the same FILE namespace, the served model name is also part of the lookup key. Slashes normalize to hyphens, so `team/model` and `team-model` share a key. A different normalized name starts cold. [Model identity](CONFIGURATION.md#models-paths-and-identity)

An exact manifest inside the root must match the derived identity. Identical
configuration after restart selects the existing directory. A representation-
relevant change selects another directory; switching back selects and reuses
the original root. Cache content is disposable: missing or incomplete state is
allowed to become a miss and ordinary recomputation.

The NIXL cleaner operates on whole-filesystem occupancy percentages, not bytes
owned by one namespace. The sample 54.6/53.0 thresholds were qualified on a
2 TB filesystem with a known non-cache baseline and target roughly 220-250 GiB
of cache. They must be recalculated for another filesystem; a dedicated mount
provides the clearest semantics.

## Restart evidence

```text
490K restart: 489,856 / 489,879 input tokens restored; 23 recomputed; 3/3 needles exact
```

With v2.5.0 online FP8 selected, an identical saved 490K request prefetched and
loaded back 489,984 KV tokens plus two Mamba states, recomputing only a five-
token suffix, and returned all three keys. With NVMe PLE selected and online
FP8 off, four concurrent saved 64K/490K requests restored 553,728 KV tokens and
four Mamba states. These checks cover service restart. Cache objects remain
disposable, and full-machine reboot was not repeated for every configuration.
