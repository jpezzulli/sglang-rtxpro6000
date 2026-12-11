# Penny Royal release history

## 3.2.2 — faster single-GPU starts, one-process FR-Spec launch, kernel and upstream fixes

Warm starts reuse the validated packed expert scales from disk, the target expert
weights are placed in bulk with a cached scatter plan, and the host PLE table is
read early and in parallel with the target weights, all with a stock-loader
fallback where a topology is not covered. These are the single-GPU FR-Spec
defaults with every override preserved; two-GPU startup is unchanged. The two
cache directories are `bulk_plan` and `packed_scales` under the launcher's
runtime cache root, created automatically, NIXL on or off
([startup caching](CONFIGURATION.md#startup-caching)). The native
and built-in container FR-Spec launch now does its GPU grant guard and NIXL
namespace derivation in the interpreter that calls the SGLang CLI. The 4,096-row
packed prefill dispatch takes the 64-row gate/up tile, the SM120 MIX2 and FP8 GEMV
kernels rely on block-exit completion under `SGLANG_TRITON_PDL=1`, and two accepted
upstream corrections ride in: QSA MTP draft rows written valid-first
(sgl-project/sglang#56455) and packed varlen PLE short-conv prefill
(sgl-project/sglang#43032), both ported by Jim Smith. The tiered width policy and
the diagnostics-off defaults are unchanged.
[Release notes](RELEASE_NOTES_3.2.2.md) · [December 11 results](RESULTS.md#penny-royal-322) · [Release record](release-3.2.2.json)

## 3.2.1 — more GPU KV capacity, parallel tokenization and TP2 FR-Spec

Lossless expert-scale packing added 201,408 GPU KV tokens in a matched single-GPU test. The FR-Spec recipe enables parallel tokenization for eligible long text requests. On two GPUs the recipe uses SM12x with the model’s default scales and adopts wider verification from the community test image. [Release notes](RELEASE_NOTES_3.2.1.md) · [Qualifications and measurements](RESULTS.md#penny-royal-321)

## 3.2 — Flash-Next native NEXTN is the only maintained profile

**Released December 4, 2026.** Git tag `pennyroyal-v3.2.0` and container `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.0`. The versioned image uses the digest verified on the RTX PRO 6000. [GitHub release](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.2.0) · [Release record](release-3.2.json)

- As of 3.2 the maintained profile is Qwen3.8 Flash-Next with native NEXTN MTP
  (FR-Spec in the default recipe, automatic KV sizing, tiered width policy by
  default). **27B and every DFlash2 profile are deprecated** — recipes and saved
  selections remain available — and are labelled deprecated in the
  configurator, the launch banners and the container `--help`.
- The default TP1 FR-Spec recipe runs the target’s NVFP4 experts on FlashInfer SM12x. On the warm 128K workload this added 60,800 GPU KV tokens and increased six-request mean decode by 6.0%. The subsequent wide-verify build increased it a further 37.2% in the recorded comparison. [Measurements](RESULTS.md#flashinfer-sm12x-on-one-rtx-pro-6000)
- Faster weight loading combines FastSafetensors for the target with header-based shard selection for the native NEXTN prediction head. On the measured checkpoint the draft loader read weights from 3 of 206 shards. Native NEXTN also gains `min_p` sampling, and requests report cache reuse by tier.
- Compatibility: the direct tensor-update HTTP endpoint
  (`/update_weights_from_tensor`) was removed; `from_disk`, `from_distributed`
  and `from_ipc` are unchanged.
- Container metrics credit Ray Chang / @CJRChang via the original [#181](https://github.com/jpezzulli/sglang-rtxpro6000/pull/181); the wide/grouped QSA lineage credits Lesilva; native NEXTN `min_p` credits aiueo52 (#47); optional `SERVED_MODEL_NAME` follows [#169](https://github.com/jpezzulli/sglang-rtxpro6000/issues/169); an explicit WSL2 TP1 allocator override follows [#177](https://github.com/jpezzulli/sglang-rtxpro6000/issues/177).
- #159, the four parser changes and the experimental speculative heads are out.
  Dec 3 native measurements are in [RESULTS.md](RESULTS.md#penny-royal-32-december-3-2026).
  3.2 TP2 awaits community confirmation; one concurrent-reasoning case (C5)
  failed on idempotency (official 35/100 after cap). John accepted the 10-slide
  OWUI presentation on operator review.

[Release notes](RELEASE_NOTES_3.2.md) · [Release record](release-3.2.json)

## 3.1.7 — Claude Code compatibility and multi-GPU Flash-Next startup

Published November 19, 2026 as `pennyroyal-v3.1.7` with image `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.7`.

- Claude Code requests with `thinking.display: "updates"` now succeed for adaptive and enabled thinking. Penny streams ordinary reasoning. [PR #172](https://github.com/jpezzulli/sglang-rtxpro6000/pull/172)
- Flash-Next launchers default CUDA expandable segments off when using multiple GPUs. A dual RTX PRO 6000 field test is pending. [PR #173](https://github.com/jpezzulli/sglang-rtxpro6000/pull/173)

[Release notes and contributor credits](RELEASE_NOTES_3.1.7.md) · [Release record](release-3.1.7.json)

## 3.1.6 — Long cached prefixes score per request, and the shared image cache becomes a setting

**Published 2026-11-06.** Source tag `pennyroyal-v3.1.6` accompanies
`ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.6`, promoted from the verified image
without rebuilding. Image source `470eada6c67f4096cb35b237b67e1d07f9dae1b6`
includes runtime PRs #155, #162 and #163, setup PR #164, and release-assets
PR #165. The November 6 native measurements remain attributed to qualified
candidate `6c5cf32b51b6fead7b0760eba7486e6fb6c5e2cc`. Dependency pins are unchanged;
[release-3.1.6.json](release-3.1.6.json) records the exact image and verification.

- **QSA prefill scores per request** (port commit `d4703ed417393655ad84b1062b474b674a238393`,
  merged as PR #162 at `dfd469c3a774789ad0b3476386fdfd9df5a42298`, check run
  42215032285; adapting upstream sgl-project/sglang PR 45791 at
  `642e9c1448ccb1f95c3d0fd1153e4f3b8cb478f1` by Shunkangz, ported with benchmarking by
  Jim Smith): the prefill indexer writes request-relative columns instead of one
  workspace spanning every compressed key in the batch, so a long cached prefix
  no longer caps a row chunk at a few dozen rows and splits the TileLang scorer
  into thousands of one-CTA launches. Scores, selection, causal masking, RoPE
  and the stall diagnostics are unchanged; the upstream FP8 index-operand
  infrastructure is not taken on this stable tree. Identified and benchmarked on
  a cached prefix by [Jim Smith](https://github.com/jhsmith409), whose
  2026-11-03 message carried the upstream tests and port.
- **Shared image preprocessing cache** (contributor PR #155, head
  `559daf0642eab7076a5c1e7e4f0fbb8592fb6a9c`, merged at `40522a63765c84f0c3981e4216fe4a9be9c7a84f`,
  check run 42216143021; author [lihong](https://github.com/leehom0123), with the
  accepted corrections `61cb225431e0df33e15f7dd543d4188f3849e8f9` preserved in that
  PR's history):
  `--mm-preprocess-cache-dir` with a positive `--mm-preprocess-cache-size-mb`
  lets compatible tokenizer workers reuse content-verified CPU preprocessing
  artifacts. The store treats its own
  index as optional — a verified hit survives a failed recency stamp or commit,
  an unreadable index is a miss, an unlockable shard computes without publishing
  — and a caller-supplied `mm_hashes` entry no longer overwrites the padded
  prompt the scheduler owns.
- **The pair is a Pennyroyal setting now**: `PENNY_MM_PREPROCESS_CACHE_DIR` and
  `PENNY_MM_PREPROCESS_CACHE_SIZE_MB`, read by all four native recipes and all
  four container startup files through one shared helper, asked by the
  configurator, written into a generated launch folder, forwarded by
  `compose.yaml`, and reported in the startup summary in MiB. Default off; a
  budget alone stays the existing per-worker cache, `0` included; a startup file
  mounted into an image older than this one launches unchanged while both lines stay
  blank and refuses a requested cache by name; and `--check` compares the pair with
  the two lines of the generated file that decides it, so a hand edit there or a
  folder predating the settings is named rather than reported as a cache.
- **Hybrid storage hits are staged whole or not at all** (port commit
  `e2e26b87d689073164271d253917114912ac5e98`, merged as PR #163 at
  `f555efa62f6dbc578f1ce6485082351cd540cf25`, check run 42216605655; adapting upstream
  PR 48421 at `e838360ffd706c1a45a390e30d4c9f01c56bf81c` by Zhangheng): a hybrid prefetch carrying SWA or Mamba
  component transfers is revoked when host capacity cannot take the whole hit,
  because the state at a shortened boundary is what the hit query never proved.
  The request continues through ordinary admission. The KV-only fallback is
  unchanged, and this is an avoided read rather than a corruption fix.
- Sampling, the public `tiered` width policy, native-MTP routing and automatic KV
  sizing are untouched; 27B DFlash2 stays qualified and Flash-Next DFlash2 stays
  alpha, with the draft-cache host-RAM guidance unchanged. PR #159 is not part of
  this release. Measurements are in [RESULTS.md](RESULTS.md) and the pending
  record is [release-3.1.6.json](release-3.1.6.json).

## 3.1.5 — Hybrid-Mamba checkpoint copies stay within a bounded gather

Built as the single-fix release from merged PR #156, adapting upstream
sgl-project/sglang issue #47916 / PR #47984 (at `f1d06b0f5f68911c860660975659eed7c75f0dcc`),
on release source `6825003f79580f54f433a8bdc0ca53b812f6dbee`. The image was built
and verified at its build-SHA tag and published November 3, 2026 as
`pennyroyal-v3.1.5`, with `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.5` promoted
without rebuilding at index digest
`sha256:6a10be9d0b34a3b78d81d20c649a1278ecea8acebdec835185a2605837c44f37`;
the build, digests and container checks are in [release-3.1.5.json](release-3.1.5.json).

- The MambaPool temporal-state copy gathered every selected source slot into
  one temporary tensor before writing the destination slots, so one checkpoint
  copy could spike transient GPU memory. The gather is now chunked against a
  64 MiB budget with a one-slot floor, bounding the temporary allocation to a
  full slot at least, and small copies still run as one batched assignment: on
  an RTX A4000 the transient gather peak across four copies fell 576→144 MiB
  (27B state shape) and 216→54 MiB (Flash-Next), with copied and untouched
  slots checked exact; on RTX PRO 6000 both profiles served four correct
  answers with natural stops and 9,344 GPU-cached tokens per request, zero
  host/storage, the concurrent 27B requests entering prefill separately.
  Behavior and defaults are otherwise unchanged (head `e31c7a1d`; original
  author Tanish Malekar, co-author Claude Sonnet 5.5).

## 3.1.4 — Published Responses, parser and budget scope with the Anthropic tool-reference fix

Accepted as the release head `3a4de81398c087bbb8cf25cbe4b8bb67f6f2160b` on
base `07bf815644d39328f9c05619e7bc05125e701525`, which already carries merged
#138 and #140. The additions merged as #141-#144 and the release records as #145
over documentation head `4d668a2d6b`, the Responses namespace correction and the
container build-cache and dependency parity work as #146-#148, and the accepted
native-derived dependency baseline as #150, so the release image installs the
215 exact versions qualified on the native host instead of resolving its own.
The accepted source is pushed at `work/release-3.1.4-responses-20261028`. Published
2026-10-29: the approved image is the one built by run 40885090275 from the pinned
main, verified on the host, in CPU-only containers and in a bounded GPU serving smoke,
and promoted to `v3.1.4` without rebuilding; the `pennyroyal-v3.1.4` tag and release
accompany these records. The native service stays on its working 3.1.4 candidate with
the documented fallback, with no cutover. Candidate build 40798675809 and its
rejected image digest, the superseded build 40757589184 and the CI history are
recorded in [release-3.1.4.json](release-3.1.4.json).

- Anthropic histories carrying recognized nested `tool_reference` blocks
  returned HTTP 500 on the bundled Froggeric v22.5 template, which has no
  native reference expansion. The adapter now renders recognized references as
  text — names, order and IDs preserved — and keeps native structured handling
  where supported: the reported reproduction returns HTTP 200, ordinary prompt
  bytes are unchanged and unsupported blocks still return a clean HTTP 400
  (head `7a5e449c`, merged #138; reported by @BoneGoat).
- `/v1/responses` accepts namespaced function/custom tools and inline
  `additional_tools` inventories, chronological replay/history and
  image-containing tool results, with one reversible identity binding shared by
  declarations, selected names, replay and full/SSE outputs; colliding
  identities that leave the inventory stay retired and non-callable.
- The Qwen parser keeps schema-accepted arrays/objects in string unions and
  explicit declared-string text, including a literal `"null"`; omitted
  Responses completion budgets defer until after image expansion, so image
  requests without an explicit limit stop failing the context check early.
- Accepted runs, recorded separately: 165 tests with 189 subtests on the head;
  both 27B FP8/DFlash2 and Flash-Next NVFP4/native NEXTN passed the uncoached
  real Codex MCP workflow and 5/5 generation/parallel-tool smoke each. The
  accepted Flash-Next parser spot-checks retain known model-generation
  mismatches (see the release JSON); no claim of full Codex parity. The narrow
  plaintext agent-message handling arrives with this scope and was checked;
  the optional AutoReview flow was checked and stays optional with saved
  client approval settings unchanged. Custom-tool grammar is prompt guidance,
  not enforced grammar decoding. Defaults, settings, sampling and the chat
  template are unchanged.

## 3.1.3 — Six correctness fixes and the 27B DFlash2 maturity correction

Published October 27, 2026 as `pennyroyal-v3.1.3`: merged PRs #127-#133, with
documentation followups #134 and #135, image
`ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.3` (digest
`sha256:cdba5f8d72098813454aa552bad35873d65b2ba8cd72f93f3ae3ed7057c0636a`).

- Anthropic requests that enable thinking without `budget_tokens` are accepted
  and use the ordinary reasoning-enabled conversion; an explicit budget is still
  validated (issue #124).
- A `reasoning.effort` supplied on a `/v1/responses` request now outranks the
  effort the server launched with; omitted or null effort, nested overrides,
  summary-only defaults and thinking-off controls are unchanged (John Pezzulli).
- NIXL FILE restores are validated against the host-buffer byte count before the
  read, so a missing, empty or short object is a lookup miss and the request
  recomputes instead of continuing on partial state (issue #122, adapts upstream
  #46131).
- QSA keeps its retained prefix index keys in the narrow speculative windows the
  optional `fixed-w4` policy produces: two pending ring groups for widths 2
  through the compression ratio, allocation still tied to the launch maximum,
  group-partitioned layout from #40143 kept; the public `tiered` default routes
  wider blocks (issue #123, adapts upstream #46125).
- A hybrid-Mamba prefill chunk truncated by the KV budget now ends on a page
  boundary, so a cached state is never keyed shorter than the prefix it
  summarizes and another request cannot resume from state carrying its tokens
  (issue #109, restates upstream #45607 against this fork).
- An already-empty running batch no longer holds the "batch full" latch. The
  latch was cleared on a batch shrink or for an empty prefill-only batch, so a
  batch that was already empty kept it - and its rows can be freed from outside
  the batch, by closing an idle streaming session, leaving waiting requests
  starved with a free pool. Any empty batch now reopens admission; batches that
  still hold requests reset on a shrink as before. This is the selected hunk of
  #126; the ownership and capacity handling in that issue is not included (adapts
  upstream #46643).
- Maturity labeling corrected in current guidance: 27B with DFlash2 is
  established and qualified, and only the optional Flash-Next `next-dflash2`
  profile keeps the experimental / alpha label. The draft's host cache stays
  documented as additional on both DFlash2 profiles - the recorded 27B launch
  spent 79.45 GB of target KV plus 16.63 GB of Mamba state and a further 24.83 GB
  of draft sliding-window cache, about 120.91 GB of caches before other process
  memory - and no allocator change is included.
- Dated native decode, time-to-first-token, cache-restore, reasoning and tool
  measurements for this candidate are recorded in
  [RESULTS.md](RESULTS.md#penny-royal-313-october-27-2026), with the Xid 109
  freeze that ended the first 27B four-request screen recorded as unproven rather
  than fixed.

No setting or default changed: the public native-MTP width policy stays `tiered`
and the launcher reasoning-effort default stays `medium`. See the
[3.1.3 release notes](RELEASE_NOTES_3.1.3.md) and
[machine-readable record](release-3.1.3.json).

## 3.1.2 — MTP width-policy setting, DFlash2 checkpoint fix, alpha labeling

- `PENNY_MTP_POLICY` is now the one public setting for the maintained
  native-MTP width policy: `tiered` keeps the qualified default (block 8 at
  one running request, block 4 at two or more), `adaptive` restores the exact
  v3.0.2 byte-for-byte policy as its bundled file, and `fixed-w4` pins block 4
  at every concurrency. One value names both the bundled policy file and the
  launch width that can carry it; the hard-coded policy checksum gate is gone
  and the selected file's hash is NIXL cache identity instead (PR118).
- DFlash2 decode-checkpoint tracking: the post-verify lengths are now derived
  for the checkpoint-grid crossing, so an accepted block that crosses the grid
  is tracked instead of leaving the backend an unwritten checkpoint
  (issue #115, PR119). CPU regression only; on-GPU scatter and actual
  cache-resume remain unexercised on both profiles.
- Both DFlash2 profiles (Flash-Next and 27B) are now labelled experimental /
  alpha: the draft's host cache is additional to the target's HiCache budget
  (about 22 GB on top of our 32 GB setting; documented, not reduced), and the
  checkpoint path needs validation on user hardware (PR119).
- Scheduler idle sleep no longer delays a request waiting for its encoder
  embeddings under `--sleep-on-idle` with language-only EPD separation
  (PR117, Jim Smith).

See the [3.1.2 release notes](RELEASE_NOTES_3.1.2.md).

## 3.1.1 — NVMe PLE startup fix

The NVMe PLE reader's whole-module source-hash guard still carried the v3.0.1
hashes, so 3.1.0 rejected explicit NVMe PLE selection before the model could
load. The gate and its source manifest are removed; table and artifact
validation, cache identity, explicit NVMe selection and required-hook failure
handling remain. See the [3.1.1 release notes](RELEASE_NOTES_3.1.1.md).

## 3.1 — Flash-Next DFlash2 option, automatic KV sizing, maintained MTP default

- Flash-Next gains an optional DFlash2 profile with the separate
  `incoai/Qwen3.8-Flash-Next-DFlash2` draft, the FR-Spec map, and the resident
  rowwise-FP8 output head; the verification block is fixed by active concurrency
  (block 6 at one request, block 4 at two or more), and the profile verifies
  accepted draft tokens with FlashInfer's SM120 kernels by default (PR104).
  The maintained default stays the native NEXTN MTP profile with FR-Spec, and
  explicit DFlash2 selections are preserved.
- The preset KV-token cap is gone: the engine sizes the shared pool from
  profiled memory, and an explicit `MAX_TOTAL_TOKENS` stays available as a
  page-aligned override. Draft GPU KV is bounded to its sliding window while
  ordinary host HiCache capacity is preserved.
- Scheduler admission accounting, stop-regex inside accepted speculative
  blocks, and mixed token-probability requests are fixed.
- TP2 is part of the new Flash-Next DFlash2 capability: it is expected to
  work and has not been tested on two-GPU hardware.
- The native NEXTN MTP Flash-Next profiles are the maintained default with
  unchanged recipes and continue to receive updates and testing. Their verify
  width is fixed by active concurrency — block 8 at one running request,
  block 4 at two or more — rather than acceptance-adaptive selection, from
  `configs/pennyroyal/adaptive-next.json`, pinned by the launch recipes
  (SHA-256 `3edaa87d66f535caae0bddb8f457f03fce0f6dc1f4e8091b20495a0dc9da41fb`) (PR103).
- The beta configurator learned the `next-dflash2` profile (PR94). The
  maintained native-MTP profile is restored as the default for new setups
  (PR102); the external container configuration files and the manual native
  recipes remain the primary paths.

See the [3.1 release notes](RELEASE_NOTES_3.1.md) for the change list with
problem/fix/user effect and credits, the [machine-readable record](release-3.1.json)
for source and validation identity, and [CONFIGURATION.md](CONFIGURATION.md)
for the complete settings reference. Publication of the tag and image is
tracked separately; no official tag, image or GitHub release exists yet.

## 3.0.1 — PLE startup and container cache fixes

Fix WSL2 RAM PLE device pointers, keep TileLang kernels in the persistent cache
for custom container UIDs, and refresh the NVMe PLE reader's source guard.
Startup logs now identify the Penny Royal release and source commit.
See the [3.0.1 release notes](RELEASE_NOTES_3.0.1.md).

## 3.0 — Adaptive decoding and simpler setup

- Adaptive NEXTN MTP, automatic rowwise-FP8 dense kernels, faster draft steps
  and lower attention-memory overhead for Flash-Next on RTX PRO 6000.
- Correct speculative state/context reservations, session-cache ownership,
  Responses events, literal thinking tags and lost-image request handling.
- Ordinary host configuration for the prebuilt container, optional NIXL,
  timestamped beta-configurator output and FlashInfer 0.7.0 post1 packaging.
- GPU build scope is being narrowed to RTX Blackwell inference, with Ampere
  and Ada Lovelace retained for optional sidecar image processing.

See the [3.0 release notes](RELEASE_NOTES_3.0.md) for technical details, direct
contributor acknowledgements and results, or the [machine-readable record](release-3.0.json).

The entries below are retained history. They keep their original labels and
source references; use the 3.0 notes for the current release's change list.


The exact v2.5.3 executable source is recorded in [PROVENANCE.md](PROVENANCE.md).
Its lineage extends the v2.4.1 ordered range
`e7e78940168f..cf811a8c5988`; all prior runtime commits remain in source
history, including the graph-lifetime trial and its full revert. The integration
base is unchanged. The v2.1.1 upstream check fetched `main` at
`cdbfe90b4a31079859817c148ef4498240ec2580` on 2026-08-29; older PR-status
tables below retain their stated observation dates. Version 2.1.2 added the
two maintenance corrections below, without a rebase. v2.3 adds the
FR-Spec launch configuration using the same executable. v2.3.1 adds only the
GDN rounding correction described below. v2.4.0 adds prefill and maintenance
corrections while retaining the same dependency stack and launch settings.
v2.4.1 adds the bounded maintenance and setup changes below without a rebase.
v2.5.0 adds the two opt-in Flash-Next capabilities and bounded startup/lifetime
maintenance below, again without changing the integration base.
v2.5.1 adds cache and parser maintenance, optional C6 capacity settings, and
automatic release-container builds on the same dependency stack.

“Local” identifies changes maintained in this fork. Upstream status and PR
heads are recorded with the release that used them.

### Automatic runtime selection in 3.0

- **Automatic default (Local):** the accepted online rowwise-FP8 Flash-Next
  dense format, HyperConnection mix and output-head conversion, and the
  accepted low-row companion kernels (W8A16 GEMV, fused gated-RMSNorm GDN
  out_proj, MTP entry GEMV, draft-MoE GEMV, packed-key softmax router) now
  select themselves for eligible Flash-Next checkpoints on exact SM120 at
  fresh or default launches, with no copied benchmark switch and no wizard
  kernel question. Unset or blank means automatic; unsupported automatic
  configurations keep their original paths; an explicit unsupported request
  still fails boot. Saved explicit `true`/`false` values keep propagating
  verbatim as private compatibility/debug escape hatches, now outside the
  public setup surface. The NIXL namespace records the effective precision
  (`rowwise_fp8` or `false`) resolved before startup instead of the requested
  Boolean, so the accepted rowwise-FP8 caches cannot collide with the old
  mixed-MXFP8 `online_mxfp8=true` namespaces and off runs keep their prior
  identity. 27B/DFlash2 behavior is untouched; no kernel math changed.

### FlashInfer source packaging in 3.0

- **FlashInfer SM120 kernels:** the accepted fused-MoE and GDN sources are now
  packaged into every installation instead of living in a private overlay. Both
  suspected Xid109 candidates are in the shipped source: the three fused-MoE
  commits (`5e86c489f575`, `b9fa8893102d`, `2a4d8d3a9501`) by Penny
  `<Pennyroyal@agentmail.to>`, ported from the `aiueo52/flash-next-rtxpro6000`
  donor patches, and aa24aa's GDN FP16-accumulate MMA commit `0b0ba4c2b18173`
  (upstream FlashInfer #6227). See
  [FlashInfer SM120 source integration](BUILD.md#flashinfer-sm120-source-integration)
  for the pin, the build path and the profile default, and
  [PROVENANCE.md](PROVENANCE.md#flashinfer-sm120-accepted-source) for the
  attribution. Upgrading from a 0.6.17 environment needs the matching
  `flashinfer-jit-cache` family, which BUILD.md now installs in the primary
  update block before the packaging step, so an ordinary upgrade works on its
  first pass instead of failing and being repaired; the step still names a stale
  wheel rather than dying inside the compile. The step now also honours
  `CUDAHOSTCXX` for nvcc's host compiler: FlashInfer builds `-ccbin` from `CC` and
  ignores `CUDAHOSTCXX`, so the value is mapped onto `CC` in the build subprocess
  environment alone, leaving the caller's `CC`, the C++/link `CXX`, the toolchain
  versions, the job budget and the source patches as they were. A build failure
  names the host compiler that was actually used and keeps a bounded tail of each
  stream the build wrote to, because Ninja's final line is only `build stopped:
  subcommand failed`, the fatal diagnostic sits above it, and with
  `FLASHINFER_JIT_VERBOSE=1` inherited FlashInfer puts that output on stdout and
  raises with nothing embedded, so reading stderr alone would hide it. The SM120 compile also carries one
  build-only guard, `patches/asan-include-compat.patch`, because stock
  `memoryUtils.cu` asked for `<sanitizer/asan_interface.h>` unconditionally and the
  image's `gcc15` package does not install that header: a non-ASAN build now needs
  nothing new, an ASAN build still requires the real header, and the two accepted
  mailboxes stay byte-for-byte as reviewed. FlashInfer's own GDN default stays off;
  only the Next recipes and Next startup files opt in, a saved or inherited
  `FLASHINFER_GDN_FP16_ACCUM_MMA=0` reaches the container through the existing
  settings propagation, and `FLASHINFER_MOE_FUSED_PROLOGUE=0` remains the MoE
  kill switch. The resolved mode is now one more field of the existing NIXL
  namespace in all four Next launch paths, so mode 0 and mode 1 cannot share one
  persisted FILE root; no cache data is deleted and the 27B namespace fields are
  untouched. Online FP8, routing, GEMV and normalization defaults are untouched.

## v2.5.3 — Agentic correctness and cache maintenance

The main fixes in this release are the Flash-Next checkpoint error reported in
[issue #17](https://github.com/jpezzulli/sglang-rtxpro6000/issues/17) and the
BF16 NVMe PLE staging fix previously supplied as an optional v2.5.2 patch.

- **Flash-Next checkpoint selection:** select the recurrent state at the
  correct accepted-token boundary during native MTP. This addresses the
  phantom-token/file-writing problem reported in #17. Thanks to
  [barnesea](https://github.com/jpezzulli/sglang-rtxpro6000/issues/17#issuecomment-5852373752)
  for the boundary analysis and hey-heiko for reproducing and checking it.
- **BF16 NVMe PLE:** size staging memory using the table's actual element
  size. The fix for Swift's `PLE lookup needs ... staging rows` error is now
  included; the separate [v2.5.2 patch](tools/ple_nvme/BF16-STAGING-HOTFIX.md)
  is no longer needed on v2.5.3.
- **Streaming tool arguments:** send string arguments as they are generated,
  so long file-writing calls can show progress before the argument closes.
  Adapted from [SGLang #41313](https://github.com/sgl-project/sglang/pull/41313).
- **Reasoning and client compatibility:** preserve quoted tool examples
  across reasoning-stream chunks, and accept either `thinking` or
  `enable_thinking` for a lone boolean template setting. Native unknown-tool
  calls still reach the client for normal error recovery.
- **Long prompts:** encode eligible prompts in parallel while preserving
  token IDs, with the existing serial path for other inputs. Adapted from
  [#41259](https://github.com/sgl-project/sglang/pull/41259).
- **Cache persistence:** back up fresh write-through chunks and retain their
  host buffers until in-flight storage writes finish, including when a cached
  prefix is split. Startup warns about cache filesystem pressure; retired
  cache cleanup remains under the user's control.
- **27B/DFlash2:** avoid blocking copies of small prefill metadata arrays,
  adapted from [#40091](https://github.com/sgl-project/sglang/pull/40091).
- **NIXL and host allocation:** correct hybrid storage-component counts and
  include opt-in pinned-host allocation/device-alias support adapted from
  [LandOfLemons' PR #24](https://github.com/jpezzulli/sglang-rtxpro6000/pull/24).
  Includes checks of the native Linux transfer path.

Both supported profiles completed full reasoning and tool runs, plus fresh
64K disk-cache restoration and device-replay checks. The 27B tool rerun used
the corrected uncapped validation runner. Existing long-context, media and
performance evidence retains its original source and date. The model weights,
token map and sampler were unchanged by v2.5.3.

Literal model end-of-turn markers can still terminate a response; this release
does not change that model/runtime behavior.

## v2.5.2 — Memory, cache and setup maintenance

- **Flash-Next memory:** avoid constructing the RAM-offloaded PLE table on the
  GPU first ([SGLang #39928](https://github.com/sgl-project/sglang/pull/39928)),
  and use exact-sized pinned host backing instead of allocator rounding
  ([#40626](https://github.com/sgl-project/sglang/pull/40626)).
- **Long prefill:** gather packed QSA keys and values once rather than making
  a second full-context copy
  ([#39333](https://github.com/sgl-project/sglang/pull/39333)).
- **Cache retention:** reclaim the HiCache allocation shortfall rather than
  the entire requested allocation
  ([#40748](https://github.com/sgl-project/sglang/pull/40748)).
- **QSA selection:** correct overflow handling in the JIT fast top-k path
  ([#38144](https://github.com/sgl-project/sglang/pull/38144)).
- **TP2 preparation:** share the FR-Spec head and scales across ranks, include
  TP size in NIXL namespace validation, and add GPU/P2P startup guidance.
  Thanks to [u/StockSpecialist1707](https://www.reddit.com/user/StockSpecialist1707/)
  for the field feedback; his TP2 verification is pending.
- **Setup:** optional beta terminal configurator, numbered choices, saved
  configuration, adjustable HiCache RAM size and a soft NIXL disk budget.
  Existing cache tiers and default sizes remain enabled.
- **Agent clients:** native unknown-tool calls reach the client for ordinary
  tool-error recovery. The release also includes the configurable default
  reasoning effort adapted from [ngg's PR #18](https://github.com/jpezzulli/sglang-rtxpro6000/pull/18).

Both model profiles completed reasoning, streaming-tool, long-context, decode,
vision/media and host-cache regression. Flash-Next also passed disk-cache
restore after restart and C6 checks. Existing performance tables are unchanged.
The dependency stack is unchanged; containers build from the release tag.

## v2.5.1 — Cache and parser maintenance

This update keeps the v2.5.0 precision options and defaults while improving
long-session behavior and cache reuse.

| Affected profile | What changed | Credit / source |
|---|---|---|
| Both profiles | Mentioning a bare or malformed tool marker during reasoning no longer ends thinking early or leaks the closing thinking tag into the answer. Genuine calls, including zero-argument calls, still work. | Local correction for [community issue #6](https://github.com/jpezzulli/sglang-rtxpro6000/issues/6). |
| Both profiles | Tool examples inside backtick or tilde code fences stay as text. Real calls outside the block and Markdown inside real tool arguments are preserved. | Local Qwen3 Coder parser correction and streaming regression tests. |
| Both profiles | Host-cache eviction keeps useful recurrent-state endpoints when it can discard a redundant intermediate checkpoint instead. This restores prefix reuse under host-only write-through cache pressure. | Local correction for [community issue #3](https://github.com/jpezzulli/sglang-rtxpro6000/issues/3). |
| Both profiles | If all recurrent-cache slots are temporarily busy, skip donating an optional unfinished-request checkpoint instead of aborting the request. | Adapted from SGLang [#37619](https://github.com/sgl-project/sglang/pull/37619). |
| Flash-Next | Handle chunked-prefill prefixes that end partway through a QSA compression group, including the carried partial-page tail. | Adapted from SGLang [#39575](https://github.com/sgl-project/sglang/pull/39575), with per-layer key and rotary-coordinate lifetime corrections. |
| Flash-Next launchers | Expose optional request and Mamba-slot limits in native scripts and Compose. The C6 example requests 1,048,576 shared KV tokens while retaining 524,288-token context per request. Defaults remain C4/24 slots. | Local capacity option; [setup](RUN.md#optional-six-request-flash-next-profile). |
| Container delivery | Publishing a GitHub release builds and CPU-checks the matching image automatically. Manual rebuilds and checked-image tagging remain available. | Existing GitHub Actions pipeline, now release-triggered. |

The reported host-only Flash-Next case went from **0/9 to 9/9 substantial prefix
restores** on the same nine-conversation workload. Median revisit time fell
from **9.04 s to 1.05 s**, with all answers correct. A focused 27B check restored
4/4 prefixes. Write-through remains the selected policy.

Both profiles passed focused regression covering 64K/490K prefill, decode,
concurrency, vision and media, and NIXL reuse after restart. Flash-Next also
ran six concurrent requests and six continuations sharing two 450K prefixes.
Its C6 boot fitted **1,034,176 KV tokens** from the requested 1,048,576 with
online FP8 and secondary-GPU preprocessing. The pool is shared across requests.

Parser regressions cover fragmented streaming, quoted/malformed markers,
fenced examples, real calls and literal delimiters in arguments. The supported
agentic recipes use thinking mode.

The CUDA/PyTorch/FlashInfer/NIXL stack and existing performance tables are
unchanged. Native runtime regression supplies the GPU evidence for this patch;
the automated container build checks packaging, dependencies and source identity.

## Container distribution for the v2.5.0 runtime

A [prebuilt Docker image](docker/pennyroyal/README.md) packages the existing
runtime, CUDA toolchain, NIXL POSIX plugin and prebuilt FlashInfer kernels for
both model profiles. Models and caches remain in host directories. Existing
native installations do not need to change.

The current launch recipes also print a concise profile/cache/media summary
before startup. Their inference arguments and model settings are unchanged.

## v2.5.0 — Optional online FP8 and NVMe PLE

This release keeps the two existing qualified profiles and makes the following
Flash-Next changes optional unless stated otherwise.

| Affected profile | What changed in normal terms | Credit / lineage |
|---|---|---|
| **Flash-Next, opt-in** | Convert eligible otherwise-BF16 transformer projections to MXFP8 while loading, and store HyperConnection mix weights and the output head in row-wise FP8. Existing NVFP4 expert, router and FP8 PLE-table formats, FP8 KV, BF16 GDN state and FR-Spec alignment remain unchanged. The exact-SM120 path is selected only by `SGLANG_SM120_ONLINE_MXFP8=true` and fails loudly if its contracts are unavailable. | Directly inspired by [`mratsim/sglang-qwen38fn-sm120-turbo`](https://github.com/mratsim/sglang-qwen38fn-sm120-turbo/tree/94a68214b77514bc26ef78cee4c01f128162d09b) commit `94a68214b77514bc26ef78cee4c01f128162d09b`, especially patches `0003`, `0007`, and `0008`; adapted to Pennyroyal's FR-Spec, persistence and fail-loud boundaries. |
| **Flash-Next, opt-in** | Stream the approximately 47.68 GiB FP8 PLE table from a prepared immutable local-NVMe overlay instead of pinning it in RAM. RAM remains the default, plugin registration is isolated, source/model/table identities are checked, and NVMe selects a separate NIXL namespace. | Attributed adaptation of Garner McCloud's [SSD Stream v0.2.0](https://github.com/garnermccloud/sglang-ssd-stream/tree/176a522ef9d6dbb5056ae1f467fe49af0f1258a5), commit `176a522ef9d6dbb5056ae1f467fe49af0f1258a5`, Apache-2.0 with license/NOTICE retained. Also acknowledges AntigravityAI's [field report](https://github.com/jpezzulli/sglang-rtxpro6000/issues/2). |
| Both qualified launch profiles | Run one bounded built-in JSON-schema request before announcing API readiness. This exercises one structured-output grammar/mask path; it does not precompile arbitrary schemas or warm all request shapes. | Local startup integration with focused error-propagation and request-shape tests. |
| **Flash-Next** | Stop a nested PLE loader warning closure from retaining a checkpoint parameter snapshot until cyclic garbage collection. The loader's warning and weight semantics are unchanged. | Local lifecycle correction with base-red/green lifetime coverage. |
| **Flash-Next recipes** | Accept explicit `MAX_TOTAL_TOKENS` overrides after positive/page-alignment validation. The primary FR-Spec recipe retains 824,384 as its default. A 1,000,000-token option is qualified with online FP8, RAM PLE, CPU media preprocessing and one visible GPU. | Public recipe usability; the larger pool is a capacity option, not a context or speedup claim. |

Online FP8 kept the 524,288-token context, 824,384-token pool, native NEXTN,
FR-Spec, CUDA graphs, RAM PLE and HiCache/NIXL in the measured comparison.
Single-request post-first-token decode changed from 161.465 to 207.124 tok/s
for the three-run short median, from 154.703 to 195.634 tok/s at 128K, and
from 149.135 to 172.644 tok/s at 490K. Cold TTFT did not improve in the
matching long samples. Post-graph available VRAM was 7.52 GiB versus 3.66 GiB
in the earlier matching boot—about 3.86 GiB more, not 7 GiB newly added
capacity. The public RadixArk reference checkpoint separately passed a focused
64/64 exact long-recall check; the full performance and quality suite was not
rerun on that checkpoint.

NVMe PLE, measured with online FP8 off, retained the same 824,384-token pool
and 524,288 context, passed CUDA-graph capture, long prefill/retrieval,
schema/tools, image workflows and
identical-restart NIXL restoration. Host-available-memory snapshots were about
54–56 GiB higher, but that full difference is not attributed to the 47.68 GiB
table. In a separate repeated C4 comparison, RAM PLE's aggregate median was
428.90 tok/s and NVMe PLE's was 369.73 tok/s; both contained a slow second run.
This supports a useful RAM-saving option, not a universal no-speed-cost claim.

Online FP8 and NVMe PLE also passed together, including identical-restart
restoration of four saved 64K/490K requests with confirmed storage reuse and
hybrid-state load-back. [NVME-PLE.md](NVME-PLE.md) separates those results from
the earlier RAM/NVMe timing comparison.

The option-off 27B/DFlash2 profile retained its 1,118,784-token pools,
524,288-token context, graphs, structured output, tools, decode, vision and
long-prefill checks. Online FP8 and the optional reader remain outside its
runtime path. Flash-Next with online FP8 and model-GPU `cuda:0` preprocessing
also retained the 824,384-token pool and passed ten selected image/video
scenarios, including concurrent images and successive 208K-context history.
See [FP8.md](FP8.md), [NVME-PLE.md](NVME-PLE.md), and
[RESULTS.md](RESULTS.md#pennyroyal-v250--optional-online-fp8) for scope and
measurement boundaries.

## v2.4.1 — Maintenance and easier setup

An optional maintenance update. If v2.4.0 is working well for you, there is
no urgent need to update; no additional serving-speed gain is claimed.

| Affected profile | What changed in normal terms | Upstream credit / lineage |
|---|---|---|
| Both profiles | Remove rolled-back grammar-history entries without copying the entire accumulated history during speculative decoding. Grammar matching and acceptance are unchanged. | Adapted [#38865](https://github.com/sgl-project/sglang/pull/38865). |
| Both profiles | Return the correct alternative-token probabilities for every token in a multi-token streaming update, rather than repeating the first token's alternatives. Sampling is unchanged. | Adapted [#38759](https://github.com/sgl-project/sglang/pull/38759). |
| Both profiles | Use pinned host buffers for asynchronous transfers of prefill and scheduling metadata. Metadata values and model calculations are unchanged. | Adapted [#38703](https://github.com/sgl-project/sglang/pull/38703). |
| Flash-Next | Combine PLE hashing and host-table lookup at the measured small FP8 verification shapes on SM120; retain the split path elsewhere and preserve shared-buffer stream ordering. | Adapted [#38701](https://github.com/sgl-project/sglang/pull/38701), with a local one-warp launch selection. No net serving-speed gain was demonstrated. |

The README now leads with reference checkpoints and launch recipes. Build and
run instructions distinguish a fresh setup from an existing environment;
launchers accept paths containing spaces, show startup progress, and allow
CPU thread overrides while keeping the four-thread default. Public build/JIT
defaults are now four jobs and one NVCC thread, adjustable through
`PENNY_BUILD_JOBS` or individual tool overrides. Context, token pools,
speculative settings, Froggeric v22.5, the FR-Spec map and dependency
versions are retained. Historical performance tables keep their original dates.

Both launch profiles default `NUMPY_MADVISE_HUGEPAGE=0` to address long
CPU image-processing stalls under host-memory fragmentation. This changes
NumPy allocation advice, not image values or the system-wide huge-page policy.
Operators can override it to `1`; see [RUN.md](RUN.md).

Media preprocessing can be placed explicitly with
`SGLANG_MM_PREPROCESS_DEVICE=cpu` or `cuda:N`. Public recipes default to CPU,
including JPEG decoding; an optional secondary GPU can handle JPEG decode
and supported image/video tensor transforms while the model stays on its
original GPU. Device/backend enter the cache identity. Unsupported separate
encoder-service and cross-device CUDA IPC/VMM combinations are rejected.
Both profiles passed JPEG, concurrent-image and static-video frame checks
with secondary-GPU preprocessing, plus NIXL restoration after restart.
Flash-Next also passed image-bearing conversation checks at 208K context.
CPU JPEG/PIL placement was checked separately at component level.

The maintenance changes passed both-profile
structured-output, parallel-tool, streaming-logprob and vision checks,
64K/490K prefill, repeated single/concurrent decode,
128K/490K long-context decode and identical-restart NIXL restoration. Full
reasoning and tool-quality grading were not repeated for this narrow update.
The configured 524,288 context and full token pools were retained.

## v2.4.0 — Maintenance and faster Flash-Next prefill

Released September 9, 2026. An optional update for lower prefill overhead and
request/tool-handling fixes; no new decode-speedup claim.

| Affected profile | What changed in normal terms | Upstream credit / lineage |
|---|---|---|
| **Flash-Next** | Reuse prefill preparation and gather compressed attention keys more efficiently, reducing repeated setup and CPU/GPU synchronization. | Adapted [#38209](https://github.com/sgl-project/sglang/pull/38209). |
| **Flash-Next** | Keep padded entries within valid memory when processing very short QSA extensions, without concealing invalid real entries. | Adapted the validity-aware policy from [#37786](https://github.com/sgl-project/sglang/pull/37786). |
| **Flash-Next** | Remove an unnecessary routing buffer and wait for GPU inputs to be ready before reading them. | Adapted [#36811](https://github.com/sgl-project/sglang/pull/36811), its Qwen4 port [#38308](https://github.com/sgl-project/sglang/pull/38308), and [#38290](https://github.com/sgl-project/sglang/pull/38290). |
| **Both profiles** | Stop abandoned streaming work and release its request resources after a client disconnects, including cancellation around dispatch. | Adapted [#35255](https://github.com/sgl-project/sglang/pull/35255), with local lifecycle corrections. |
| **Both profiles** | Honor an explicitly requested Chat reasoning effort instead of overwriting it with the launcher default. Default medium and Responses API behavior are unchanged. | Local correction informed by [#38105](https://github.com/sgl-project/sglang/pull/38105) and [#38338](https://github.com/sgl-project/sglang/pull/38338); not a verbatim import of either proposal. |
| **Both profiles** | Keep bare or undeclared function markup as text rather than inventing tool calls. Preserve valid parallel calls and rejected example text across streaming boundaries. | Adapted [#38624](https://github.com/sgl-project/sglang/pull/38624), with local nested-markup corrections; retains the earlier #37408 separator fix. |

Flash-Next cold-prefill throughput increased approximately **4–10%** in the
64K and 490K measurements, using the same server-prefill timing window before
and after the changes. Cached-prefix extension and NIXL restart restoration
remain verified; warm-prefill speedup was not separately measured. See the
[compact comparison](RESULTS.md#pennyroyal-v240--prefill-and-maintenance).

Both 27B FP8/DFlash2 and Flash-Next NVFP4/native MTP passed startup/API smoke,
64K/490K prefill, single/concurrent decode, controlled disconnect cleanup and
NIXL restart-restoration checks. Context, full token pools, graphs, speculative
decoding, Froggeric v22.5 and CPU image preprocessing are retained. The 27B
model is dense: QSA and MoE-router changes apply to Flash-Next, while the API
and tool-parser corrections are shared.

The eight source commits are `9d60890c9e`, `2bac74119f`, `21b1bdb0f7`,
`2c41489fbe`, `acd23bbe1f`, `dba83fad2a`, `7f3c4bf488`, and `4aaf531caf`.
Build/install the updated source; an older wheel alone does not contain them.
The launchers derive a new NIXL namespace for the new source without deleting
older cache directories. [RUN.md](RUN.md) explains the upgrade behavior.

## v2.3.1.1 — Template and CPU image preprocessing

Released September 6, 2026. Both profiles use the pinned
[Froggeric v22.5 template](configs/pennyroyal/templates/README.md) and CPU image
preprocessing for a heavy-vision agentic edge case when GPU memory is nearly
full. Runtime source and dependencies were unchanged from v2.3.1.

## v2.3.1 — GDN rounding maintenance

Released September 6, 2026. If v2.3 is working well for you, there is no urgent
need to update. This is a small correctness fix, not a performance release.

Commit `739aff3dc5` adapts SGLang
[#36014](https://github.com/sgl-project/sglang/pull/36014) by
[V-aerus](https://github.com/V-aerus) (Hangshuai He), from head
`bf5d4227dde4e532b4668327a8d6dcc4d79d9c2b`.

**27B FP8/DFlash2:** speculative verification could round a GDN gate
differently from ordinary decoding, causing their recurrent states to differ.
The correction aligns verification and accepted-state/radix-boundary recovery
when packed decode and verification both use Triton. It preserves the
existing behavior of mixed backends, KDA, and alternate-device paths.
**Flash-Next NVFP4/native MTP:** its FlashInfer/WY path is unchanged and passed
the same runtime regressions.

We could not reproduce the reported failure on the live runtime. Four focused
SM120 GPU tests did reproduce the underlying numerical mismatch before the
correction. The final fix passed:

- 25 GDN GPU tests and 14 dispatcher/policy CPU tests with 32 subtests;
  adjacent KDA/stride coverage also passed during development.
- Three sequential reviews, with review findings addressed and no remaining
  correctness findings in the final review.
- Both profiles' structured-output and parallel-tool smoke checks, exact
  READY from approximately 64K prefill, all three needles in one approximately
  490K prompt, and 1,024-token C1/C4 decode.
- Identical restart restoration of 489,856 NIXL tokens with all three needles
  correct on both profiles. Context, full KV pools, and CUDA graphs were retained.

Launch settings and dependencies are unchanged. Full reasoning, the complete
tool suite, and vision were not repeated; existing performance tables retain
their original versions and measurements. These results establish the narrow
rounding correction, not every failure reported for speculative decoding.

## v2.3 — Flash-Next FR-Spec

Released September 6, 2026.

**Flash-Next NVFP4 with native NEXTN MTP:** FR-Spec reduces draft-head work
by scoring a 65,536-token subset. The target head, full target vocabulary,
verification, and acceptance policy are unchanged.

- Adds an FR-Spec launcher, token map, map manifest, and deterministic map builder.
- Keeps 524,288-token context, 824,384 KV tokens, four concurrent requests,
  24 Mamba slots, CUDA graphs, and 32 GiB HiCache/NIXL.
- Includes the token-map hash in the persistent-cache identity.
- Uses the same SGLang executable, kernels, and dependencies as v2.1.2.
- Leaves the supported 27B FP8/DFlash2 profile unchanged.

Credit: [gabrielolympie/sglang-flashnext-sm120](https://github.com/gabrielolympie/sglang-flashnext-sm120)
for the Flash-Next reduced draft-vocabulary optimization. The Pennyroyal map
was generated from runtime source, excluding evaluation cases and retaining
all special tokens. [PROVENANCE.md](PROVENANCE.md#v23-fr-spec-provenance)
records the source revision and map hashes.

Tests covered Flash-Next reasoning, tools, vision, agent workflows, long
context, and NIXL persistence. Both profiles passed startup, prefill,
single/concurrent decode, and restart-restoration checks. Full 27B
reasoning/tool tests were not repeated; its runtime and launcher are unchanged.

See [RESULTS.md](RESULTS.md#pennyroyal-v23--flash-next-fr-spec) for the measured
speed increase and [LIMITATIONS.md](LIMITATIONS.md#v23-validation-scope)
for the test scope.

## Version 2.1.2: maintenance only

Version 2.1.2 contains **two correctness fixes, no new features, and no new
performance claims**. Launch settings, dependency versions, and existing
performance tables are unchanged.

| Upstream PR | Models affected | What was wrong in normal terms | What changed |
|---|---|---|---|
| [#37962](https://github.com/sgl-project/sglang/pull/37962) | **Both 27B FP8/DFlash2 and Flash-Next NVFP4/native MTP.** | Grammar-constrained sampling could run an unnecessary token-ID synchronization even with only one GPU in the selected group. Its first NCCL operation could allocate GPU memory late, after model/cache allocation had settled. | Skip synchronization for a one-rank group. Preserve the selected TP/attention-TP group and normal multi-rank MIN behavior. Construction reads coordinator metadata so mocked tests do not need an initialized distributed process group. |
| [#37408](https://github.com/sgl-project/sglang/pull/37408) | **Both profiles when streaming with the Qwen3 Coder tool parser.** | Whitespace between tool calls could be emitted as ordinary content before pending JSON argument fragments, breaking tool-call framing in affected clients. | Hold post-tool separator whitespace until the next tag or genuine prose resolves it. Preserve real prose and word spaces instead of globally dropping whitespace. |

These are adapted local corrections, not claims that the upstream PR heads
were cherry-picked verbatim. Both PRs were open when checked on 2026-09-05:
`#37962@a0c2ba07ef31`, `#37408@b4e45091db2c`.

The source history adds `e2c6f4a4f8` and `836206a0ad`. The first also tried the
separate #37448 graph-lifetime correction; the second fully reverted that
trial after its memory cost was rejected. **#37448 is not included in the
released runtime behavior.** The net source diff from v2.1.1 changes only
the sampler, Qwen3 Coder parser, and their focused tests.

Validation for this maintenance release:

- Exact-base tests reproduced both defects before correction.
- Sampler coverage: 117 CPU tests and 27 subtests passed; 16 ROCm-only tests
  skipped. Parser coverage: 220 tests and 20 subtests passed; 15 unrelated
  DeepSeek tokenizer cases excluded because their offline fixtures were
  unavailable.
- Two fresh sequential adversarial reviews completed. The final
  sampler/parser subset had no material findings.
- Both profiles passed streaming/non-streaming JSON-schema checks with greedy
  and sampled output, ordinary warmups, and incremental two/four parallel-tool
  checks for IDs, names, JSON arguments, and separator ordering.
- Both profiles passed ordinary short/long prefill, one three-needle long
  prompt, single-request and four-request decode, and actual NIXL restart
  restoration. Original graph coverage and cache capacity were retained.

The runtime checks used the identified 27B FP8 alternative and a compatible
Flash-Next ModelOpt NVFP4 artifact, not a new Radix checkpoint campaign. Full
reasoning, vision, the complete 30-case tool suite, external translators, and
multi-GPU execution were not rerun. Arbitrary prose/tool coalescing in an
external translator is not claimed fixed or qualified. This release does not
replace or refresh the historical performance results.

## Version 2.1.1: sampling and cache-restore correctness

Version 2.1.1 keeps both qualified launch shapes unchanged and adds two fixes.
Their model impact is intentionally explicit:

| Commit | Models affected | What was wrong in normal terms | What changed |
|---|---|---|---|
| `0e5d8e3793` | **Qwen3.8-27B with DFlash2 only.** Flash-Next does not use DFlash2. | DFlash2 verifies several proposed tokens at once. Accumulated additive sampling penalties—such as presence/frequency penalties and minimum-new-token EOS suppression—were read from an obsolete field, so the verify block could incorrectly skip them. | Verification now applies the real accumulated additive penalty to every token position in the proposed block and does not take the no-adjustment fast path while that penalty is active. This adapts open SGLang PR [#33869](https://github.com/sgl-project/sglang/pull/33869). |
| `fb1216c6c4` | **Both Qwen3.8-27B/DFlash2 and Flash-Next.** They share HiCache kernel transfers, page-first pools, overlap scheduling, and NIXL persistence. | A cache page could be restored on the HiCache copy stream while an earlier model forward pass was still writing that same GPU page. In addition, TVM-FFI JIT copy kernels did not automatically follow the torch transfer stream, so adding only a torch-stream fence did not cover every selected Penny path. The rare result could be a silently damaged restored prefix. | H2D load-back now waits behind the model forward stream. Kernel-backend D2H and H2D JIT copies are explicitly bound to the intended torch transfer stream, and the previous TVM-FFI per-thread stream is restored afterward so unrelated JIT work does not inherit the HiCache stream. This completes merged SGLang PR [#36738](https://github.com/sgl-project/sglang/pull/36738) for Penny's active JIT paths while replacing the needed portion of closed PR [#36572](https://github.com/sgl-project/sglang/pull/36572). |

Focused validation included 23 DFlash tests, 8 direct GPU HiCache stream/race
tests, 73 broader hybrid/NIXL tests with 2 skips, and 94 unified-cache
load-back tests. Three sequential adversarial reviews found no material issue.
Both supported models then completed ordinary 64K prefill, one 490K
three-needle prefill, one 1,024-token decode, four simultaneous 1,024-token
decodes, and post-restart NIXL restoration. Each restart restored 489,856
tokens and retained all three exact needles. The final Flash-Next canonical
namespace was separately seeded and verified across a restart.

## Version 2.1.0: bounded upstream correctness sync

Version 2.1 retains the qualified launch shapes and adds three source commits:

| Commit | Upstream relationship | Function and evidence |
|---|---|---|
| `8de07a058f` | Adapted from merged PR [#36806](https://github.com/sgl-project/sglang/pull/36806) | Replaces the family-wide SM12x QSA gate with exact SM120 detection, excluding SM121/GB10 while leaving RTX PRO 6000 behavior unchanged. Exact-capability and resolver tests cover SM100, SM120, and other SM12x. |
| `23e51dddcb` | Adapts merged PR [#35821](https://github.com/sgl-project/sglang/pull/35821) | Skips empty Mamba radix checkpoints instead of inserting a stale ghost node, and bounds interval-track selection to accepted speculative tokens. Penny's fused CUDA kernel and KDA path receive the same correction. |
| `1ba0b2a1b5` | Local test maintenance | Updates QSA hybrid test doubles for the existing RecoverSSM constructor contract; no runtime behavior change. |

Focused validation: 72 QSA/Mamba/CUDA tests passed. Flash-Next retained its
824,384-token FP8 target/native-MTP pools, 24 Mamba slots, recovery graphs,
73,664-token prefix reuse, and post-restart NIXL restoration. The 27B
DFlash2 launcher retained 1,118,784-token FP8 target/draft pools, fused KV
materialization, graph capture, and 73,664-token prefix reuse. No CUDA errors
or retractions were observed. Full reasoning/tool suites were not rerun.

## 2026-08-24: Qwen3.8-27B/DFlash2 dated release

Tag: `qwen38-dflash2-pro6000-20260824`.

That release established the 27B architecture, DFlash2 performance, XQA target
verification, request-span measurement, and HiCache/NIXL persistence later
carried into the unified runtime. Its seven source commits were:

| Dated-release commit | Function | Current lineage |
|---|---|---|
| `560f06a94e` | independent target/draft Hugging Face overrides | represented by current `a8c4404ef8`; project PR #35583 closed unmerged |
| `b74d971054` | preserve draftless custom speculative hooks | represented by current `94f362d1f2` |
| `5b06cf9f42` | pass fingerprinted host compiler to NVCC | represented by current `512a95e329`; project PR #35584 open |
| `e9971ac6eb` | queue/prefill/post-prefill/forward elapsed spans | represented by current `730d244a08` |
| `ba600c682a` | Mooncake hybrid-I/O experiment | obsolete; Mooncake was rejected and is not in the active deployment |
| `2e79cdc030` | XQA packed mask for fixed-width speculative verification | represented by current `0f159cd545` |
| `8e197ed3af` | NIXL bounce-transfer and overlapping-registration corrections | split into current `8b786639e4` and `067c639c0a`; project PRs #36520/#36524 |

Core DFlash2 support was already upstream-derived: PR #35371 added local
convolution and the selector; PR #35496 added quantized target-`lm_head`
selection; PR #35663 added the Qwen3.8-27B recipe. The selected target's
`lm_head` is BF16, so #35496 is present but not the measured fast path.

The dated release preserved the controlled performance, reasoning,
long-context, and real-agentic evidence documented in
[RESULTS.md](RESULTS.md).

## 2026-08-27: unified runtime and Flash-Next

Tag: `sglang-rtxpro6000-20260827`.

The branch moved to the current upstream integration base, carried the required
27B behavior forward, and added day-one Flash-Next/Qwen4, QSA, native MTP,
RecoverSSM, complete hybrid-state persistence, and three-axis fused mRoPE.

### Ordered active runtime changes

| Local commit | Disposition / upstream relationship | Affected path | Why and focused evidence |
|---|---|---|---|
| `7e4c212f7d` | Adapted import from open PR [#36497](https://github.com/sgl-project/sglang/pull/36497) | Flash-Next/Qwen4, QSA, PLE, native MTP, HC | Day-zero model implementation. Imported QSA, HC, PLE, MTP, memory-pool and model tests; full Flash-Next qualification. |
| `c1da0eef56` | Local bounded SM120 wrapper enablement | Flash-Next QSA decode | Routes SM120 into FlashInfer's page-aligned QSA wrapper, which resolves to XQA on SM12x; focused dispatch tests plus live decode. This does not enable TRTLLM-Gen. |
| `8de07a058f` | Adapted from merged Qwen4 integration PR [#36806](https://github.com/sgl-project/sglang/pull/36806) | Flash-Next QSA decode architecture gate | Narrows the wrapper route to exact SM120 and excludes SM121/GB10; focused capability/resolver matrix and unchanged RTX PRO 6000 runtime. |
| `a8c4404ef8` | Local runtime version; related project PR [#35583](https://github.com/sgl-project/sglang/pull/35583) closed unmerged | All speculative draft config loading; needed by 27B DFlash2 | Target and draft need independent Hugging Face overrides. `test_draft_model_override_args.py`. |
| `94f362d1f2` | Local follow-up | Draftless custom speculation hooks | Preserves algorithm hooks when no draft checkpoint exists; covered by Flash-Next NEXTN startup/smoke, with no dedicated commit-local test. |
| `512a95e329` | Local runtime version; open project PR [#35584](https://github.com/sgl-project/sglang/pull/35584) | Native JIT build | Passes fingerprinted `CXX` to NVCC `-ccbin`; JIT cache/toolchain regression. |
| `730d244a08` | Local observability | All requests | Adds queue, initial-prefill, post-prefill, and total-forward spans; request-time-stat unit tests and agentic analysis. No kernel behavior change. |
| `0f159cd545` | Local bounded SM120 correction | 27B DFlash2 fixed-width target verify | Supplies XQA packed causal mask through CUDA-graph metadata; graph metadata tests and 1x/4x DFlash2 runs. |
| `8b786639e4` | Local runtime version; open project PR [#36520](https://github.com/sgl-project/sglang/pull/36520) has refined head | NIXL FILE path registration | Prevents overlapping backup/prefetch contexts from reusing active device IDs; allocator invariant, concurrent and nested-registration tests. |
| `067c639c0a` | Local runtime version; open project PR [#36524](https://github.com/sgl-project/sglang/pull/36524) has refined head | NIXL hybrid bounce transfers | Chunks sidecar transfers at staging capacity and validates contiguous result prefixes; get/set, malformed-vector, zero-copy and real POSIX tests. |
| `37a163406f` | Local reconciliation of PR #36497 with then-current main | Flash-Next imported surface | Preserves current runtime context, Mamba validation, Hopper GEMV and ratio-3 GDN behavior; adapted focused tests and repository format checks. |
| `22161283b6` | Local day-zero integration correction | Qwen4 native MTP | Reads the moved parallel configuration leaf through `.config`; model unit regression and successful native-MTP boot. |
| `95da38fb3b` | Local unit-scale fix; overlaps only part of broader open PR [#36644](https://github.com/sgl-project/sglang/pull/36644) | Flash-Next FP8 QSA sparse prefill | Dequantizes active FP8 tiles before Triton sparse attention; QSA numerical test plus exact 64K/490K runs. It is not the calibrated-scale PR. |
| `280825c3e2` | Adapted from open PR [#30967](https://github.com/sgl-project/sglang/pull/30967) with Penny Qwen4/SM120 integration | Flash-Next GDN MTP state | Removes intermediate speculative state and enables narrow SM120 WY output/recovery. 43 focused CPU tests, 149 skips, 34 subtests, and four direct SM120 parity/graph tests. |
| `516e42a2ee` | Local persistence integration | Flash-Next Qwen4 PLE + GDN HiCache | Persists all PLE state siblings with Mamba state. Transfer, load-timing and NIXL storage tests plus restart restore. |
| `e1a1572743` | Local persistence correction | Mixed-size PLE/Mamba NIXL bounce I/O | Aligns mixed state components to logical page boundaries; NIXL storage regressions and live restore. |
| `bcd51eeb0e` | Local ordering correction | PLE ngram state restore | Restores PLE ngram state before the next use; Mamba/PLE unit regression and restart continuation. |
| `1787f88569` | Local ordering correction | Deferred Mamba copy-on-write after HiCache load | Prevents COW from observing pre-load state; unit regression and long prefix-reuse continuation. |
| `7b5cfb728d` | Local persistence integration | Flash-Next compressed QSA index keys | Adds QSA side pool to hybrid persistence; focused pool-host unit tests and 490K restart/needle evidence. |
| `64ecd64924` | Integrated open PR [#35744](https://github.com/sgl-project/sglang/pull/35744) | Qwen3.5/3.8 multimodal fused QK RMSNorm+RoPE | Applies all three mRoPE axes instead of silently using temporal only. Extensive fused-kernel numerical/contract tests and real Flash-Next/27B vision validation. |
| `23e51dddcb` | Adapted from merged PR [#35821](https://github.com/sgl-project/sglang/pull/35821) | Mamba radix finish and speculative accepted-state tracking | Prevents zero-length ghost nodes and carries the accepted-step clamp into Penny's eager, fused CUDA, and KDA paths; CPU ghost-node and CUDA boundary parity tests. |
| `1ba0b2a1b5` | Local test maintenance | QSA hybrid test fixtures | Models the existing RecoverSSM constructor field in test doubles; completes the 72-test focused suite with no runtime change. |
| `0e5d8e3793` | Adapts open PR [#33869](https://github.com/sgl-project/sglang/pull/33869) | 27B DFlash2 target verification and accumulated sampling penalties | Applies `acc_additive_penalties` across every flattened verify token and disables the no-adjustment predicate while the accumulated penalty is active; exact-base red/green tests plus ordinary penalized 27B generation. |
| `fb1216c6c4` | Completes merged PR [#36738](https://github.com/sgl-project/sglang/pull/36738) for Penny's JIT paths; replaces the required scoped behavior from closed PR [#36572](https://github.com/sgl-project/sglang/pull/36572) | Shared HiCache D2H/H2D transfer streams and load-back ordering | Binds kernel-backend TVM-FFI transfers to the current torch stream with restoration on exit, then fences H2D load-back behind the forward stream. Direct GPU race tests and two-profile NIXL restart restoration cover the selected paths. |
| `e2c6f4a4f8` | Adapts PRs [#37962](https://github.com/sgl-project/sglang/pull/37962) and [#37408](https://github.com/sgl-project/sglang/pull/37408) | One-rank sampler synchronization and Qwen3 Coder streaming separators | Exact-base red/green tests, sequential review, and both-profile API/decode/prefill/restore regressions. This commit also contains a graph-lifetime trial, fully reverted by the next commit. |
| `836206a0ad` | Local disposition of PR [#37448](https://github.com/sgl-project/sglang/pull/37448) | Restores pre-existing graph behavior and tests | Reverts the rejected graph-lifetime trial exactly to the v2.1.1 base, leaving only the two maintenance corrections above. Original launch shapes were requalified. |
| `739aff3dc5` | Adapts PR [#36014](https://github.com/sgl-project/sglang/pull/36014) | Paired Triton GDN verification and accepted-state recovery | Aligns beta rounding with packed decode, including recovery and ReplaySSM propagation, while preserving mixed-backend contracts. Focused GPU reproduction, final review, and both-profile runtime/NIXL regressions passed. |
| `9d60890c9e` | Adapts #37786 | Flash-Next QSA short extensions | Bounds padded compression reads while preserving real-index validation. |
| `2bac74119f` | Adapts #38209 | Flash-Next QSA prefill | Reuses row preparation and scratch space and packs compressed keys. |
| `21b1bdb0f7` | Adapts #36811/#38308/#38290 | Flash-Next MoE routing | Removes zero-bias allocation and fences input reads behind GPU dependencies. |
| `2c41489fbe` | Adapts #35255 | Shared request lifecycle | Cleans up dispatched work after disconnects while preserving cancellation ownership. |
| `acd23bbe1f` | Local correction informed by #38105/#38338 | Chat reasoning-effort precedence | Explicit Chat values win; absent defaults and Responses semantics stay unchanged. |
| `dba83fad2a` | Adapts #38624 | Shared Qwen3 Coder tool parser | Requires valid wrappers/names and preserves rejected markup as ordinary text. |
| `7f3c4bf488` | Local parser refinement | Nested rejected markup | Keeps nested rejected bodies literal without losing mixed-wrapper text. |
| `4aaf531caf` | Local lifecycle refinement | Pending and parallel request cancellation | Defers abort until dispatch and tracks generated parallel request IDs. |

## PRs opened by this project

Status and head commits were queried directly from GitHub on 2026-08-27.

| PR | Status | Verified head | Runtime relationship |
|---|---|---|---|
| [#36520](https://github.com/sgl-project/sglang/pull/36520) — isolate overlapping NIXL path registrations | Open, ready for review | `514d25770569256733a989ec260980744382b68d` | Refined upstream form of local `8b786639e4` |
| [#36524](https://github.com/sgl-project/sglang/pull/36524) — bound NIXL hybrid bounce transfers | Open, ready for review | `e5b4a8efeade7ed21060cb968518d93f6984f2ba` | Refined upstream form of local `067c639c0a` |
| [#35584](https://github.com/sgl-project/sglang/pull/35584) — pin NVCC host compiler | Open, ready for review | `4afec645d024d29b66fca388eec7dde4272185c1` | Upstream form of local `512a95e329` |
| [#35583](https://github.com/sgl-project/sglang/pull/35583) — independent draft config overrides | Closed, unmerged | `133cd746fd1786af3b04653fd7790181c3b69394` | Related to local `a8c4404ef8`; runtime still needs the behavior |
| [#35586](https://github.com/sgl-project/sglang/pull/35586) — ragged-verify mRoPE | Closed, unmerged | `6cd30404c587981b9a8975ead0ae0dbc16a7bb47` | Transient DSpARK/ragged work; deliberately absent from this runtime |

## Other relevant upstream work

| PR | Status / head on 2026-08-27 | Use here |
|---|---|---|
| [#30967](https://github.com/sgl-project/sglang/pull/30967) RecoverSSM | Open; `71c5de2e74c8e9b048bb62ab9cdadedb8ea83100` | Architectural basis adapted by `280825c3e2` |
| [#35744](https://github.com/sgl-project/sglang/pull/35744) fused mRoPE | Open; `9b2e053ce0d203b368e68e915667295aea24df32` | Integrated by `64ecd64924` |
| [#36497](https://github.com/sgl-project/sglang/pull/36497) Flash-Next | Open; `7c66045d71f067c1c5da2b85baad3c47d9a19cb7` | Day-zero import and local reconciliation; its SM100-only QSA throughput statement is not attributed to SM120 |
| [#36644](https://github.com/sgl-project/sglang/pull/36644) FP8 QSA scales | Open; `67f705c55e30324f047decf773b0b82d04e1ecb0` | Broader than active unit-scale correction; not integrated |
| [#35821](https://github.com/sgl-project/sglang/pull/35821) Mamba radix ghost node / track bound | Merged to Qwen optimization lineage; `b81d082abb5caec5d43a731a19b2bb898e93e3b0` | Adapted by `23e51dddcb` across Penny's additional fused/KDA paths |
| [#36806](https://github.com/sgl-project/sglang/pull/36806) exact SM120 QSA route | Merged to `qwen4-main-squashed`; `99c9362e6685db579c469f6e0e566b08827b3477` | Adapted by `8de07a058f` |
| [#35371](https://github.com/sgl-project/sglang/pull/35371) DFlash2 local convolution/selector | Merged 2026-08-19; `e5a3e4d30fa7abda95bafd2d697f9f9c48566114` | Already in integration base; core 27B DFlash2 path |
| [#35496](https://github.com/sgl-project/sglang/pull/35496) quantized DFlash2 target head | Merged 2026-08-20; `1bb02535dcb0ab03d399fd25e1595076b1db409d` | Present in base; inactive for the BF16 target `lm_head` |
| [#35663](https://github.com/sgl-project/sglang/pull/35663) Qwen3.8-27B DFlash2 recipe | Merged 2026-08-20; `34f4be339b122bac9783ea44a23097eab31ea064` | Upstream recipe lineage |

## Deliberate exclusions

Earlier DSpARK compact-ragged experiments, Mooncake code/configuration, rejected
quantized-cache experiments, private launchers, model files, raw journals, and
machine-local system service wiring are not part of this release. Historical
source remains available through older tags rather than being copied into the
current branch.
