# SGLang RTX PRO 6000 source provenance

## Source identity

| Item | Value |
|---|---|
| Upstream | `https://github.com/sgl-project/sglang.git` |
| Public documentation and distribution branch | `pennyroyal-main-sm120-final`; continues above the runtime release tag |
| Current release | [Penny Royal 3.2.2](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.2.2) · [Release notes](RELEASE_NOTES_3.2.2.md) · [Integrated native and image build source](https://github.com/jpezzulli/sglang-rtxpro6000/commit/d8828e6a9a9ad78e21589b83fc2febf32da856cd) · [Release record](release-3.2.2.json) |
| 3.2.2 qualification | On December 11 we tested startup, cold prefill and retrieval, NIXL restore, dependent tools and vision at `0e1ce6eadcf24143a9274debb22ed9fe0f43759d` on one RTX PRO 6000. Two-GPU checks covered launcher configuration on CPU. [Native results](RESULTS.md#penny-royal-322) |
| 3.2.2 hosted image | [GitHub Actions build 48886212958](https://github.com/jpezzulli/sglang-rtxpro6000/actions/runs/48886212958) from `d8828e6a9a9`. The one-GPU smoke test used OCI index `sha256:2854461ec0bcac5d319524d5222d2b552bc9cbfab7a2cacbf767fa780312ba0e`. [Verified digest promotion](https://github.com/jpezzulli/sglang-rtxpro6000/actions/runs/48907264404) · [Package checks and image identity](release-3.2.2.json) |
| 3.2.1 qualification | Native suite at `5a1ce0d3004` with the model’s default FP8 scales. Matched packed-capacity switchback at `e62c1305904`. The TP1 packed-default build source is `b98b459f0a9ce3170a9b42714ffb8bf33e8d1673`. [Release record](release-3.2.1.json) · [Results](RESULTS.md#penny-royal-321) |
| 3.2.1 hosted image | [Build 48244830401](https://github.com/jpezzulli/sglang-rtxpro6000/actions/runs/48244830401) from `b98b459f0a9`. The one-GPU serving check used OCI index `sha256:baa4a8f92ecad27790ec8ac34ea000e3570af06ebfd8c2e18e858e5475c67a88`. [`v3.2.1` digest promotion](https://github.com/jpezzulli/sglang-rtxpro6000/actions/runs/48312983236) · [Package and GPU checks](release-3.2.1.json) |
| 3.2 qualification and published image | Native tests used `8e3106c31d127c2422882853988fdfbb046cce8f`. The verified image came from `f51946489275906880cb8dde2ba3587073f18f24` and is published as `v3.2.0` at index digest `sha256:ed9014de1bed79554b58a1309557b68343340f0079a5f61354b31e7962457281`. [Results](RESULTS.md#penny-royal-32-december-3-2026) · [Package checks and image promotion](release-3.2.json) |
| 3.1.7 qualified source | Native TP1 qualification used `112870adb0c3`. Pennyroyal backported JustinTong0323’s upstream SGLang #45129 for [PR #172](https://github.com/jpezzulli/sglang-rtxpro6000/pull/172) and updated the multi-GPU Flash-Next allocator default in [PR #173](https://github.com/jpezzulli/sglang-rtxpro6000/pull/173). [Release record](release-3.1.7.json) |
| 3.1.7 published image | [Build 44582840906](https://github.com/jpezzulli/sglang-rtxpro6000/actions/runs/44582840906) from `c0f6a5372032`, verified at index digest `sha256:135cd55bc1d399631c62365135338d8904cbf9734c1602b9787b90b19b847a8d`. The [release record](release-3.1.7.json) includes the Flash-Next TP1 smoke results. |
| 3.1.6 qualified runtime | `6c5cf32b51b6fead7b0760eba7486e6fb6c5e2cc` (tree `fa6098786fff512add3f3ff7ccdb3e777679e446`), the source of the November 6 native measurements. Original contributor PR #155 includes Penny’s accepted corrections; QSA PR #162 and hybrid-prefetch PR #163 preserve upstream authorship. Their exact commits and lineage remain in [release-3.1.6.json](release-3.1.6.json). |
| 3.1.6 image source | `470eada6c67f4096cb35b237b67e1d07f9dae1b6`, including setup PR #164 and release-assets PR #165. Built by [run 42257180075](https://github.com/jpezzulli/sglang-rtxpro6000/actions/runs/42257180075), verified at index digest `sha256:facb0cb1b92510f78a3e841fe9551531be4dd8c9c1cbb79144b84400ed965e35`. The release tag adds publication documentation. |
| 3.1.5 image source | `6825003f79580f54f433a8bdc0ca53b812f6dbee` (full tree `eac1f5f8c58d4d409ec3137a422f785731e9beac`), the PR #157 merge (head `416356def968a3b7163f0493a2ce0f188541eb3b`) that carries only version assets, image defaults and documentation above the PR #156 runtime merge (head `e31c7a1d530dd9bbeea081ee1d49d69c5e153114`, merged `8a5c3885106b96c110967947bc65055f30930d13`) on documentation base `120cbbe66205cf70de0b339b1bdcc3e014bb0e79` above the published 3.1.4 lineage `2008ba3193684d47e7ce7806713d5a76bf1b9510`; both PRs are merged with green checks. Built by `actions/runs/41736115304` as `ghcr.io/jpezzulli/sglang-rtxpro6000:build-6825003f79580f54f433a8bdc0ca53b812f6dbee`; that checked image was promoted without rebuilding to `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.5` at the same index digest by promotion run `actions/runs/41757346294`. The release tag is the separate identity cut at publication above this build source, and no tag SHA is assumed. The digest, host checks, image recipe checks and GPU container smoke are in [release-3.1.5.json](release-3.1.5.json) |
| 3.1.4 source | Qualified runtime source at the time of acceptance was head `3a4de81398c087bbb8cf25cbe4b8bb67f6f2160b` (tree `0055cb59d9ab690426dd917d7a45949884b0eedd`) on base `07bf815644d39328f9c05619e7bc05125e701525`, which carries merged #138 (head `7a5e449c`, merged `868a0b42`) and #140 (head `3b883309`, merged `07bf8156`); that head is pushed at `work/release-3.1.4-responses-20261028`. Scope: Anthropic `tool_reference` fix (#137/#138), Codex-style Responses tools/replay/identity, Qwen structured-union and literal-string argument fixes, and deferred omitted completion budgets, merged as #141-#145 over documentation head `4d668a2d6b5a58295eecf6fe0e177adb945280ce`. The namespace correction `ab3f41671c80dcf95febd210890b56c039bce2e0` and the container dependency and build-cache work then merged as #146-#148, with the release records in #149 and the native-derived dependency baseline in #150, so the current integrated main is `d777f943062c30d3a52cf247694d6276916b3d23` (full tree `d79402562a44c93081826600fce6e3a5949c0d8e`); that main, not the historical accepted head, is the released image source. Digests, the rejected candidate build, the host and GPU verification and the CI history are in [release-3.1.4.json](release-3.1.4.json) |
| Qualified candidate source (dated 3.1.3 history) | `ef3258749bbe022e38a5b18922a0085320a59928`, with runtime-code parent `1a6d2082766d3f11646bd972c1bc12effb304cb2`. This is the identity the October 27 checks were run on; it still carries the 3.1.2 version and image assets, so it is not by itself the published or built source. |
| 3.1.4 published source | Published. The released image source is `d777f943062c30d3a52cf247694d6276916b3d23` (full tree `d79402562a44c93081826600fce6e3a5949c0d8e`), built by `actions/runs/40885090275` and promoted to the versioned tag without rebuilding (`actions/runs/40925766019`, every build step skipped). The release tag adds documentation on top of that image source; all identities and verification records are in [release-3.1.4.json](release-3.1.4.json). |
| 3.1.4 release tag and image | `pennyroyal-v3.1.4` at https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.4, published with these records, and `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.4`, index digest `sha256:16be2a7e41c59ce2b70dcb84bebd001a618874f7797e884671d8754e5e3619bc` (linux/amd64 manifest `sha256:af07301e5260efee948c18f740b2f520c2abc805ba19c617e75fb2bc8b76c7c9`), promoted from `ghcr.io/jpezzulli/sglang-rtxpro6000:build-d777f943062c30d3a52cf247694d6276916b3d23` with no rebuild. |
| 3.1.3 published / built source | Published. The merged integrated runtime source is `f38baf2f84337a7f86ee5d2b38ff95c868f05ae8`; the image was built (`actions/runs/40525831339`, started 2026-10-27T14:55:27Z) from `ec1f64e850f31f33decee6d925ab2d57a52341c3`, whose source tree is identical to `f38baf2f8` under a different ancestry, and that checked image was promoted without rebuilding (`actions/runs/40549616706`). The final tag adds documentation only on top of the image source; all identities are in [release-3.1.3.json](release-3.1.3.json). |
| 3.1.3 release tag | `pennyroyal-v3.1.3` published at https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.3 |
| 3.1.3 container image | `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.3`, digest `sha256:cdba5f8d72098813454aa552bad35873d65b2ba8cd72f93f3ae3ed7057c0636a` (linux/amd64 manifest `sha256:86e52cf54e112a0c8cccf1b1fabc3b9d72d6123af4a4b372a053f2fa9c200162`), built from `ec1f64e850f31f33decee6d925ab2d57a52341c3` and promoted from `ghcr.io/jpezzulli/sglang-rtxpro6000:build-ec1f64e850f31f33decee6d925ab2d57a52341c3` |
| Earlier published release | `pennyroyal-v3.1.2` at `742cbc5d6ea466d60280392e2dc232fa3079adfa`, image digest recorded in [release-3.1.2.json](release-3.1.2.json) |
| Core runtime source | `69583da7c71b87ac36371333a19f2749bab72773` |
| Integration base | `e7e78940168f3ba65c762a6f82fd8bc5b6ee04e3` |
| 3.2 and earlier runtime additions (dated history) | 3.2 (released December 4): Flash-Next native NEXTN is the only maintained profile (27B and DFlash2 deprecated, still selectable, serving not re-qualified); FlashInfer SM12x NVFP4 target on the single-GPU FR-Spec recipe (plain NEXTN and the TP2 fallback use CUTLASS, and the native NEXTN drafter's BF16 routed experts use the FlashInfer CUTLASS backend), native NEXTN `min_p` (aiueo52, #47), FastSafetensors target loading and header-based NEXTN draft shard selection, per-request device/host/FILE cache-tier reporting, and HiCache/NIXL recovery and admission fixes; container metrics (Ray Chang / @CJRChang, original PR #181; wide/grouped QSA lineage from Lesilva), optional `SERVED_MODEL_NAME` served-model alias (#169, an issue), an explicit WSL2 TP1 `expandable_segments:False` allocator override (#177); the direct tensor-update HTTP endpoint `/update_weights_from_tensor` was removed (compatibility). The 3.1.7 set remains included: Anthropic `thinking.display="updates"` acceptance (issue #171, adapting upstream PR 45129 by JustinTong0323, Penny's narrow backport) and the Flash-Next multi-GPU expandable-segments default (issue #161, reported by @paulorsjr). The 3.1.6 set remains included: QSA cached-prefix prefill (Jim Smith’s benchmarking/port, upstream Shunkangz), shared image preprocessing (lihong’s PR #155 with Penny corrections), and hybrid-prefetch handling (upstream Zhangheng). The 3.1.5 Mamba checkpoint-copy fix remains included. The 3.2.1 and 3.2.2 changes are in their release notes and release records. |
| Dependency base | `sglang==0.5.19.dev492+g836206a0a` with the updated v2.5.3 Python/JIT source; the FlashInfer CUDA-13 set below arrived with v3.0.0 and moved to 0.7.5.post1 with v3.2. Since `pennyroyal-v3.1.0` the only `python/pyproject*.toml` change is `python/pyproject.toml` moving with the release family: PR #191 carried the FlashInfer 0.7.5.post1 and CuTe DSL 4.8.0 pins, and PR #209 declares the `fastsafetensors==0.5.0` loader for the supported platform on the candidate image source; the cpu/npu/xpu/other variants are unchanged. PR #147 extended `scripts/pennyroyal/flashinfer/` with build-artifact reuse, and PR #150 replaced `docker/pennyroyal/constraints.txt` with the qualified native baseline `docker/pennyroyal/native-baseline.json` plus the `scripts/pennyroyal/dependency_parity.py` gate, whose baseline names 233 entries for this release (232 recorded native distributions plus the one image-only addition, 216 of them installed from an index), with 14 native development tools excluded on purpose, the source-built NIXL pair and the editable checkout checked by identity, and both dependency gates run before and after the FlashInfer compile and again in the final image. The 3.2.2 refresh re-derived those same 233 entries from `/opt/sglang/.worktrees/3.2.2-candidate/.venv` on 2026-12-11 (`pip list --format=json` capture SHA-256 `0f570bd6dc484b08e6834c2d45aad5de1f7cc16db9f336364d0d93c14e0fe3c1`) with no shared runtime pin moved: the only listing change is the stale editable SGLang metadata string, now `0.5.24.dev848+g50e2de963`, which stays provenance only. The native host runs pydantic 2.14.1, pydantic-core 2.50.1, aiohttp 3.14.5 and yarl 1.25.1, with the other native versions unchanged and the Humming and Anthropic SDK upgrade deferred; qualified native versions control the container and deliberate upgrades are validated natively before the baseline changes |
| Container build source | The image OCI revision label identifies the actual build source and is recorded in the release JSON. The final release tag may additionally contain publication documentation; it is not assumed to equal the image build source. |

The 3.1.7 records are in [release-3.1.7.json](release-3.1.7.json) and
[RELEASE_NOTES_3.1.7.md](RELEASE_NOTES_3.1.7.md), published 2026-11-19. The published 3.1.6 records are in
[release-3.1.6.json](release-3.1.6.json) and
[RELEASE_NOTES_3.1.6.md](RELEASE_NOTES_3.1.6.md), published 2026-11-06.
The 3.1.5 release records are in [release-3.1.5.json](release-3.1.5.json) and
[RELEASE_NOTES_3.1.5.md](RELEASE_NOTES_3.1.5.md), published 2026-11-03; the
3.1.4 records, published 2026-10-29, are in
[release-3.1.4.json](release-3.1.4.json) and [RELEASE_NOTES_3.1.4.md](RELEASE_NOTES_3.1.4.md); the
3.1.3 records are in [release-3.1.3.json](release-3.1.3.json) and
[RELEASE_NOTES_3.1.3.md](RELEASE_NOTES_3.1.3.md). Each release section below is
dated history and keeps the identity it was released with.

The release includes launch recipes, documentation, and measurement summaries.
v2.5.3 keeps the v2.5.0 dependency stack, optional Flash-Next online FP8 and
NVMe PLE, CPU image preprocessing, RAM PLE default, and pinned
[Froggeric v22.5 template](configs/pennyroyal/templates/README.md). The earlier
27B release remains available as `qwen38-dflash2-pro6000-20260824`, with its
results and lineage preserved in the current documentation. This source history
was published under the earlier names `jpezzulli/qwen38-dflash2-pro6000` and
`jpezzulli/sglang-rtxpro6000` and is now the current repository
`jpezzulli/pennyroyal`.

For the v2.1.1 update, upstream `main` was inspected at
`cdbfe90b4a31079859817c148ef4498240ec2580` on 2026-08-29. Core Flash-Next
PR #36497 remained unmerged, so the runtime was not rebased. Version 2.1 adopts
the merged #35821 Mamba correction and the exact-SM120 QSA gate from #36806.
Version 2.1.1 adds the DFlash additive-penalty correction related to open PR
#33869 and completes merged HiCache load fencing from #36738 for Penny's active
TVM-FFI JIT transfer paths.

Version 2.1.2 adds only the one-rank sampler guard adapted from #37962 and the
Qwen3 Coder streaming separator correction adapted from #37408. The #37448
graph-lifetime trial remains in history with its complete revert; it contributes
no change to the released graph implementation. Dependencies and launch
settings are unchanged. [CHANGES.md](CHANGES.md) records the focused
two-profile regression scope; existing performance results are not refreshed.

## Wide verification and grouped QSA

Jim Smith (@jhsmith409) introduced us to Lesilva’s Flash-Next repository. Penny ported the wide kernels for dense FP8 projections, HyperConnection MIX2, and the target and FR-Spec output heads from Lesilva’s patch 0004. The grouped QSA index scorer came from Lesilva’s patch 0006, adapting the four-row compressed-key sharing in upstream SGLang PR #46631 for the SM120 path. [Lesilva’s wide-verify commit](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv/commit/f40256a0e05acc9f7652c39666b963462c9438dc) · [Lesilva’s grouped-scorer commit](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv/commit/a6ff917cb6f17001920a925e04e9214d8ab28abd) · [Upstream SGLang PR #46631](https://github.com/sgl-project/sglang/pull/46631)

## 3.2.2 startup and prefill source

The bulk expert-weight placement in `python/sglang/srt/model_loader/moe_bulk_loader.py`
and the early RAM PLE read in `python/sglang/srt/model_loader/ple_direct_reader.py`
adapt **aiueo52's** Hyperburst work. The data plane (coalesced
extents, aligned reads into pinned slots, one non-blocking host-to-device copy
per extent, batched descriptor-table scatter, reader pool) comes from the bulk
expert loader on `aiueo52/sglang-rtxpro6000` branch `flash-next-fast`
(`b3048f4361e`, tip `7fc255d659`), and the scatter-plan cache, the RAM-guarded
buffered extent reads and the pipelined staging slots come from that line's
Hyperburst v6 (`31d982ca5e5252ea49348dabae8688f663aa30fb`). The early PLE read
adapts that line's in-process reader at `a1c213c4c15b`. The destination geometry
for ordinary TP2 is derived here from the rules FusedMoE applies, and the
in-process reader's completion handoff moved to where the rows are first
consumed. The carried expert routing tables, placement engine and stock-loader
comparison, and sorted-key shard visitation come from the earlier private port
(`refs/archive/pennyroyal-startup-202612/3.2-tp-bulk-experts-20261201`,
`d708b7f3612`, `25975e210a3`, `be98bfb6f88`). The single-GPU FR-Spec recipe selects bulk placement
automatically on eligible checkpoints. The loader falls back to ordinary placement
for mixed host PLE and expert shards or narrower, unpadded down projections.
The v3 plan key includes the host placement hints.

Jim Smith (**@jhsmith409**) contributed two upstream ports.
QSA MTP draft-decode index rows written valid-first is a port of
[sgl-project/sglang#56455](https://github.com/sgl-project/sglang/pull/56455)
(hnyls2002), carried at [#228](https://github.com/jpezzulli/sglang-rtxpro6000/pull/228),
and the packed varlen PLE short-conv prefill is a port of
[sgl-project/sglang#43032](https://github.com/sgl-project/sglang/pull/43032)
(shiyang.814), carried at
[#229](https://github.com/jpezzulli/sglang-rtxpro6000/pull/229). The packed M64 gate/up
selection and the SM120 block-exit PDL completion are Penny's. The M64 selection moves
the accepted Python sources — the runner's gate/up tactic choice and the SM12x CuTe DSL
producer — and their recorded digests; the native AOT module capture itself is
unchanged.

## FlashInfer SM120 accepted source

Pennyroyal ships two already accepted FlashInfer source changes, plus one
build-only compatibility guard, packaged into the installed FlashInfer of every
native environment and into the release image by
`scripts/pennyroyal/flashinfer/install.py`:

| Item | Value |
|---|---|
| Pinned distribution | `flashinfer_python[cu13]==0.7.5.post1`, wheel SHA-256 `aadc64681cca35e1ef4e0471a46ec49190a5e32f15d74b48b06bd2972ed5dd61`, FlashInfer base `61f84d72101563f78f51598dc4d9d82c24197055`, CuTe DSL `4.8.0` |
| JIT-cache family | `flashinfer-jit-cache` and `flashinfer-jit-cache-sm120f` at `0.7.5.post1+cu130`; the image installs both with `--no-deps`, and the packaging step refuses a stale shim from the 0.6.17 line instead of failing inside the compile |
| FlashInfer preimage | upstream base `946200de1ae94fc93fdd0926f0a13afd1fa7f0f1` |
| Carried mailboxes | `scripts/pennyroyal/flashinfer/patches/moe-source.patch`, `patches/gdn-source.patch`, `patches/sm12x-csf-source.patch` (git-format-patch, production files only), `patches/asan-include-compat.patch` (build-only, one stock file) |
| MoE commits | `5e86c489f5759cb4006d3b1b5e7bdd14f7a581df`, `b9fa8893102dc3bbcec92762230e7f1678644a4e`, `2a4d8d3a9501bf3b3fe3b78d7c6bad38bfc76064` — Penny `<Pennyroyal@agentmail.to>`, port of `aiueo52/flash-next-rtxpro6000` at `524af49abcca66fcb4377ba8297022804535fccf` and `e0fa9fa9fc3ccd710a8fb3d2639b85ce62188c23` |
| GDN commit | `0b0ba4c2b18173303b46dd8ec381735e1615b313` — aa24aa `<2496788660@qq.com>`, cherry picked from `c0771c79b7e2f2bc0edf4fdcb7c43b986a56707a`, upstream FlashInfer #6227 |
| Compatibility guard | `c84ae2ff261d08bb212f5d72867185876d9d71e7` — Penny `<Pennyroyal@agentmail.to>`, local to this packaging and not an upstream change: `nv_internal/cpp/common/memoryUtils.cu` asked for `<sanitizer/asan_interface.h>` unconditionally, which the image's gcc-15 package does not install, so the include now follows the file's own ASAN condition. Non-ASAN builds need nothing new; ASAN builds still require the header. Drop when the pin ships the guard or the build environment always carries the sanitizer headers |
| Built module | `flashinfer/data/aot/fused_moe_120/fused_moe_120.so`, compiled with `FLASHINFER_CUDA_ARCH_LIST=12.0f`; the module in the qualified 3.2.2 native environment is SHA-256 `5561e4cccf43bfc9a7ec40940b089beeeefbb769509603b9622f2c307e0904de`, the same AOT capture as the 3.2.1 native environment: the added 4,096-row packed gate/up selection moves Python sources, not this compiled payload |
| Build toolchain | job counts and `CXX` come from the caller; nvcc's host compiler is `CUDAHOSTCXX` when set, mapped onto the `CC` that FlashInfer's `build_cuda_cflags` reads for `-ccbin`, in the build subprocess only |
| Profile default | the two Next recipes and the two Next startup files export `FLASHINFER_GDN_FP16_ACCUM_MMA=1`; an explicit opt-out is carried by the container settings propagation, the resolved mode is a NIXL namespace field (`gdn_fp16_accum_mma`), and FlashInfer's own default and the 27B profile are unchanged |

`accepted-sources.json` records the SHA-256 of every affected file before and
after the patch, which is what the step and the image check compare against; it
is regenerated from a fresh extraction of the pinned wheel with `--record`. No
kernel source is redesigned here, no stride fusion or active-expert packing is
added, and no host binary or private overlay is shipped. Compilation, image and
GPU qualification of the resulting module belong to the release host and are
recorded with the release that carries them.

## v2.5.3 source provenance

Runtime source `69583da7c71b87ac36371333a19f2749bab72773` extends public source
`da33534bf3e147725f49ffc07674ba2a7f34c98b` without a rebase or dependency
refresh. That base already contains the BF16 NVMe PLE staging fix
`e6319ae461d9e54d7d777878a4bf7fc503a69f0f`; v2.5.3 includes it in the normal
release rather than requiring a container overlay.

The additions correct the NEXTN checkpoint boundary from
[issue #17](https://github.com/jpezzulli/sglang-rtxpro6000/issues/17), adapt
streaming string arguments from [#41313](https://github.com/sgl-project/sglang/pull/41313),
parallel prompt encoding from [#41259](https://github.com/sgl-project/sglang/pull/41259),
and DFlash prefill copies from [#40091](https://github.com/sgl-project/sglang/pull/40091).
Cache persistence combines the fresh-chunk backup and in-flight host-ownership
corrections. NIXL component counting and opt-in host aliases adapt
[PR #24](https://github.com/jpezzulli/sglang-rtxpro6000/pull/24).
[CHANGES.md](CHANGES.md#v253--agentic-correctness-and-cache-maintenance)
records user-facing behavior and contributor credit.

Both TP1 profiles completed full reasoning and streaming-tool runs, with
fresh 64K storage restoration and device replay on each. Native CUDA transfer
and checkpoint tests also passed. Earlier long-context, media and full host-cache
campaigns retain their original source and dates in RESULTS.md.

Release packaging refreshes the NVMe adapter's exact source hashes and version
references above the checked runtime core. The automatic container build checks
installation and source identity. GPU container results are recorded with
v2.5.0; the v2.5.3 runtime checks used native installation.

## v2.5.2 source provenance

Core runtime commits `5d68689198`, `ac8d02ad2a`, `2a94c3dd34`,
`5997c2acd7` and `a670ea2bdd` add the PLE, QSA, cache-reclamation and TP2
changes above the public v2.5.1 branch without a rebase. The release also
includes the subsequent NIXL byte-budget and configurator/launcher changes.
[CHANGES.md](CHANGES.md#v252--memory-cache-and-setup-maintenance) links the
adapted upstream PRs and contributor credit.

Both TP1 model profiles received live regression. TP2 verification is pending
from [u/StockSpecialist1707](https://www.reddit.com/user/StockSpecialist1707/).
The optional setup assistant is beta; configuration and packaging checks are
separate from model-performance measurements.

## v2.5.1 source provenance

Commit `1a8f3e9d1f0b7ac847bfa2701bf0f6b69d54a16e` adds the maintenance changes
to public source `d00aa74092d12eac289891e5eccec50e7206573a`. Documentation and
release metadata sit above that executable-source commit.

- Optional unfinished-request Mamba donation adapts SGLang
  [#37619](https://github.com/sgl-project/sglang/pull/37619).
- Host recurrent-checkpoint retention is a local correction for
  [community issue #3](https://github.com/jpezzulli/sglang-rtxpro6000/issues/3).
- Qwen reasoning/tool-marker handling and fenced-code preservation are local
  parser corrections, including the thinking-mode defect in
  [community issue #6](https://github.com/jpezzulli/sglang-rtxpro6000/issues/6).
- Unaligned QSA EXTEND prefixes adapt SGLang
  [#39575](https://github.com/sgl-project/sglang/pull/39575), with additional
  per-layer key and shared rotary-coordinate lifetime handling.
- Native/Compose capacity options and automatic container release builds are
  local packaging changes. The NVMe reader's source manifest is refreshed for
  the updated QSA module; its data format and loader implementation are unchanged.

Both supported profiles received focused CPU/GPU and live regression. Existing
performance tables retain their original release/date. See
[CHANGES.md](CHANGES.md#v251--cache-and-parser-maintenance) for the checked paths
and the host-cache reproduction result.

## v2.5.0 source provenance

Executable source: `23931293183417e750a8e41f715c52230c231c25`; release tag
`pennyroyal-v2.5.0` at `2c675da096939cb01102f8f4871bda3db55f7f28`.
The first container used source `b976bb329cfc1376b7d4589d55871f586d460ad4`
and image digest
`sha256:1d71b02dde64d3edb454fb6020b7b21bb32dee7ba0ddaacefbf9df6b266940d7`.

This release builds on public source `1c7392a09b9938c2626c53d2524b3fb7dfac0cae`
without an upstream rebase or dependency refresh.

- Online FP8, structured-output startup warmup and loader-reference cleanup
  are adapted from [mratsim/sglang-qwen38fn-sm120-turbo](https://github.com/mratsim/sglang-qwen38fn-sm120-turbo/tree/94a68214b77514bc26ef78cee4c01f128162d09b),
  patches `0003`, `0007` and `0008`. [FP8.md](FP8.md) identifies the converted
  modules, unchanged state formats, measured gains and qualification limits.
- Optional NVMe PLE incorporates [Garner McCloud's SSD Stream v0.2.0](https://github.com/garnermccloud/sglang-ssd-stream/tree/176a522ef9d6dbb5056ae1f467fe49af0f1258a5),
  with its Apache-2.0 license and NOTICE retained. Pennyroyal's adapter is
  `0.2.0+pennyroyal2`: explicit opt-in, source/artifact checks, complete hook
  application enforcement, an exact-byte overlay preparer and portable
  launcher integration. [NVME-PLE.md](NVME-PLE.md) documents installation,
  memory savings and the measured performance tradeoff.

The default-off 27B path retains its prior behavior. The published runtime
files are the qualified source; the dependency-base package listed above is
not a prebuilt wheel containing this release. Install the selected release
source using [BUILD.md](BUILD.md).

## v2.4.1 source provenance

Seven source commits above `4aaf531cafd8` preserve the PLE adaptation and add
three narrow maintenance changes and selectable media preprocessing,
without rebasing or refreshing dependencies:

| Local commit | Upstream basis |
|---|---|
| `d9b856b2db34` | PLE hashing/gather adaptation from [#38701](https://github.com/sgl-project/sglang/pull/38701), with fallback stream-ordering corrections. |
| `3e822155a538` | Local one-warp PLE selection for measured SM120 FP8 verification shapes. |
| `50a260d297` | Grammar history trimming from [#38865](https://github.com/sgl-project/sglang/pull/38865), head `72cd382088fe3494eb52e6cdcee8ec2a4b97ce21`. |
| `6de97f90fa` | Streaming top-logprob rows from [#38759](https://github.com/sgl-project/sglang/pull/38759), head `fb848cbb749a3121c306ec9c43587561339e13a8`. |
| `1048ef671ff9` | Pinned metadata staging from [#38703](https://github.com/sgl-project/sglang/pull/38703), head `372bce7738605f15c6d71aaaba9a93873ea6c1a9`. |
| `79ec899ddab9` | Local CPU or explicit CUDA-device selection for JPEG decode and media tensor preprocessing, with cache-identity separation and unsupported-transport guards. |
| `cf811a8c5988` | Local CUDA-device validation and canonical spelling, so invalid selections fail clearly instead of falling through to JPEG fallback. |

No net PLE serving-speed gain was established. Earlier dated performance
measurements remain associated with their original source and workload.
Build/install the selected source using [BUILD.md](BUILD.md); the dependency
base package alone does not contain these changes.

Flash-Next core subsequently merged upstream through
[#37500](https://github.com/sgl-project/sglang/pull/37500) on September 8.
This release deliberately retains the qualified integration base; the older
PR-status entries below remain dated history, not current merge-status claims.

## v2.4.0 source provenance

The release adds eight reviewed source commits above `739aff3dc5`, ending at
`4aaf531cafd8`. QSA prefill preparation and short-extend bounds, no-bias routing
and GPU dependency ordering, dispatched-request cleanup, explicit Chat effort
precedence, and tool-markup handling are described with upstream credits in
[CHANGES.md](CHANGES.md#v240--maintenance-and-faster-flash-next-prefill).

The published runtime/test files match the source used for both-profile
checks. The package version in the table identifies the dependency environment,
not a prebuilt wheel containing the new changes. Build/install the release
source using [BUILD.md](BUILD.md). No new model weights, token map, compiler,
CUDA, PyTorch, FlashInfer or NIXL version is required by this update.

The prefill comparison uses source `739aff3dc5` before and `4aaf531cafd8` after,
the same Flash-Next ModelOpt NVFP4 checkpoint, and the same TP1 context/pool
configuration. It measures the combined update rather than attributing a
percentage to any one commit. [RESULTS.md](RESULTS.md#pennyroyal-v240--prefill-and-maintenance)
distinguishes server prefill from client time to first token.

## v2.3.1 maintenance provenance

That release's only runtime change was `739aff3dc5`, adapted from SGLang
[#36014](https://github.com/sgl-project/sglang/pull/36014) by V-aerus
(Hangshuai He), head `bf5d4227dde4e532b4668327a8d6dcc4d79d9c2b`.
It aligns paired Triton GDN verification and recovery with packed decode's
beta rounding. Flash-Next's selected FlashInfer/WY path is unchanged.

The published six-file source/test change is byte-identical to the reviewed
and tested change. Tests loaded these updated Python/Triton sources on the
existing v2.3 environment; no new prebuilt wheel is distributed. Build/install
the release source using [BUILD.md](BUILD.md). The base package version above
describes that test environment, not a wheel containing the new correction.

The reported failure was not reproduced live, but focused SM120 GPU tests
reproduced the underlying mismatch. Focused tests and both-profile runtime/
NIXL regressions passed; [CHANGES.md](CHANGES.md#v231--gdn-rounding-maintenance)
records the scope. No new performance claim or model qualification is added.

## v2.3 FR-Spec provenance

Pennyroyal's Flash-Next FR-Spec configuration builds on the reduced
draft-vocabulary work in Gabriel's
[`sglang-flashnext-sm120`](https://github.com/gabrielolympie/sglang-flashnext-sm120),
[source revision 67d2f9234fa45ae1339f0d53cd37cb695e9c6493](https://github.com/gabrielolympie/sglang-flashnext-sm120/tree/67d2f9234fa45ae1339f0d53cd37cb695e9c6493).
It uses SGLang's existing native-MTP FR-Spec implementation and a
Pennyroyal-generated token map.

### Token map

- Map SHA-256: `becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25`.
- Tokenizer SHA-256: `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`.
- 65,536 unique valid IDs, including all 21 special IDs and a 32,768-ID base.
- Frequency corpus: 7,537,952 bytes / 1,780,923 tokens of runtime source.
  Evaluation cases were excluded.
- [Map manifest](configs/pennyroyal/frspec/flash-next-64k.manifest.json):
  repository-relative source paths, source revision, and byte hashes.
- [Map builder](scripts/pennyroyal/frspec/build_token_map.py):
  deterministic token selection from a supplied tokenizer and corpus.

Corpus coverage measures token coverage of the source corpus, not held-out
model accuracy. The map changes only draft proposals; target vocabulary and
acceptance policy are unchanged.

The v2.3 launcher checked the map and tokenizer hashes. In 3.2.2 the
[FR-Spec launcher](scripts/pennyroyal/frspec_launch.py) hashes the bundled
map for the NIXL namespace when disk caching is enabled. SGLang validates
the token IDs. The [mounted Docker script](docker/pennyroyal/launch/config/start-flash-next-frspec.sh)
still checks both pinned hashes. Use the generated namespace for that
configuration.

## Checkpoints

Weights are not included. The qualified model identities were:

- Flash-Next target: `RadixArk/Qwen3.8-Flash-Next-NVFP4` at
  `7b719225242aacd3dbd3f9407468c2ee9a9d2594`;
- 27B target: a Qwen3.8-27B block-FP8 checkpoint in the
  `orcarouter/Qwen3.8-27B-Uncensored-FP8` family at
  `9228df5c6c9c509e1019f83b4e085cf643118bac`;
- 27B draft: `incoai/Qwen3.8-27B-DFlash2` at
  `adde41d8fde3a75dc905a7df0bd5088d2a44b5a1`.

The v2.1.2 maintenance tests covered both 27B FP8/DFlash2 and Flash-Next
NVFP4/native MTP. Full reasoning, tools, and vision were not repeated for
that update. Historical measurements retain their original dates and source
revisions; the v2.3 results are listed separately.

The launch recipes require local checkpoint paths. The namespace helper records
checkpoint metadata and Hugging Face revision/LFS content identity when
available, falling back to full weight hashing. A changed checkpoint therefore
selects a different persistent-cache namespace.

## Runtime lineage

Core Qwen3.8 DFlash2 support, including local convolution and candidate
selection from merged SGLang PR #35371 and quantized target-head support from
merged PR #35496, is already present in the upstream integration base. The
selected target keeps `lm_head` in BF16. Local source adds fixed-width XQA mask
handling, independent draft overrides, NIXL correctness fixes, three-axis
mRoPE, and request-span observability.

Flash-Next entered through the then-current net work of PR #36497 and was
reconciled against the active upstream base. Bounded Qwen4, QSA, RecoverSSM,
HiCache, PLE, and mRoPE corrections were layered on that same source. Exact
relationships and PR status are in [CHANGES.md](CHANGES.md).

PR #36497's QSA throughput statement originated while its resolver was
SM100-only. Penny's SM120 wrapper dispatch resolves to XQA, so the SM100
TRTLLM-Gen attribution is not part of this runtime's provenance.

## Evidence handling

This repository contains compact, non-private summaries only. Raw service
journals, prompts, conversations, model files, cache payloads, local hostnames,
tokens, and private endpoints are deliberately excluded. Detailed public test
logs and the maintained validation harness live in
[`jpezzulli/pennyroyal-validation`](https://github.com/jpezzulli/pennyroyal-validation).
