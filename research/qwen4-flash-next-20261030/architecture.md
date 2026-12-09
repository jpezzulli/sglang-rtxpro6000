# Penny upstream preparation — architecture and readiness

Historical engineering notes from October and November 2026 on preparing SGLang for Qwen4. The serving experiments in these reports used Qwen3.8 Flash-Next. Statements about the selected runtime describe the dated checkpoint. Run artifact paths identify the original measurements.

Updated 22 November 2026.

## November 22 — ordinary CUTLASS and the 3.1.x maintenance shortlist

John selected ordinary CUTLASS for everyday Flash-Next. The rebuilt private revision `8c4902a116d2` takes the qualified forward branch and adds the HiCache native hash startup check. It carries the earlier cache fixes. Elad’s kernel, backend selector and launcher changes are absent from this source. The matched single-request result on the combined experiment was a 1.2% difference, within noise. Candidate launcher (`fn-cutlass-everyday-20261122/launch-cutlass.sh`)

**The new everyday build is live on port 8001.** It kept 1,031,168 KV tokens at .97, a 524,288-token request limit and C6/36. Generation and both parallel calls passed. A second request reused all 4,096 shared prefix tokens. NIXL FILE attached in a fresh namespace and its cleaner started with the usual 85%/80% watermarks.

**What belongs on 3.1.x.** The public stable branch and the 3.1.7 release tag both resolve to `ed41c9dd0fbd`. The fixes below are recommendations for that line.

| Priority | Change | Why it matters on 3.1.7 |
|---|---|---|
| First | Partial NIXL backups (#47626) and storage-worker error handling (#47617) | Stable can record an entire batch as cached after a partial write. A storage exception can also stop a worker before it acknowledges the request. Port together so the written prefix survives and the remaining work can be retried or reported. |
| First | Mamba checkpoint ownership on rematch and restore (#50009 and follow-ups) | A waiting request can keep a pointer to a recycled slot. A later slot clear can also erase state that was just restored. Both supported stable profiles restore Mamba state. Reproduce on stable and exercise both cache layouts. |
| Small companion | Verify the native page hash when HiCache attaches (#50962) | Gives the operator an actionable startup error if the native hash cannot build. The stock image already ships the OpenSSL dependency. |
| Optional | Report GPU, RAM and FILE hits per request | Explains whether a slow follow-up restored its prefix from memory or storage. The API already has the counters. |
| Optional, already prepared | Configurable served model name (#169) | Helps clients that expect a particular model name. `pennyroyal` stays the default. A different normalized name starts a cold FILE cache. |

The stable cache layouts differ from the forward tree. None of the four runtime donor patches dry-applies in full. The private #169 launcher prototype was built directly on 3.1.7. [Stable release](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.7) · [Served-name request](https://github.com/jpezzulli/sglang-rtxpro6000/issues/169)

## November 22 — private combined build qualified on Flash-Next

**Earlier comparison build `d986ee12c946`.** One shared single-GPU recipe selects Elad’s MoE backend at every concurrency. The other change checks for the native page-key hash as soon as HiCache attaches storage, so a broken installation reports the problem before its first request. The build retained **1,031,168 KV tokens at .97**, with a per-request context limit of 524,288 tokens. A GPU trace showed the expected kernel running. Its outputs matched ordinary CUTLASS bit-for-bit at both verification widths used by Flash-Next.

| Normal workload | Everyday alpha | Combined build | What we learned |
|---|---:|---:|---|
| One request, matched clean trials, native mean / sampled peak | 197.7 / 317.7 tok/s | 200.1 / 340.1 tok/s | +1.2% mean is within noise. The earlier isolated C1 gain did not repeat. |
| Six mixed contexts, last common clean trial | 32.4 s | 30.9 s | All six finished. The candidate’s three runs took 30.9–33.2 s, with zero retractions. |

The six contexts were 8K, 24K, 36K, 128K, 128K and 256K total, including each 2,048-token reply. An earlier clean everyday trial took 59.8 s. That slow trial makes a pooled C6 speedup unreliable. Native C1 results (`fn-combined-20261122/tests/native/c1/`) · Mixed C6 results (`fn-combined-20261122/tests/native/c6/`)

All 30 tool cases behaved correctly. The literal grader scored 28/30 because two answers spelled out the correct date. Vision, Responses, streaming usage and parallel calls passed. Request logs matched the API on all 18 cache checks, including real host and FILE hits. Penny built a tested CLI and a two-slide editable deck, opened the rendered slides, adjusted the layout and checked the new previews. The deck introduced an unsupported “hours-long” claim. The separate SVG-marker case remains open. Coding output (`fn-combined-20261122/tests/workflows/combined/coding/`) · Editable deck (`fn-combined-20261122/tests/workflows/combined/presentation/penny_royal_thegrid.pptx`)

**After that comparison, everyday alpha returned to port 8001.** The original launcher and source `1f1fe3ce6c2e` passed health, an exact READY reply and both parallel tool calls after restoration. The combined build is available privately for the next weight evaluation.

## November 22 — before the combined build

Keep the private forward base `f67a7d5d4e20` and Elad’s tested selector. Upstream advanced 261 commits since November 19. The public stable and collaboration branches are still at `ed41c9dd0fbd` and `0ba5e110e808` respectively. Elad’s complete 12-file change applies cleanly in a dry check. Its CPU expert-ID test needs to recognize the new CUTLASS backend. A small upstream HiCache fix also applies cleanly: load the native page-key hash when NIXL attaches so a missing dependency fails at startup. These are recommendations for the build. [Upstream changes](https://github.com/sgl-project/sglang/compare/78cb42ebbc28...de41ccfae097) · [Elad review](https://github.com/sgl-project/sglang/pull/48262#discussion_r4641970835) · [HiCache attach fix](https://github.com/sgl-project/sglang/pull/50962)

Three reports on our selected parsers deserve focused checks before calling the build ready for daily coding. An invalid array argument can drop a streamed turn (#176). Quoted markup can end reasoning early (#167) or turn visible prose into a tool call (#178). An upstream fix exists for #176 but its Qwen hunk needs adaptation. The #167 reporter offered a tested patch. Keep the parser work separate from the MoE throughput comparison. [Array argument](https://github.com/jpezzulli/sglang-rtxpro6000/issues/176) · [Reasoning report](https://github.com/jpezzulli/sglang-rtxpro6000/issues/167#issuecomment-7062750279) · [Visible text](https://github.com/jpezzulli/sglang-rtxpro6000/issues/178)

For the shared launcher, the WSL2 TP1 report gives a reason to honor an explicit allocator override while preserving the native Linux default. The upstream host-memory bound for compiled grammars also merits a separate backport review for agents with changing structured-output schemas. [WSL2 report](https://github.com/jpezzulli/sglang-rtxpro6000/issues/177) · [Grammar-cache bound](https://github.com/sgl-project/sglang/pull/45087)

## Overnight decision for November 19

**Use the selectively updated forward branch for Flash-Next 4.0 prep.** It booted the existing Flash-Next weights on one PRO 6000 at .97 with 1,031,168 KV tokens. The six-request workload and the representative single request both ran within 1% of everyday alpha’s native throughput. Four candidate boots separated performance changes from the reliability updates. New Qwen4 weights and a stock 3.x release were outside these measurements.

| Private build | C1 mean / peak (tok/s) | C6 aggregate mean / peak (tok/s) | Time to finish six |
|---|---:|---:|---:|
| Everyday alpha | 215.5 / 397.2 | 530.6 / 669.8 | 31.88 s |
| Forward reliability build | 216.9 / 372.4 | 528.5 / 734.8 | 32.49 s |
| Packed PLE only | 201.1 / 327.3 | 528.3 / 667.2 | 31.83 s |
| Elad MoE only | 254.4 / 398.3 | 535.6 / 708.3 | 32.63 s |
| QSA decode only | 211.7 / 438.2 | 529.2 / 683.5 | 31.86 s |

Each throughput figure uses complete intervals at the requested concurrency. Finish times use the clean groups only. One PLE group and one forward group overlapped an outside request and were excluded from the speed comparison. All six jobs finished in both excluded groups.

**Recommend Elad’s backend as the single everyday default to qualify for 4.0 Flash-Next.** John wants one recipe for everyone. Every matched C1 trial finished faster, and an earlier comparison also favored Elad. With six requests the same KV capacity held, native throughput was effectively tied, and the group finished 0.75 s later on median. The backend uses the existing weights and dispatches to ordinary CUTLASS when the fused kernel is ineligible. The integrated prep build was tested with ordinary CUTLASS. Qualification of Elad on that exact build remains open. Leave packed PLE and the new QSA decode scorer out for the current workload.

**Carry the reliability and operator changes.** Ordinary Mamba restore, partial storage backup, worker failure handling, allocator policy, and cache diagnostics fit the forward base. The cache log and API agreed on all 12 requests, including six served from host RAM and three from NIXL storage. Health, generation, parallel tool calls, the Responses API, three streaming usage settings and the maintained vision case passed. The default model ID remains `pennyroyal`.

**Retain the forward hybrid-prefetch behavior (#163).** It can recover a shorter prefix when that boundary still has its recurrent checkpoint, and rejects the partial hit when it does not. The stable blanket guard would also discard valid hits. Jim’s cached-prefill change and Claude’s thinking-display support are already present. Contributor PR #159 is closed because the extra KV capacity spent workspace headroom. The full upstream merge stays deferred at the November 19 snapshot (1,238 commits and 24 conflicting files).

The original everyday alpha was restored on port 8001 at 00:08 ET on November 20. Health, generation and both expected parallel tool calls passed. The private forward build remains available for the next decision.

## Overnight candidate review

**Isolated comparison of Elad’s backend.** On three matched requests with 34,048 cached and 2,048 new input tokens, it generated 254.36 native tok/s versus 215.46 and finished in 12.44 s versus 14.69 s (medians). It averaged 535.62 versus 530.61 tok/s across two mixed C6 runs. At C6 the last first token arrived 1.35 s later and the group finished 0.75 s later. This is a measured single-request gain and a tradeoff in six-way latency. Adaptive speculation also accepted longer runs of draft tokens on Elad in this test, so the timing includes more than CUDA execution.

**Leave upstream QSA decode #48250 out for now.** We confirmed the new CUDA scorer ran on the PRO 6000 at both C1 and C6. It averaged 211.73 and 529.25 native tok/s, versus 215.46 and 530.61 on everyday alpha; the six-request groups finished within 0.02 s of each other. Keep Jim’s existing QSA prefill change for long cached prompts.

**Packed PLE alone held mixed C6 speed.** Both six-request groups finished with zero retractions and the same KV capacity. The uncontaminated comparison averaged 528.33 native tok/s versus 530.61 on everyday alpha. The second PLE group had an outside request and is excluded from the pooled speed figure. The 241 MiB saving was temporary workspace inside one prefill operation. Both boots reported 4.02 GB available at the same startup checkpoint and admitted 1,031,168 KV tokens. In the first matched C6 group, the lowest sampled free VRAM was 2,285 MiB on everyday and 2,311 MiB with PLE. Five-second samples can miss short peaks. Neither build ran out of room, and PLE provided no extra request capacity.

**Carry the HiCache storage-worker fix (#47617) with the backup-settlement fix.** On our old base a stop still triggered storage calls. The combined candidate stops issuing new calls and accounts for work already done. We failed the second write batch in real NIXL FILE storage, both by returning failure and by raising an exception. The cache kept the written prefix and a later write could cover the tail. An unexpected worker death now raises an error on that rank. Peers already inside a collective can still wait for teardown or timeout.

**Accept model aliases (#169) for the next stable deployment update.** The private patch keeps `pennyroyal` as the default. In the same NIXL directory, `team/model` and `team-model` both found the same page because NIXL converts slashes to hyphens. `team-blue` missed it. Switching back found the original page again. The forward native launcher already accepts an alias.

**Carry the Mamba checkpoint fix.** We reproduced a case where a request recovered the correct recurrent state from host RAM and the next batch scheduled that same GPU slot for clearing. The fix cancels the clear when the transfer commits to that request’s slot. A KV-only restore or an aborted transfer still leaves the clear in place. All eight focused tests passed on the A4000. This resolves the earlier hold on #50009.

**Carry the HiCache storage settlement fix (#47626).** When the backend reports a failed write in the middle of a backup, the tree now records only the prefix that reached storage. A later write can retry the tail. We verified both ordinary and buffer mode against real NIXL FILE storage with a deliberately failed batch.

**Accept per-request cache reporting for private integration.** When host RAM or storage contributes to a prefix, the request timing log now shows how many tokens came from each tier. If storage loaded more tokens than the request consumed, the line reports both amounts. GPU-only hits keep the existing total. This uses the same counters as the API. CPU tests and source review passed; a served comparison of the log against the API remains pending.

## November 19 — C6 on John’s mixed contexts

**Six concurrent requests fit on both builds. Keep ordinary CUTLASS as the C6 default.** We ran 8K, 24K, 36K, 128K, 128K and 256K simultaneously on the RTX PRO 6000. These are total context sizes and each includes a 2,048-token reply. Two requests were fresh and four reused cached history. Both builds finished all six twice with zero retractions and the same 1,031,168-token pool.

| Two matched C6 runs | Everyday | Elad + packed PLE |
|---|---:|---:|
| Native aggregate decode, mean / sampled peak (tok/s) | 511.0 / 627.1 | 520.7 / 674.7 |
| Time until all six had a first token (median) | 7.04 s | 9.33 s |
| Time until all six finished (median) | 32.20 s | 34.56 s |

The combined build averaged 1.9% higher throughput while all six were decoding; it lost the first comparison and won the second. Everyday finished the whole group faster in both comparisons. Almost all of the 2.36-second group difference occurred before the last request got its first token. From that point to group completion the medians were 25.16 and 25.24 seconds. These mixed-workload results qualify the combined build for six slots and leave the earlier C1 advantage specific to C1. Everyday native samples (`fn-elad-selector-20261119/tests/c6-mixed/everyday/native-accounting.json`) · Combined native samples (`fn-elad-selector-20261119/tests/c6-mixed/combined/native-accounting.json`)

## November 19 — memory headroom and Elad’s revised backend

John declined contributor PR #159. It increased the KV pool, but Penny needs spare GPU memory across workloads. The PR was closed with thanks to the contributor. [PR disposition](https://github.com/jpezzulli/sglang-rtxpro6000/pull/159#issuecomment-7024892989)

**Select Elad’s revised backend for the C1-focused 4.0 profile.** John excluded cold-prefill speed from this decision. A live Flash-Next trace showed 49 target-layer fused launches. At C1, native generation averaged 198.44 tok/s versus 190.67 on everyday alpha (+4.1%); sampled peaks were 263.31 and 247.47. The comparison uses the first 15 seconds of both streams. The Elad time cap cut its stream short after an initial startup guard interrupted weight loading and forced a retry. The November 4 comparison on longer streams found +8.4% with the same CUDA kernel.

For four simultaneous fresh 25K-token prompts, Elad averaged 16,227 new input tok/s versus 16,659 on everyday alpha (−2.6%). Both boots had 1,031,168 KV tokens. The earlier 18% cold-prefill penalty did not recur at that magnitude. These figures compare the complete everyday and Elad settings, including their different finalize modes. Matched C1 measurements (`fn-elad-selector-20261119/tests/elad/decode-1x/matched-window-accounting.json`) · Cold-prefill trials (`fn-fused-moe-48262-20261104/tests/jim-cached-tail/nov19-elad/boot-1919/cold25k.json`)

## November 19 — packed PLE at the everyday 4K chunk size

**Initial 4K operator measurement.** On the RTX PRO 6000, a single 4,096-token chunk spent 1.48 ms in Flash-Next’s PLE short convolution on the existing path and 0.28 ms on the upstream path. Peak temporary allocation for that call fell from 401 to 160 MiB. When two requests contributed 4,032 and 64 tokens, the old path padded both to the longer length. It took 4.70 ms and 635 MiB. The packed path processed the 4,096 real tokens in 0.28 ms and used 160 MiB. Outputs and saved recurrent state matched bit for bit across all four batch shapes.

Flash-Next has one PLE layer. This measures time and temporary memory in that layer during prefill. The effect on request latency, decode speed and the size of the configured KV pool still needs separate evidence. [Penny issue 63](https://github.com/jpezzulli/sglang-rtxpro6000/issues/63) · [Upstream implementation](https://github.com/sgl-project/sglang/pull/43032)

**The serving path now works on everyday alpha with the PLE patch.** The donor’s replay assertions passed against our request layout, including a zero-length row. A real 4,096-token prefill ran both packed kernels. Each of five continuations reused all 4,096 tokens on the GPU. A separate ledger request recovered `CEDAR-417` from that prefix, with the exact same output token sequence as recomputing the entire prompt. The configured KV pool stayed at 1,031,168 tokens. Serving trace (`fn-elad-selector-20261119/tests/ple-candidate/ple/dispatch.json`) · Cached and recomputed answers (`fn-elad-selector-20261119/tests/ple-candidate/ple/ledger-replay.json`)

**Earlier cached-continuation check.** Median cached-continuation latency was 296 ms on everyday alpha, 232 ms with packed PLE and 196 ms after restoring everyday alpha. That spread does not establish a serving-speed gain. On five synthetic prompts, the two ordinary boots agreed on only two next tokens; the ledger answer matched across boots and cache paths. The PLE test, including restoration and the return control, finished in 14m 22s. Everyday alpha passed generation and parallel tool calls afterward.

The private forward launcher also carries 3.1.7’s allocator rule. Our single-card profile keeps expandable segments enabled. Multi-GPU launches default them off and honor an explicit CUDA allocator setting. The launcher passed independent review and local child-process checks.

**Earlier Mamba hold, resolved in the overnight tests above.** The rematch correction handled repeated matches followed by a cold start. On the A4000, a request then recovered its exact checkpoint from RAM into GPU slot 3, and the next batch still scheduled slot 3 for clearing. That observation led to the separate correction at the point where HiCache commits the transfer into the request’s slot.

**Cache startup diagnostics are accepted for the private candidate.** The launcher reported the default 32 GB host budget and a 48 GB override. The startup log shows KV capacity in tokens, Mamba capacity in checkpoint slots, and which filesystem backs NIXL storage even when its directory is a symlink. The cleaner reports disk pressure before its first sweep. In a simulated run that dropped from 91% to 60%, the report captured the initial 91% and explained why cleanup would start. The low watermark is the cleaner’s target; a shared disk can remain above it after all eligible cache entries have been removed.

## November 4 — same-build result for Jim’s two prefill changes

**Keep the request-relative QSA indexer for Flash-Next.** With the original CUTLASS tuning policy held constant, changing the indexer alone raised throughput by 22% for one 200K-cached conversation and 37% for four. Both gains appeared in each of the two rotations. The indexer limits scoring to the compressed keys that belong to each request. It matters most when several independent long histories share a batch.

| Enabled on the same alpha | C1 new tok/s | C4 aggregate new tok/s | Median time to first token, C1 / all four | Cold 25K C4 new tok/s |
|---|---:|---:|---:|---:|
| Neither change | 11,185 | 9,504 | 0.48 / 1.80 s | 14,439 |
| Extended CUTLASS tuning | 11,564 | 10,044 | 0.46 / 1.74 s | 14,823 |
| Request-relative indexer | 13,659 | 13,037 | 0.41 / 1.33 s | 14,685 |
| Both, as in everyday alpha | 12,707 | 13,577 | 0.40 / 1.26 s | 14,818 |

With both changes, the 4K continuation gained **14% at C1 and 43% at C4** over neither. The combined C1 rate varied across boots and averaged below the indexer-only arm. Extended tuning added roughly seven seconds when building a fresh tactic cache. Its additional payoff with the indexer already enabled was mixed. The everyday configuration already contains both changes. This result supports keeping the indexer and leaves the case for changing the tuning default open.

Eight measured boots completed, covering two matched rotations. The remaining rotation was cancelled after John questioned the restart count. Its first boot was interrupted during startup and supplied no data. Everyday 4.0-alpha was restored and passed generation and parallel tool calls. Verified per-boot results (`fn-fused-moe-48262-20261104/tests/jim-cached-tail/controls/cache-ablation-results.json`)

## November 4 — Jim’s 200K cached prefix and Elad’s MoE kernel

**On a long conversation, the alpha spends less time processing the next turn.** Each request reused exactly 200,000 tokens from GPU memory and added 4,000 new tokens. The four concurrent requests each had their own prefix. In everyday configurations, ordinary alpha processed 13.6% more new input per second than 3.1.5 at C1 and 42.1% more at C4. These are whole-build differences. The same-source result above separates the two changes.

| Flash-Next on thegrid | 200K + 4K, C1 new tok/s | 200K + 4K, C4 aggregate new tok/s | Median TTFT C1 / all four | Cold 25K C4 aggregate new tok/s |
|---|---:|---:|---:|---:|
| Established 3.1.5 | 11,127 | 9,250 | 0.45 / 1.81 s | 16,852 |
| Everyday 4.0-alpha, two boots pooled | 12,640 | 13,148 | 0.42 / 1.28 s | 16,460 |
| Alpha CUTLASS, finalize off | 12,744 | 11,083 | 0.45 / 1.66 s | 12,310 |
| Alpha with Elad’s kernel, finalize off | 14,252 | 13,423 | 0.39 / 1.29 s | 13,455 |

**Elad’s tradeoff is visible on fresh prompts.** Cold C4 prefill was 18% slower on his boot than on everyday alpha. The finalize-off control was slower still. Disabling finalize changes the fallback used for large inputs, and freshly calibrated tactics also varied between boots. We cannot assign the whole difference to either cause. GPU traces showed the new kernel ran on all 49 MoE layers at 512 new tokens. At 513 and at 4,000, all 49 used CUTLASS. A faster 4K result on Elad’s boot cannot be credited to those layers running his kernel. His previously measured 8.4% C1 decode gain remains relevant for long answers. For now he is a good private opt-in.

**The earlier extra customer lookup did not recur.** All 60 two-step customer/order replays passed across five boots, including both runs of seed 4201 on each boot. Jim’s separate repeatability concern did reproduce. On the same 24 synthetic inputs, identical greedy requests changed first token 6 times on 3.1.5 and 6 and 7 times on the two everyday-alpha boots. The two finalize-off boots repeated every top token and shared top-five logprob within 0.001. The pattern makes finalize and its selected tactics worth distinguishing from Elad’s code. Applications relying on repeatable token probabilities can already encounter this on the release.

The original 4.0-alpha is back on port 8001 with 1,033,408 KV tokens, NIXL and the everyday CUTLASS settings. Generation and parallel tool calls passed. Per-request timings and GPU traces (`fn-fused-moe-48262-20261104/tests/jim-cached-tail/`) · Agent report

## November 4 — 4.0-alpha GPU comparison complete

**The new MoE kernel beat the established release by 9.8% at C1.** On the same forward build it beat the faster ordinary CUTLASS control by 8.4%. The private alpha is running on port 8001 with the ordinary CUTLASS runner and fused finalize permitted. The new kernel is available as an opt-in for further use. The API model ID remains `pennyroyal`. The startup banner, the `pennyroyal_release` field under `/server_info` → `extra_metric_labels`, and runtime metrics show `4.0-alpha`.

| Flash-Next on one RTX PRO 6000 | C1 native mean / peak tok/s | C1 intervals | C4 aggregate native mean / peak tok/s | C4 intervals |
|---|---:|---:|---:|---:|
| Established 3.1.5 | 207.03 / 404.04 | 378 | 514.35 / 618.23 | 174 |
| Alpha CUTLASS, fused finalize permitted | 209.81 / 377.33 | 585 | 537.74 / 728.77 | 142 |
| Alpha CUTLASS, fused finalize disabled | 203.48 / 300.59 | 373 | 538.26 / 765.05 | 121 |
| Alpha, new fused MoE kernel | **227.35 / 360.34** | 540 | **572.03 / 697.27** | 159 |

The means pool complete native decode intervals by elapsed time. Each C4 interval remained at four active requests. The release and finalize-off control had two C1 runs each. Both the faster control and new kernel had three C1 runs across two boots; all four arms had one C4 run. On the second boots the new kernel averaged 225.03 tok/s versus 203.91 for ordinary alpha. All benchmark requests stopped naturally.

The finalize flag permits FlashInfer to choose a fused tactic. In the three-step C1 decode traces, all arms verified four positions per request. Release used its fused output-scatter epilogue 147 times. Both ordinary alpha variants used a separate finalize 147 times. The new variant launched its target prologue and persistent kernel 147 times each. It matched unfused CUTLASS bit-for-bit in the donor GPU suite, graph replay and extra checks at the actual four- and eight-row verify widths.

All alpha arms had **1,033,408 KV tokens**, compared with **1,081,792** on 3.1.5. The new kernel returned all three keys from 489,921 input tokens, then on a fresh boot restored **489,920 tokens from NIXL FILE** and returned all three again. Time to first token was 39.86 seconds cold and 11.34 seconds after restart. The final ordinary-alpha runtime also returned all three at 489,921 tokens.

The new kernel's tool calls and arguments were exact on **59/60** cases across two boots. It made one extra unrecognized customer lookup, recovered, and gave the correct answer. The same case passed on the second boot. The remaining literal misses were alternate date formatting or wording that correctly rejected an invalid date. Ordinary alpha was 30/30 exact. This supports an opt-in trial; a general reasoning-quality or release qualification remains a separate decision.

Native samples and GPU trace counts (`fn-fused-moe-48262-20261104/tests/native-comparison.json`) · GPU oracle (`fn-fused-moe-48262-20261104/oracle/pytest-output.txt`) · Exact W4/W8 check (`fn-fused-moe-48262-20261104/oracle/target-w4-w8.txt`)

**Upstream merge, Anthropic resolution accepted.** Penny’s optional thinking budget now coexists with upstream’s `display="updates"` and cache salt support. The final tests cover every effort level and adaptive thinking without optional fields. All 74 CPU tests passed in a temporary copy of the integrated API. The two reviewed files are staged in the private merge; 11 other files still have conflicts.

**3.1.5 deserializer backport accepted privately.** At `a708592a2614`, Penny’s backport copies upstream’s complete restricted loader into 3.1.5. All 15 security and compatibility tests and four existing weight-cache socket tests passed on CPU. This includes the two legitimate payloads rejected by the first revision. Disabling just the nested-load safeguard caused the strengthened test to detect that its inert callable had executed. Independent review found no remaining defect in the backport. It is ready for release integration. The public 3.1.5 tag and live runtime are unchanged.

## November 4 — earlier baseline decision before the MoE experiment

John confirmed that Penny’s established everyday Flash-Next behavior is the product baseline. Its CUTLASS runner permits fused finalize. The forward branch's inherited default-off setting is a comparison arm. A new fused MoE kernel is worth considering if it beats the established baseline at native C1 and preserves numerical and workload behavior. Actual kernel dispatch and a matched control matter because changing only a flag on the newer software stack does not reproduce all release settings.

Penny deliberately kept fused finalize on. Jim tested the proposed switch on a 300 W Max-Q during the 3.x release work. The initial gain with finalize off did not reproduce. Repeated sweeps of the same PR build reported C1 at 186 tok/s off and 190 on, and C4 at 433 off and 437 on. The accuracy comparison did not establish an advantage sufficient to change the release. The final PR restored the old default. Upstream had independently switched off for numerical accuracy. The forward branch inherited that switch from its October base. [Penny decision and measurements](https://github.com/jpezzulli/sglang-rtxpro6000/pull/79) · [Penny revert](https://github.com/jpezzulli/sglang-rtxpro6000/commit/34696a20d0dc253cc4d5b4cb593b43992dd21c32) · [Upstream decision](https://github.com/sgl-project/sglang/pull/40105)

The old flag permits FlashInfer to combine the ten expert contributions as they finish. On eligible tactics, Penny also saves the separate output-zeroing launch. With the flag off, FlashInfer reduces the expert outputs separately. Jim observed a separate finalize kernel frequently in both modes, so a flag value alone cannot establish which tactic did the work. The new donor computes the unfused reference arithmetic in a different two-kernel implementation that could still outperform either existing mode. The experiment was held until John settled the baseline. The approved comparison used the same forward build, first existing CUTLASS on/off and then the new kernel against both, with observed target dispatch, matched native C1 and a numerical check.

Two other decisions withdrawn in the same 3.x review have returned on the forward branch. It enforces 32 stop strings or 32 stop regexes and 256 UTF-8 bytes per regex. Its Qwen tool parser also looks inside composite parameter schemas when there are no top-level properties, taking the first declaration of a duplicated field. Either can change what an existing client receives. For speed comparisons, the old everyday launcher also explicitly enabled Triton dependent launches and extra-width target graph autotuning. The forward launch omits the former switch and the forward source lacks the latter Penny hook. These findings establish changed behavior and measurement conditions. Their workload cost remains unmeasured. [Forward stop limits](https://github.com/jpezzulli/sglang-rtxpro6000/blob/0ba5e110e808/python/sglang/srt/sampling/sampling_params.py#L339-L375) · [Forward schema handling](https://github.com/jpezzulli/sglang-rtxpro6000/blob/0ba5e110e808/python/sglang/srt/function_call/utils.py#L310-L327)

## November 4 — KV capacity and upstream

Implementation has started on two independent branches. One carries the upstream deserializer fix to 3.1.5. The other stages the original five fused-MoE commits on `flash-next-dev` so the GPU comparison has a fixed control. The private merge with upstream main is open in a third worktree. Its first resolution covers the Anthropic thinking parameters and tests. Penny accepted all three assignments.

I checked the contributor’s KV proposal at `d7324076abe0` on CPU. The supplied test passed. With a real tiny BF16 output head, calling the PR’s bind twice reused the same storage without a hot-token map. With a map, both heads contained the correct rows but occupied different storage. This reproduces the redundant allocation. Its effect on available GPU memory still needs a matched boot.

Penny [PR #159](https://github.com/jpezzulli/sglang-rtxpro6000/pull/159) identifies a real startup issue on both 3.1.5 and `flash-next-dev`. The runtime sizes the target KV pool while the draft still holds duplicate weights. The contributor gained 72,128 tokens at .981. Our .97 profile currently has 1,033,408 tokens with automatic sizing. It uses a 64K hot-token map, and the proposed patch constructs the selected output head twice, including once after allocating the pools. Seek a single early bind and then measure our pool, startup headroom and actual generation. The existing 3.1.5 deserializer backport remains the first public-line maintenance priority.

Upstream main reached `c6f1eef4c946`, 26 commits beyond the November 3 pin. A fresh dry run gives the same 13 conflicting files. On the forward line, keep fused NVFP4 MoE first for native C1 speed. The QSA indexer is another candidate because one request verifying four draft positions can reuse the same index keys. Upstream’s larger QSA host-offload series currently refuses HiCache, which our NIXL workflow requires. [Upstream delta](https://github.com/sgl-project/sglang/compare/3f5b1bec8e00...c6f1eef4c946) · [Fused MoE](https://github.com/sgl-project/sglang/pull/48262) · [QSA indexer](https://github.com/sgl-project/sglang/pull/48250) · [Offload constraints](https://github.com/sgl-project/sglang/pull/48376)

## November 3 — Flash-Next development and upstream integration

John opened [`flash-next-dev`](https://github.com/jpezzulli/sglang-rtxpro6000/tree/flash-next-dev) for collaboration at `0ba5e110e808`. Its target today is Qwen 3.8 Flash-Next. Improvements can ship before Qwen 4 arrives. The existing release line continues separately, and 27B remains outside the forward branch’s release criteria.

Public **3.1.5** shipped at `87d2b2c56081`. Its Mamba checkpoint-copy fix now has an isolated 4.x prep branch, `0ba5e110e808`, one commit above private `704105b2ec7f`. The fix limits how much temporary GPU memory is needed when several requests save recurrent state together. Four simultaneous copies on the A4000 used 54 MiB instead of 216 MiB for Flash-Next, and 144 MiB instead of 576 MiB for 27B. Those are the existing exact-base GPU results. The normal endpoint continues to serve 704 with **1,033,408 shared KV tokens**. [Public release](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.5) · [Contributor patch](https://github.com/sgl-project/sglang/pull/47984)

**Use a pinned upstream main for the next 4.x integration.** Upstream's new v0.5.23 release branched before our October 30 base. Both fixes unique to its release branch are already on our line under their original commits. November 3 main is 337 commits ahead of our fork point. A trial merge with the 37-commit prep branch found 13 conflicting files. The important decisions are how the runtime commits accepted recurrent state, moves complete cache pages between GPU, host and disk, and chooses the attention backend without paying for unused workspace. Preserve those behaviors and verify them on a separate integration branch. The new main supplies little new Flash-Next loader code and actual Qwen 4 weight compatibility is still open. [Upstream main examined](https://github.com/sgl-project/sglang/commit/3f5b1bec8e00115bc8439b5b9a9da902822d2f82) · [Upstream release](https://github.com/sgl-project/sglang/releases/tag/v0.5.23)

**Jim found a gain in the workload John actually runs.** On public 3.1.4, processing 4,000 new input tokens after a 200K cached prefix improved **25.4% at C1** and **36.4% at C4** with two upstream changes together. Decode held steady. Private 704 already has both changes. Use Jim's cached-tail workload to check their effect here. For public 3.1.5, his deserializer finding deserves first attention. Source inspection confirms the older filter is reachable through tensor weight updates when the server runs without keys. Private 704 contains upstream's stricter filter. [MoE prefill tuning](https://github.com/sgl-project/sglang/pull/43363) · [Cached-prefix scoring](https://github.com/sgl-project/sglang/pull/45791) · [Deserializer fix](https://github.com/sgl-project/sglang/pull/40259)

The first kernel experiment is still fused NVFP4 MoE. Its current patch applies to the isolated prep branch. Actual kernel selection and matched C1/C4 decode measurements are outstanding. Keep the upstream refresh separate so a speed change has one explanation. Host token embeddings follow, with usable KV capacity, pinned RAM and long-prefill latency as the decision criteria. The presentation reproduction is tracked with Penny PR #155. [Fused MoE](https://github.com/sgl-project/sglang/pull/48262) · [Host embeddings](https://github.com/sgl-project/sglang/pull/48252) · [Presentation reproduction](https://github.com/jpezzulli/sglang-rtxpro6000/pull/155)

## November 2 — normal-endpoint qualification

**Current campaign.** Private upstream-based Flash-Next candidate `704105b` is running on the normal Penny endpoint with the everyday **medium** reasoning default. It retains **1,033,408 shared KV tokens**, a **524,288-token per-request ceiling**, adaptive native NEXTN, HiCache and NIXL. The final post-restart generation and tool-call checks passed. Penny's ordinary tool route also completed a real terminal call successfully, so the candidate is left running for John's next task. No public release or merge is authorized.

**Recovery and cleanup.** A cold 489,921-token archive returned all three keys in the new medium-template cache namespace. After restarting the server process, it restored **489,920 tokens from FILE**, returned all keys correctly and stopped naturally. First token was **12.68 seconds**, compared with **41.07 seconds** for the cold warm-up. A real continuation at **490,219 input tokens** returned the requested reverse-order answer and stopped naturally. This proves process-restart recovery; it is not a physically cold SSD benchmark. Production-style cleanup remains selected: expandable CUDA segments, idle sleep, 32 GiB HiCache and NIXL collection at 85%/80%. Memory saver remains off as John chose.

**Presentation limitation on hold.** The actual PowerPoint task exported an editable ten-slide deck but failed during preview inspection. Six literal `<image>` tags in its tool documentation were mistaken for attachments when it opened a PNG preview. The test did not request SVG; PPT Master used SVG internally. This is a real narrow interaction, and the same underlying collision appears in the older source, but its frequency in John's everyday work is not established. The proposed source patch also failed independent review on custom-template compatibility, so it and the extra profile setting remain unselected and on hold. Presentation acceptance is still unqualified; ordinary vision and coding passed. EOS-token work stays with Codex because of Penny's known limitation.

**Rollback and space.** Original 3.x launcher, source and weights remain available for rollback, with its old NIXL cache cleared by authorization. Current candidate validation data leaves the cache volume **10% used / 841 GiB free**. Both source and maintained validation suite remain clean. Detailed qualification results and architecture follow.

**Current validation detail.** Both reasoning scores use blinded review and the genuine-loop-only rubric. The two tool literal misses are an ISO date rendered as “August 3, 2026” and “failed validation” instead of the expected invalid-date wording; neither executed an incorrect action. The natural-decode control's frozen gate remains failed: it reads `choices[].token_ids`, while the raw SGLang response supplies 3,072 IDs under `choices[].response_token_ids`, matching usage and the server counter. That mismatch is also present in the earlier base `664a3df` result. The optional exact-token needle requires an unavailable `/render` endpoint; the supported 490k retrieval and later FILE continuation remain separate checks. No harness or historical result was altered.

**Current performance.** On the unchanged private704 build, the 63,906-token archive returned READY with a 5.32-second first token. The 489,921-token archive returned all three keys and stopped naturally; first token was 39.54 seconds. Native C1 measured **205.43 mean / 282.30 sampled peak tok/s**, using 139 complete active intervals over 58.53 seconds, about **1.97% below** the accepted reference's earlier 209.56 mean. Native C4 measured **527.11 aggregate mean / 664.81 sampled peak**, using 133 complete full-concurrency intervals over 83.88 seconds; all four requests stopped naturally. These are single matched-request screens, not repeated-trial estimates. C6 measured **477.16 aggregate mean / 705.72 sampled peak** across 145 complete full-C6 intervals over 154.44 seconds; all six requests stopped naturally. The real medium-effort coding workflow measured **255.99 / 475.39** across all three implementation rounds. The failed presentation workflow's 67 completed model turns measured **259.36 / 520.88** before the rejected image continuation; that speed result does not establish workflow success.

**Prior memory/speed checkpoint.** The clean private Flash-Next candidate, `704105b`, passed the bounded post-reboot retry at **0.97 with a 1,033,408-token KV pool**. Cold 489,921-token retrieval returned all three keys with zero cached input and a natural stop. Its matched C1 screen reported **201.83 tok/s native mean / 348.59 sampled peak**, **3.69% below** the accepted everyday mean. The earlier successful `c9b7288` runs used startup observers; this run did not. The original service was restored and verified at that completed checkpoint, before the new normal-endpoint campaign above.

**The repository and release approach.** Keep one repository. Preserve accepted 3.x as the everyday fallback and eventual break/fix line. Prepare the upstream-based foundation privately, then choose the 4.x release boundary when actual weights arrive. The current candidate uses pinned upstream `e3718813ec5` plus reviewed Penny ports, preserved on `work/qwen4-private-fn-qsa-lazy-20261102`. It runs Flash-Next preview weights. Released Qwen4 architecture, format, fit and kernel eligibility remain weight-drop questions.

**How the runtime fits together.**

```mermaid
flowchart TD
    A[Chat and Responses clients] --> B[API adapters and tool/reasoning parsers]
    B --> C[Scheduler and adaptive NEXTN W4/W8]
    C --> D[SM120 target model and MTP draft]
    D <--> E[GPU KV, QSA history and committed recurrent state]
    E <--> F[HiCache RAM]
    F <--> G[NIXL FILE storage]
    H[A4000 image preprocessing] --> D
```

The checkpoint stays NVFP4. Online rowwise FP8 stores eligible dense projections, the output head and HyperConnection residual mixers with their row scales. The SM120 HC reader fuses normalization and mixing for eligible small batches; larger rows retain the dequantized BF16 path. The main vision encoder stays on the model GPU; image preparation runs on the A4000.

Adaptive NEXTN switches between W8 and W4 proposals. Each width keeps matching graph captures, while shared buffers retain the full launch capacity. QSA shares one 128 MiB attention workspace across the proven ordered execution path; concurrent or unknown modes retain private buffers. Both transition directions were exercised during real decoding.

Snapshot-free recovery removes intermediate SSM snapshots while keeping committed recurrent state and convolution history. Its recovery stream must finish before target computation, slot mutation or cache transfer reads that state. HiCache/NIXL persists the complete restore unit: attention KV, recurrent state, convolution history, QSA history and registered PLE side state. Whole-page buffered storage handles state that zero-copy descriptors cannot represent.

**What the final ports buy.** Three accepted mechanisms now carry into the private foundation:

- QSA workspace sharing removes 1.375 GiB of duplicated logical scratch storage while preserving stream ordering and stable addresses.
- Rowwise FP8 for 200 HC weights removes 0.606 GiB of logical weight storage. Reloads update weights and scales in place so captured graphs retain valid addresses.
- Lazy FlashInfer construction avoids creating a backend that QSA immediately replaces, removing its surviving 384 MiB workspace. Retained backends, split selection, draft overrides and the newer DCP checks keep their original contracts.

The HC port passed **22 hardware checks**, including numerical comparisons, changed-input graph replay, reload without recapture and fallback guards. The composed memory ports passed **190 CPU tests plus nine subtests**. The final lazy-construction port passed **15 focused CPU checks** and a fresh clean source review. Its numerical kernels and the prior ports are unchanged, so their focused evidence is reused. The final clean model also passed actual `4`/natural-stop generation and `record(value=7)` tool parsing.

**Capacity and headroom.** “Pool” is shared GPU cache capacity across requests. The per-request context ceiling remains **524,288**.

| Build | Static fraction | KV pool tokens | Free after model-worker setup |
|---|---:|---:|---:|
| Accepted everyday reference | 0.97 | 1,081,792 | 4.00 GiB |
| Private base before memory ports | 0.95 | 865,216 | 4.27 GiB |
| Two-port private c9 | 0.95 | 890,112 | 5.55 GiB |
| Two-port private c9 | 0.97 | 1,033,408 | 3.65 GiB |
| **Final clean private 704** | **0.97** | **1,033,408** | **4.03 GiB** |

The final pool is **48,384 tokens, or 4.47%, below** the accepted pool. The lazy port buys roughly the expected 384 MiB of startup headroom; its allocation follows KV sizing, so the unchanged initial pool is expected. The graph-capture progress display separately showed 4.04 GiB; the table uses the matched post-worker log's 4.03 GiB.

The earlier paired memory trace on c9 matched accepted pre-cache live allocations to 1.5 KiB. Its normalized extra use at 0.95 split into **0.49 GiB live, 0.46 GiB allocator reserve and 32 MiB outside PyTorch reserve**. Of that live difference, 384 MiB was the now-avoided FlashInfer workspace. The remaining approximately 113 MiB and the origin of the extra reserve remain unresolved; that full trace was not repeated after the lazy port. These categories do not establish fragmentation. Both profilers attempt to clear unused allocator cache.

The earlier observer sampled the same post-worker stage as the table. Later Scheduler allocations and request warmups are separate. Its GC inventory includes nominal zero-pointer storage, so quantitative reconciliation relies on driver/allocator counters; the known HC and QSA owners establish representation and sharing. The remaining capacity difference stays secondary to the released weight format.

**Long context.** These are separate successful observations, with unchanged request payloads:

| Build | Fraction | Input tokens | Retrieval result | TTFT |
|---|---:|---:|---|---:|
| Two-port c9, observed startup | 0.95 | 489,921 | All three keys; natural stop | 39.13 s |
| Two-port c9, observed startup | 0.97 | 489,921 | All three keys; natural stop | 45.53 s |
| **Final clean 704 retry** | **0.97** | **489,921** | **All three keys; natural stop** | **58.44 s** |

Fresh namespaces and zero cached input ensure these exercised prefill headroom. The final request exactly matched the failed first attempt and completed without OOM. Its wall time was 59.69 seconds. These timings do not isolate a fraction, port or compiler effect, nor qualify every possible long-context workload.

**C1 speed.** Headline rates are SGLang's native generation throughput, including reasoning, weighted over complete active-decode reporting intervals. Settings match the accepted reference: xhigh, temperature 1, top-p 0.95, seed 8101 and a 32,768-token ceiling.

| Measurement | Native mean / sampled peak tok/s |
|---|---:|
| Accepted reference | 209.56 / 344.08 |
| Private base before memory ports, two runs pooled | 194.52 / 294.17 |
| Two-port c9 at 0.95 | 215.22 / 316.22 |
| Two-port c9 at 0.97, after long prefill | 207.26 / 321.73 |
| **Final clean 704 at 0.97, after long prefill** | **201.83 / 348.59** |

The final clean screen covers **262 eligible intervals / 110.35 seconds / 22,332 generated tokens** and ends naturally. It is 3.69% below the accepted mean, supporting near parity in this screen. The preceding c9 .97 run covered 156 intervals and 13,637 tokens. Identical requests produced different sampled text and reasoning lengths; these single screens do not isolate the lazy port's speed effect or establish a repeated-trial estimate. Extended reasoning was not treated as a defect. C1 remains the priority; no C2 benchmark was run.

**Feature evidence and its limits.** The broad campaign belongs to base `664a3df`; the final ports preserve its API/parser/persistence code. That campaign exercised live namespace and custom tools, quoted/multiline payloads, inline inventories, colliding flat names, streamed replay, reasoning, vision and agentic controls. It restored 489,920 tokens from FILE into a fresh process and completed a real 490,217-token continuation. OS cache warmth prevents a physically cold SSD performance claim.

All six earlier C6 requests stopped naturally; native aggregate throughput at full concurrency was 555.07 mean / 688.91 sampled peak tok/s. This broad campaign was not repeated after the memory ports. The new evidence covers actual HC numerics and graphs, W4/W8 transitions, clean long prefill, C1 and generation/tool smoke. This is private Flash-Next acceptance; new 27B and public two-profile release qualification are outside this checkpoint.

The frozen tool suite retains **27/30 automatic / 29/30 semantic** results with documented date-format and mock-routing blemishes and one undeclared `block` call. Tool calls were 30/30 parseable. Both reasoning schedules completed 9/9 naturally, with blind scores 97.38 and 97.43. Long deliberation and rechecking were not penalized. The agent report retains the detailed limitations.

**The hang remains unresolved.** The first clean704 attempt stalled during cold prefill and produced Xid109 / context-switch timeout / reset-required. It never reached C1. John rebooted, then authorized the successful bounded retry without changing source, dependencies or mitigation flags. The observed CUDA synchronization while reading a QSA position scalar identified a waiting point, not the causing kernel. One successful retry does not establish a reliability cure or blame the lazy port.

Both historical FlashInfer mitigations are carried: fused SM120 MoE routing/zeroing/row expansion in the compiled binary, and GDN long-prefill FP16 accumulation with FP32 carry. The MoE binary matches its retained build; the GDN helper and non-CP source match accepted byte for byte. A historical layer-5 GDN state-write trace narrowed location without identifying the failing kernel, and an October Xid recurred with both verified after reboot. John reports much lower frequency since those changes and no user reports. His card/PCIe hypothesis remains unconfirmed. This checkpoint does not expand into a hardware root-cause campaign.

**Preserved fallback and deliverables.** Accepted `ab3f41671c80` and its exact original launcher remain preserved. They passed health, real generation and tool parsing after the preceding checkpoint; the newly authorized candidate selection is described at the top. The fallback profile is .97 / 1,081,792 tokens / medium default / adaptive NEXTN / C6/36 / GDN none / HiCache/NIXL / A4000 preprocessing. The two earlier lazy-attempt experimental NIXL bases were removed: 46,012 files / 28.09 GB logical data. Original NIXL data is preserved; the new operational private namespace is retained. No public push, PR, merge, release tag or release publication occurred.

Exact source identities, review counts, commands, failures, measurements and standard evidence paths are in the agent report.
