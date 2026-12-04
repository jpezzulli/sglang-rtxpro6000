# Penny Royal 3.2

*Public release candidate. The candidate image is built and smoke-tested ([Actions
run 47239652586](https://github.com/jpezzulli/sglang-rtxpro6000/actions/runs/47239652586),
build source `f51946489275`, distinct from the native qualification source
`8e3106c31d12`), verified at the index digest recorded in the [release
record](release-3.2.json). Stable publication — the immutable release tag and the
`v3.2.0` registry promotion — is still pending, so the latest published release
remains [3.1.7](RELEASE_NOTES_3.1.7.md).*

## One maintained model

As of 3.2 the maintained profile is **Qwen3.8 Flash-Next NVFP4 with native
NEXTN MTP** — FR-Spec in the default recipe, automatic KV pool sizing, and the
tiered concurrency width policy still the public default. The target runs the
**FlashInfer SM12x NVFP4** path on the TP1 FR-Spec launch (the plain NEXTN path
and a TP2 fallback use CUTLASS); the native NEXTN drafter runs its BF16 routed
experts on the FlashInfer CUTLASS backend. `min_p` sampling is available on
native NEXTN. A fresh `./configure-penny` still starts you on
`next`.

**27B and every DFlash2 profile are deprecated.** Saved profile IDs stay
selectable, but they take no new tuning and this candidate does not re-run their
serving — treat a legacy launch as best-effort and tell us what you see. The
configurator, launch banners and container `--help` label them where you pick or
start them.

## What you get

- **Faster checkpoint startup** on the two native NEXTN launch paths
  (intentional FastSafetensors load) — less time between launch and a ready API.
- **`min_p` on native NEXTN** — credit aiueo52 (#47).
- **Per-request cache reporting** — each request reports which tiers (device /
  host HiCache / FILE NIXL) it reused, instead of one lumped figure.
- **HiCache/NIXL recovery and admission fixes.**
- **Container metrics** on the shared memory mount — credit Ray Chang /
  [@CJRChang](https://github.com/CJRChang), original
  [#181](https://github.com/jpezzulli/sglang-rtxpro6000/pull/181).
- **Optional `SERVED_MODEL_NAME`** served-model alias, following
  [#169](https://github.com/jpezzulli/sglang-rtxpro6000/issues/169). Unset keeps
  the qualified `pennyroyal`; see
  [CONFIGURATION.md](CONFIGURATION.md#models-paths-and-identity) for the
  disk-cache key caveat.
- **Explicit WSL2 TP1 allocator override** — request
  `expandable_segments:False` at TP1 through every launch route.

Compatibility: the direct tensor-update HTTP endpoint
(`/update_weights_from_tensor`) was removed; the `from_disk`,
`from_distributed` and `from_ipc` weight-update routes are unchanged. A new
version does not change a server that is already running; you relaunch to pick it
up. Public reasoning, cache and diagnostics defaults are unchanged; the loaded
diagnostic profile is a separate operator preference, not a public default.

## Measured on one RTX PRO 6000 (TP1)

Native NEXTN MTP, FR-Spec, wide/grouped QSA (credit Lesilva), adaptive width at
xhigh on the six-request shape, 32 GB HiCache, ordinary sampling (source
`8e3106c31d12`, run-8e3106c31d1-wide): decode mean / sampled peak
**217.58 / 356.23** at one request and **676.31 / 824.89** aggregate at six. A
real 25-turn coding session averaged **264.99 tok/s**. The automatically sized KV
pool resolved to 1,134,720 tokens. Reasoning scored **9/9
natural** in every run and **98.10/100** sequential; the concurrent suite reached
**96.15/100** before an official cap, landing **35/100** after one case (C5)
failed on idempotency — a reservation ID issued before validation. John accepted
the 10-slide OWUI presentation (deck and notes) on operator review. Broad
determinism and multi-hardware numbers are not claimed here. Full configuration,
retrieval and cache-restore detail is in
[RESULTS.md](RESULTS.md#penny-royal-32-december-3-2026) and
[release-3.2.json](release-3.2.json).

**TP2 awaits community confirmation** on the maintained profile — if you run two
RTX PRO 6000s, report a `TP_SIZE=2` start, graph capture and served request in
#161.

## Updating

Until the release is cut, pull the candidate by the verified digest in the
[release record](release-3.2.json). When published, use the launch files from the
`pennyroyal-v3.2.0` tag with the `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.0`
image.
[Container guide](docker/pennyroyal/README.md).
