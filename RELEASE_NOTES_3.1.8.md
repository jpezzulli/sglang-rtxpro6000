# Penny Royal 3.1.8 — SWA admission fail-closed

Published 2026-12-03 as `pennyroyal-v3.1.8` with image
`ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.8`.

- **Prefill admission now charges the SWA host load-back** in the chunked-resume
  and post-waiting-loop paths. A whole-prefix host hit previously admitted against
  full-KV supply while the SWA budget governed the extend, so an allocator refusal
  mid-prefill raised `RuntimeError: Prefill out of memory` out of the scheduler,
  SIGQUIT'd the engine, and restarted the whole server (field instances
  2026-10-27 and 2026-11-16 on the estate C9 lane). The chunk gate charges
  `req.swa_host_hit_length` (schedule_policy.py) and the post-waiting-loop TAIL
  re-gate re-checks with parked-this-pass guards (scheduler.py); on refusal the
  request is re-gated, not raised. One oversized admission now costs one delayed
  request instead of every caller's in-flight work.
- Qualified engine-level at the estate: unit test with the real cache stack
  (`test/registered/unit/managers/test_swa_admission_failclosed_est0dpbl.py`,
  6 legs, RED bare / GREEN patched), fork admission+policy regression
  (test_prefill_adder.py amended to the new contract; 49 passed + 12 subtests),
  and the estate's 119-arm cross-request offline harness re-pinned to this tree.

Provenance: source tag `pennyroyal-v3.1.8` at the packaging merge over
`pennyroyal-v3.1.7` (`ed41c9dd0fbd45800ed73f3522c444f95a704814`); image digest
and verification in `release-3.1.8.json`.
