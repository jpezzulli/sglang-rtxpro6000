# Flash-Next: NVFP4 KV with native MTP and RAM HiCache

This experimental path targets compressed QSA on a single RTX PRO 6000
Blackwell (SM120). It changes KV storage, independently of weight quantization.
Use the Flash-Next native MTP launch recipe, export `SGLANG_QSA_NVFP4_KV=1`
in the server process and, in a private copy of that recipe, replace its KV
dtype with the following settings (do not pass duplicate flags):

```bash
--kv-cache-dtype nvfp4 --attention-backend flashinfer --page-size 64 \
--enable-hierarchical-cache --hicache-host-memory-mode cache \
--hicache-io-backend kernel --hicache-mem-layout page_first
```

Set `--hicache-size` in decimal GB. Disk storage is rejected both at launch and
at runtime, and the RAM tier is screened with NIXL disabled. Run one GPU (TP1):
this is a single-card path, and SM100 and SM121 are not supported. Use
FlashInfer for both prefill and decode. Leave the draft KV dtype unset so it
inherits the target format. Keep the linear attention flags and native MTP
policy from the recipe. To return to FP8, unset the environment variable and
restore `--kv-cache-dtype fp8_e4m3`.

Each group of 16 values uses eight E2M1 bytes and one E4M3 scale byte.
The QSA prefix and top-k gathers unpack the selected rows into attention
scratch rather than reserving a pool-wide FP8 workspace. The RAM cache
uses the same page indices for packed values and scales across target and
draft layers. Compressed index keys and recurrent state retain their own
host pools. Capacity depends on all of these pools, and no fixed capacity or
decode-speed gain follows from the format alone; check model quality with
representative prompts before changing the default KV precision.

### Experimental SM120 direct attention

Set `SGLANG_QSA_NATIVE_FP4=decode` for decode and speculative paged rows,
`prefill` for prefix chunks or `all` for both. Unset it for the gather path.
The direct kernel requires BF16 queries, 24 query heads, 2 KV heads, D=256
and up to 2,051 index columns for prefix chunks. Paged rows accept up to
2,059 columns to include the W8 draft tail when MTP shares indices.
Fresh prefill still uses the original K/V. The kernel maps logical
positions to slots via `req_to_token`; it reads
the global scales on the GPU, including during graph replay.

Adapted from [ZenQSA](https://github.com/ZenCompute/ZenQSA/tree/bf89d02d8df398eba1b29309b5b0bba63527b74f)
and [Quasar](https://github.com/Lesilva/quasar/tree/d4aeb2b0737c0a09a96cd03eb58643fe0b6c109f).
QK uses two NVFP4 terms per query with FP32 accumulation. V is unpacked
on chip for FP16 PV. Unlike ZenQSA's tile union, each warp walks one row
and one 12-head group; shared positions may be reread across queries.
While the current K/V tile is in flight, each lane resolves the physical
slot for the next tile in its split, following Quasar's `resolve_tile`.
This uses the existing packed buffers and preserves the reduction order.
Split-K targets four blocks per SM across both KV heads, capped at 32
splits and one split per 32-position tile. The captured query shape fixes
the split count during graph replay. Different batch or padding sizes can
change the FP32 reduction order and the rounded output. Short prefix chunks
may allocate extra partial results; sufficiently large chunks skip the merge.
Check numerical error and graph replay with
`python -m pytest test/registered/kernels/test_qsa_native_fp4.py`.

Run `python test/registered/kernels/test_qsa_nvfp4_hicache.py` on SM120.
For a server-level check, use a small test-only `--max-total-tokens` cap,
`--hicache-write-policy write_through`, and a context length below the cap.
Generate a deterministic continuation, fill the device pool with unrelated
prompts, and replay the first prompt. Check both the continuation and a
positive `meta_info.cached_tokens_details.host` on `/generate`. A device
hit alone does not establish a RAM reload.

## Attribution

The gather kernels and QSA integration adapt [Lesilva's Pennyroyal 3.1.7
patch](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv/blob/9a271b93c1a81b92cc6678068dafb6a5f729ff5c/patches/pennyroyal-3.1.7/0001-qsa-nvfp4-kv.patch)
(Copyright 2026 Lesilva, Apache-2.0). The port preserves Pennyroyal's graph
scratch lifetime and valid-first draft selection. The RAM transfers, sizing
changes and round-trip test extend that work.
