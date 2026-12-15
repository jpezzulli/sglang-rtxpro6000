# Flash-Next: NVFP4 KV with native MTP and RAM HiCache

This experimental path targets compressed QSA on a single RTX PRO 6000
Blackwell (SM120). It changes KV storage, independently of weight quantization.
Use the Flash-Next native MTP launch recipe, export `SGLANG_QSA_NVFP4_KV=1`
in the server process and replace the recipe's KV dtype with the following
settings (do not pass duplicate flags):

```bash
--kv-cache-dtype nvfp4 --attention-backend flashinfer --page-size 64 \
--enable-hierarchical-cache --hicache-host-memory-mode cache \
--hicache-io-backend kernel --hicache-mem-layout page_first
```

Set `--hicache-size` in decimal GB. Disk storage is rejected both at launch
and at runtime. Use FlashInfer for both prefill and decode. Leave the draft
KV dtype unset so it inherits the target format. SM121 is not supported.
Keep the linear attention flags and native MTP policy from the recipe. To return to FP8,
unset the environment variable and restore `--kv-cache-dtype fp8_e4m3`.

Each group of 16 values uses eight E2M1 bytes and one E4M3 scale byte.
The QSA prefix and top-k gathers unpack the selected rows into attention
scratch rather than reserving a pool-wide FP8 workspace. The RAM cache
uses the same page indices for packed values and scales across target and
draft layers. Compressed index keys and recurrent state retain their own
host pools. Capacity depends on all of these pools; check model quality
with representative prompts before changing the default KV precision.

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
