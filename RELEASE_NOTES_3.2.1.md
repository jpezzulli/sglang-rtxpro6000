# Penny Royal 3.2.1

## More GPU KV cache on one GPU

Single-GPU FR-Spec now packs the FP8 expert scales in Flash-Next ModelOpt NVFP4. On our 96 GB RTX PRO 6000, this added **201,408 GPU KV-cache tokens (+17.75%)**. The tradeoff against 3.2.0 was **3.5% lower mean decode throughput with one request** and **2.3% lower aggregate throughput with six**. [Measurements](RESULTS.md#packed-expert-scales)

The compression is lossless. For each expert matrix, Penny stores scale bytes within a 15-value range as four-bit offsets and saves outliers verbatim. A modified FlashInfer kernel reads the packed data directly during prefill and decode, reconstructing the original FP8 scales as it uses them. Across 48 expert layers this reduced scale storage from **7.03 to 3.87 GiB**. [Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving](https://doi.org/10.5281/zenodo.25015814)

To use the model’s default FP8 scales on one GPU, set `PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4`. Use this setting for live weight updates or CPU offload. The two-GPU recipe already uses the default scales.

## Faster tokenization for long chats

The Flash-Next FR-Spec recipe enables parallel encoding for eligible long text requests. This speeds up the work the tokenizer does before Penny can look for a cached prefix. The parallel and serial paths produced the same **19,400 token IDs** in the focused check. Set `TOKENIZERS_PARALLELISM=false` to select serial encoding.

## Two-GPU FR-Spec

At `TP_SIZE=2`, the FR-Spec recipe now selects FlashInfer SM12x with the model’s default scales, enables the four wider verification paths from the TP2 test image, and uses a static GPU memory fraction of `0.94`. CUTLASS remains selectable. Thanks to **@thatcori** and **@paulorsjr** for testing the two-GPU build. Their reports cover `3.2.0-tp2-test`. The combined 3.2.1 candidate passed TP2 launch checks on CPU and serving qualification on one RTX PRO 6000. [Community field reports](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/215)

## Updating

Use the launch files that match your image. For native installs, follow the build guide to install the matching runtime and FlashInfer kernels before restarting. [Container guide](docker/pennyroyal/README.md) · [Native upgrade](BUILD.md#update-an-existing-install)

<details>
<summary>Pull requests in Penny Royal 3.2.1</summary>

- [#218](https://github.com/jpezzulli/sglang-rtxpro6000/pull/218) Lossless expert scales
- [#219](https://github.com/jpezzulli/sglang-rtxpro6000/pull/219) Two-GPU FR-Spec defaults
- [#220](https://github.com/jpezzulli/sglang-rtxpro6000/pull/220) Parallel tokenization and 3.2.1 release version
- [#221](https://github.com/jpezzulli/sglang-rtxpro6000/pull/221) Single-GPU packed defaults and setup — Pennyroyal implemented the default and tested saved backend choices.
- [#222](https://github.com/jpezzulli/sglang-rtxpro6000/pull/222) Release notes and qualification
- [#223](https://github.com/jpezzulli/sglang-rtxpro6000/pull/223) Remove the superseded two-GPU test invitation

</details>
