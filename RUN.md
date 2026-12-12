# Run Penny Royal on RTX PRO 6000 Blackwell

Penny Royal 3.2 supports Qwen3.8 Flash-Next NVFP4 with its native NEXTN prediction head on RTX PRO 6000 Blackwell. Use `next` for the default FR-Spec recipe or `next-plain` for the same head with its full vocabulary. The December 11 3.2.2 qualification covered one inference GPU, with CPU-only TP2 launch checks. TP2 launch defaults come from community field reports on the `3.2.0-tp2-test` image and the 3.2.1 release ([discussion #215](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/215)).

The OpenAI-compatible model name is `pennyroyal`. Set `SERVED_MODEL_NAME` to use your own alias. The configurator preserves saved legacy profile IDs. [Model settings](CONFIGURATION.md#models-paths-and-identity)

Build the release with [BUILD.md](BUILD.md) first. Container users should
follow the separate [container guide](docker/pennyroyal/README.md).
Pennyroyal does not include a native systemd service file. This page covers
launching; [CONFIGURATION.md](CONFIGURATION.md) is the complete reference for
every supported setting, its default, and its restart and cache effects.

## Configure and run

Use the ordinary startup scripts below: set your model, GPU and cache paths,
then run the recipe. Settings can live in your own shell startup file or the
provided environment-file format. The same runtime supports RTX PRO 6000
Blackwell at TP1 or TP2; optional Ampere/Ada sidecar image processing is separate
from the inference cards.

Start with [Common setup](#common-setup), then choose
[Flash-Next with FR-Spec](#launch-flash-next-with-fr-spec) — the default newly
generated setup — the [non-FR alternative](#launch-flash-next-without-fr-spec-alternative),
or one of the deprecated legacy recipes,
[27B with DFlash2](#launch-27b-with-dflash2) and
[Flash-Next with DFlash2](#launch-flash-next-with-dflash2).
Stop and restart the server after changing configuration.

The optional [beta configurator](CONFIGURE.md) can write the settings for you.
It creates a new timestamped file and prints the exact check and launch
commands for that file. Use those commands rather than assuming it overwrote
`~/.config/pennyroyal/pennyroyal.env`.

## Common setup

Set the repository, compiler-cache, and persistent-cache roots. The launchers
validate these inputs and create their cache directories:

```bash
export REPO_ROOT=/path/to/pennyroyal
export CACHE_BASE=/path/to/compiler-and-runtime-caches
export NIXL_STORAGE_BASE=/path/to/persistent-nixl-root
cd "$REPO_ROOT"
```

On one GPU, the FR-Spec launcher keeps its startup caches in `bulk_plan` and
`packed_scales` under `$CACHE_BASE/sglang`. `CACHE_BASE` must be writable, with
or without NIXL. [Startup caching](CONFIGURATION.md#startup-caching)

For native use without disk-backed conversation caching, export `NIXL=off` and
omit `NIXL_STORAGE_BASE`. Keep `CACHE_BASE` writable.
[Docker uses two settings](docker/pennyroyal/README.md#optional-disk-caching).

The scripts use `$REPO_ROOT/.venv/bin/sglang` and its Python interpreter. Set
both overrides if the environment lives elsewhere:

```bash
export SGLANG_EXE=/path/to/venv/bin/sglang
export PYTHON=/path/to/venv/bin/python
```

If NIXL is installed under a prefix outside the system linker path, add its
`lib64` directory:

```bash
export NIXL_PREFIX=/path/to/nixl-prefix
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

If NIXL is enabled, review the sample NIXL watermarks before first use. The
storage directory must
be writable, and its filesystem must support the configured O_DIRECT/io_uring
path.

Both profiles use the bundled
[Froggeric v22.5 template](configs/pennyroyal/templates/README.md) and default
to CPU image preprocessing. The template hash, preprocessing device, and
backend are part of the NIXL namespace. Representation changes select a new
cache identity while leaving older namespaces intact.

The launch commands below use the defaults. Set any
[precision or PLE](#optional-flash-next-precision-and-ple-placement),
[request/KV-capacity](#optional-six-request-flash-next-profile),
[media-device](#cpu-model-gpu-or-secondary-gpu-media-preprocessing), or
[host-control](#optional-host-and-launcher-controls) overrides before running
the launcher. Stop and restart the server after changing them.

## Launch Flash-Next with FR-Spec

**Maintained native MTP, the default.** This recipe remains what new setups start
on and keeps its measured model, memory and capacity settings; the verify-width
routing described below arrived in 3.1. The deprecated
[Flash-Next with DFlash2](#launch-flash-next-with-dflash2) is a separate, legacy
choice.
Native NEXTN MTP is part of the target checkpoint, so only the target model is
required:

```bash
cd "$REPO_ROOT"
export TARGET_MODEL=/path/to/RadixArk-Qwen3.8-Flash-Next-NVFP4
"$REPO_ROOT/configs/pennyroyal/serve-flash-next-frspec.sh"
```

On TP2 the same recipe keeps the SM12x runner, selects the model's default FP8
expert scales, and launches at a 0.94 static memory fraction. Reports on the
`3.2.0-tp2-test` image hit an out-of-memory failure on the second cold prefill at
the 0.97 used at TP1, and later 3.2.1 release reports completed at 0.94.
CUTLASS stays selectable as the TP2 control. Serving evidence for two GPUs is
still the field reports
([community results](COMMUNITY-RESULTS.md#flash-next-on-two-gpus) ·
[discussion #215](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/215)).
3.2.2 covers TP2 through CPU launch checks, and single-GPU serving evidence for
3.2.2 is the December 11 run ([RESULTS.md](RESULTS.md#penny-royal-322)).

The launcher verifies the bundled 65,536-ID FR-Spec map and reference tokenizer,
then includes the map hash in the NIXL namespace. The reduced draft vocabulary
leaves the target vocabulary and acceptance policy unchanged. Gabriel's
[`gabrielolympie/sglang-flashnext-sm120`](https://github.com/gabrielolympie/sglang-flashnext-sm120)
is the source of the reduced-vocabulary work.

The verify width is fixed by active concurrency through the bundled policy
`configs/pennyroyal/adaptive-next.json`: block 8 for a single running request,
block 4 for every batch of two or more, one candidate per tier, so the width
is identical between boots and the acceptance EMA cannot move it. The recipes
read the file through the shared width selector
`configs/pennyroyal/mtp-policy.sh`, hash what it selects into the NIXL namespace,
and launch at the widest routed block
(`--speculative-num-steps 7 --speculative-num-draft-tokens 8`).

That policy is a choice, and choosing it is one setting:
`PENNY_MTP_POLICY`.

```bash
PENNY_MTP_POLICY=fixed-w4 ./run-penny     # block 4 at every concurrency
PENNY_MTP_POLICY=adaptive ./run-penny     # the v3.0.2 policy at one request
PENNY_MTP_POLICY=tiered   ./run-penny     # the qualified default, as above
```

The same variable works on the recipe directly
(`PENNY_MTP_POLICY=fixed-w4 "$REPO_ROOT/configs/pennyroyal/serve-flash-next.sh"`)
and on Compose (`compose.yaml` forwards it), and `./configure-penny` can save the
choice instead — a container save writes it into the generated startup script's
own `PENNY_MTP_POLICY=` settings line, which is what `./run.sh` then launches.
One value names the policy file and the launch width that can carry it, so there
is no JSON to copy and no flag pair to keep in step; the precedence is the one
that has always applied here, a saved value beating the environment, the
selected policy's hash is part of the NIXL namespace, and a change takes effect
at the next start. See
[CONFIGURATION.md](CONFIGURATION.md#speculation-width-policy) for what each
choice runs and launches.

FR-Spec selects 65,536 target-head rows and their scales when online FP8 is active. The shared KV pool is sized at
startup. SGLang profiles the free GPU memory and fits the pool inside the static
memory fraction the launch sets, before the graphs are captured. The pool is
shared, so six 524,288-token requests need not fit together. The older qualified
single-GPU boot reported 824,384 KV tokens, and that launch had asked for
exactly that cap. The December 11 3.2.2 single-GPU run resolved **1,335,936
tokens** with packed scales on a six-request shape under the `adaptive` policy
([RESULTS.md](RESULTS.md#penny-royal-322)). The four-request default resolves to
whatever the machine fits. Capacity guidance lives in
[MEMORY-AND-PERSISTENCE.md](MEMORY-AND-PERSISTENCE.md#what-fit-in-322). Context
is 524,288 tokens with four concurrent requests and 24 Mamba slots. During
startup, confirm the token map, reduced draft head, graphs, and state pools in
the resolved server output.

## Launch 27B with DFlash2

> **Deprecated in 3.2.** The recipe and saved profile ID remain available. The last qualification covered the October 27 candidate. Allow space for the draft host cache beyond the 96 GB target/Mamba budget. The measured extra allocation was 24.83 GB. [Historical qualification](RELEASE_NOTES_3.1.3.md)

Use the official Qwen reference target, or the measured public alternative in
[the 3.1.7 build guide](https://github.com/jpezzulli/sglang-rtxpro6000/blob/pennyroyal-v3.1.7/BUILD.md#reference-and-measured-checkpoints), with the separate
DFlash2 draft:

```bash
cd "$REPO_ROOT"
export TARGET_MODEL=/path/to/Qwen3.8-27B-FP8
export DRAFT_MODEL=/path/to/incoai-Qwen3.8-27B-DFlash2
"$REPO_ROOT/configs/pennyroyal/serve-qwen38-27b-dflash2.sh"
```

| Setting | 27B/DFlash2 value |
|---|---|
| Target weights / activations | Block FP8 E4M3 with dynamic FP8 on quantized paths; BF16 for unquantized tensors |
| Target and draft KV | FP8 E4M3 |
| Recurrent / convolution state | FP32 GDN SSM / BF16 convolution |
| DFlash2 shape | 8 draft tokens; 2,048-token window |
| Attention | TRTLLM-MHA/XQA target decode; FlashInfer target prefill and draft attention; Triton GDN |
| State and host cache | 24 Mamba slots; 5 retained states per path; 96 GB HiCache by default; NIXL POSIX |

The target is a dense FP8 model; Flash-Next's routed-expert settings do not
apply.

Run one profile at a time on a single GPU.

### Unknown tool names

The launchers default `SGLANG_FORWARD_UNKNOWN_TOOLS=true`. A native
tool call whose name is absent from the request's tool definitions reaches the
API consumer's executor, which can return an error for the model to correct and
retry. Markdown fenced tool examples remain text, and forwarding does not
execute anything by itself. Set `SGLANG_FORWARD_UNKNOWN_TOOLS=false` before a
native launch, or in the Compose `.env`, to opt out.

## Smoke through the normal API

Wait for SGLang to report readiness, then check health and send a normal chat
request:

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"pennyroyal",
    "messages":[{"role":"user","content":"Explain why 17 is prime."}],
    "max_tokens":256,
    "stream":false
  }'
```

Run several ordinary thinking-enabled warmups before measuring. Let requests
finish or cancel them through the protocol; terminal signals do not exercise
normal request cleanup. If you set a custom `SERVED_MODEL_NAME` alias, replace
`"model":"pennyroyal"` above with the exact id that `/v1/models` reports.

## Host memory and first start

| Profile | Configured host cache | Additional host use |
|---|---:|---|
| Flash-Next | 32 GB HiCache | Approximately 47.68 GiB for RAM-backed PLE |
| 27B/DFlash2 (legacy) | 96 GB target/Mamba budget | 24.83 GB of additional draft cache in the measured launch |

Process, driver, filesystem, and page-cache memory are additional. NVMe-backed
PLE removes Flash-Next's fixed table residency and uses SSD I/O plus reclaimable
filesystem cache. The values above describe the configured profiles rather
than minimum host specifications.

Allow disk space for the target checkpoint, any separate draft selected by a legacy recipe,
compiler/JIT caches, and NIXL objects. On first use, the launcher prints its
profile, paths, and cache roots before deriving the namespace. A checkpoint
without usable Hugging Face download metadata requires hashing its weight
files, which can be quiet for a while. Kernel compilation and CUDA graph
capture follow. The server is ready when the startup log reports readiness and
the API smoke test succeeds.

One built-in JSON-schema warmup runs before readiness. It exercises a stable
grammar/mask path; other schemas, long prefill, media, and concurrency shapes
warm when used.

This page covers the native launchers. For the container
path, use [`docker/pennyroyal`](docker/pennyroyal/README.md); other Docker files
inherited from upstream serve their upstream purposes.

## WSL2 host-memory workaround

For WSL2, enable the pinned-memory workaround before launching either profile
directly with its recipe:

```bash
export SGLANG_HICACHE_TORCH_PINNED_ALLOC=true
```

This addresses illegal memory accesses during HiCache transfers caused by
WSL2's handling of CUDA host-memory pointers. It is off by default; leave it
off on native Linux. If you use `run-penny` with a saved configuration, set
`SGLANG_HICACHE_TORCH_PINNED_ALLOC=true` in that file: saved settings take
precedence over shell exports. In the beta configurator, choose **WSL2
host-memory workaround** under **Advanced**. For Docker Compose, set the same variable in
your `.env` file using the [host configuration reference](CONFIGURATION.md#host-and-build-controls).

## Startup checks

Each recipe prints the requested profile, memory, cache, and media settings
before starting SGLang. SGLang reports the actual KV capacity and request
admission after memory profiling. Verify those resolved values rather than the
request summary alone.

NIXL may log an open/registration error for `/nonexistent-nixl-probe`, followed
by `path-mode FILE registration active`. That pair is the expected capability
probe. Errors naming a real cache path need attention.

Transformers may warn that the original Flash-Next configuration contains
`mrope_interleaved` and `mrope_section` fields unknown to its default RoPE
reader. SGLang retains the fields and selects the configured factor-2
YaRN/mRoPE implementation. Keep them in the checkpoint configuration.

For Flash-Next, confirm:

- the resolved target/native-MTP KV token count with FP8 E4M3 dtypes; the
  824,384-token figure is a capped boot's request, not an automatic value;
- four running requests and 24 Mamba slots by default, or six requests and 36
  slots for the optional C6 profile, with zero intermediate speculative SSM;
- FlashInfer GDN decode/prefill, WY output-only verification, and a separate accepted-state recovery replay;
- QSA sparse decode through FlashInfer XQA, JIT top-k on the reference geometry, and native-MTP index sharing;
- FlashInfer SM12x NVFP4 target MoE by default on FR-Spec TP1 and TP2. Plain NEXTN uses CUTLASS, which is also selectable as the FR-Spec TP2 control. The native NEXTN head uses BF16 CUTLASS experts;
- recovery graphs for batch sizes 1-4 by default, or 1-6 with C6; and
- attached KV, Mamba/PLE, and QSA HiCache pools.

With online FP8 active, also confirm the row-wise FP8 projection signatures
and the row-wise HC mix and output-head weights. With NVMe PLE, confirm the
prepared-table checksum, plugin registration, SSD reader, and separate NIXL
namespace. An explicit
`MAX_TOTAL_TOKENS` value is a request; the resolved KV capacity is the result.

For 27B, confirm:

- target and draft FP8 E4M3 pools;
- `Initialized DFLASH draft runner` with eight tokens and window 2,048;
- fused KV materialization;
- FlashInfer prefill/draft and TRTLLM-MHA target decode/verify;
- a dense FP8 target;
- 24 Mamba slots, five retained states per path, and 1,118,784 KV tokens; and
- target prefill, target verify, and draft verify graph capture.

[BACKENDS.md](BACKENDS.md) maps each resolved implementation and its evidence.

## Distinguish cache paths

### Choose HiCache RAM size

Set `PENNY_HICACHE_SIZE_GB` to the amount of system RAM to use for conversation
cache. It accepts whole GB starting at `1`; leave it blank or unset for the
existing defaults of 32 GB for Next and 96 GB for 27B. Pool alignment and runtime
overhead are additional, as are model loading and RAM-backed PLE.

Smaller settings leave less room for reused conversation state. They do not
disable HiCache or NIXL, and they do not limit the GPU KV pool.

### Limit NIXL disk use

Set `SGLANG_HICACHE_NIXL_MAX_CACHE_GB=200` in your saved config, Compose `.env`,
or environment before launching to give the active NIXL cache a 200 GiB
budget. The setup utility asks about this too. Zero or unset leaves disk caching uncapped.

This is a periodic cleanup target, not a hard disk quota: writes can briefly
exceed it, and cleanup aims for 90% of the budget. Existing filesystem-space
watermarks still apply. It covers the active cache namespace, not old caches
left by other versions or configurations. No model files are removed.

### Cache reuse

- **Cold prefill:** no matching GPU radix prefix and no matching NIXL object;
  logs show most tokens as newly computed.
- **Radix reuse:** the same server process retains the prefix in GPU/host state;
  logs show cached tokens without a service restart.
- **Persistent NIXL restore:** restart the service without deleting the selected
  namespace, submit the identical serialized prefix, and verify HiCache/NIXL
  load plus a large restored count and a small recomputed suffix.

A restored-prefix effective rate is different from cold prefill. The namespace
must remain representation-compatible; the helper selects a new directory
after relevant configuration or source changes.

## Optional Flash-Next precision and PLE placement

Both Flash-Next recipes export `FLASHINFER_GDN_FP16_ACCUM_MMA=1`, which selects
the FP16-accumulate MMA mode of the patched FlashInfer SM12x delta-rule prefill
kernels (see
[FlashInfer SM120 source integration](BUILD.md#flashinfer-sm120-source-integration)).
The mode is part of the qualified Next profile: export
`FLASHINFER_GDN_FP16_ACCUM_MMA=0` before launch, or change the line in the
recipe or the mounted startup script, to run the kernels exactly as released.
FlashInfer's own default stays off, the 27B/DFlash2 recipe never sets the
variable, and its Triton GDN path and numerics are unchanged. The resolved mode is
one of the NIXL namespace fields, so the two modes use separate persistent roots:
nothing is deleted, and the root you leave behind stays as ordinary user-owned
cache.

Online FP8 is the automatic default of the Flash-Next recipes on exact SM120:
a fresh or default launch needs no kernel switch. The saved private override
`SGLANG_SM120_ONLINE_MXFP8=false` pins the original checkpoint path (and
`=true` forces the conversion where eligibility would stay off); read
[FP8.md](FP8.md) before using either. PLE placement stays a separate, explicit
choice; the default recipe uses RAM-backed PLE:

```bash
export PENNY_PLE_BACKEND=ram
```

This converts eligible otherwise-BF16 transformer projections, HC mix weights,
and the output head during loading. NVFP4 experts, routers, and PLE remain in
their checkpoint formats; GDN state remains BF16, KV remains FP8, and FR-Spec
alignment is unchanged.

To stream the PLE table from a prepared local SSD overlay:

```bash
export PENNY_PLE_BACKEND=nvme
export PENNY_PLE_NVME_MODEL=/path/on/local-nvme/flash-next-ple
```

NVMe mode requires the isolated reader and prepared overlay in
[NVME-PLE.md](NVME-PLE.md). Explicit NVMe errors stop startup. Either PLE
placement can be combined with online FP8.

`nixl-posix-frspec.toml` uses 85%/80% cleaner watermarks for a dedicated cache
filesystem. Review them for your storage.

The [map builder](scripts/pennyroyal/frspec/build_token_map.py) supports a
different tokenizer or corpus. The bundled map defines the default FR-Spec
profile; a new map gets its own validation and cache namespace. See
[PROVENANCE.md](PROVENANCE.md#v23-fr-spec-provenance) for hashes and source
details.

## Optional 1,000,000-token Flash-Next KV pool

`MAX_TOTAL_TOKENS` accepts a positive page-64-aligned override:

```bash
export MAX_TOTAL_TOKENS=1000000
```

This v2.5.0 setting was measured with online FP8, RAM PLE, CPU media
preprocessing, and only the RTX PRO 6000 visible. The runtime allocated
1,000,000 KV tokens, retained 524,288-token context, captured the normal
graphs, and passed warmup/schema/tools, 64K/490K retrieval, fixed-output C1/C4,
JPEG and static video checks, and three image-history turns around 208K
context. Post-graph free memory was 5.21 GiB; the lowest media sample was
1,187 MiB.

The option changes KV capacity; context remains 524,288 tokens. Use CPU media
preprocessing with this pool to leave more GPU memory for requests.
Leave `MAX_TOTAL_TOKENS` unset or blank and both Flash-Next recipes take the
pool size SGLang profiles from the free memory, within the static memory
fraction the recipe sets. The 824,384-token figure in the records below is the
older FR-Spec boot that asked for exactly that cap; left unset, both recipes
size the pool from the memory they profile. See
[MEMORY-AND-PERSISTENCE.md](MEMORY-AND-PERSISTENCE.md#what-fit-in-322) for the
resolved pools and
[RESULTS.md](RESULTS.md#explicit-1000000-token-capacity-option) for the explicit
cap timings.

## Optional six-request Flash-Next profile

For longer concurrent conversations, Flash-Next can use six running requests
while keeping 524,288 tokens per request. The
FR-Spec defaults remain four requests and 24 Mamba slots with the KV pool
sized automatically. Set the C6 values before launching either Flash-Next
recipe:

```bash
export SGLANG_MM_PREPROCESS_DEVICE=cpu
export MAX_RUNNING_REQUESTS=6
export MAX_MAMBA_CACHE_SIZE=36
```

Leave `MAX_TOTAL_TOKENS` unset for automatic sizing. The pool is shared across
the six requests. An earlier dated run with an A4000 preprocessing card resolved
1,034,176 tokens under an explicit 1,048,576-token cap.
[Capacity guidance](MEMORY-AND-PERSISTENCE.md#what-fit-in-322) ·
[Measured configurations](RESULTS.md)

CPU preprocessing is the single-GPU default. A secondary GPU is another way
to keep media preprocessing off the model GPU; see
[CPU, model-GPU, or secondary-GPU media preprocessing](#cpu-model-gpu-or-secondary-gpu-media-preprocessing).
The C6 profile does not require a dual-socket system or NUMA configuration.
More Mamba slots and larger CUDA graphs also consume VRAM, so confirm the
resolved token pool, six-request admission, 36 Mamba slots, and batch 1-6
graphs in the startup output.

## Launch Flash-Next without FR-Spec (alternative)

Choose `next-plain` to run native NEXTN with the full proposal vocabulary. This recipe uses the same target and context length. Its target experts use CUTLASS and its static memory fraction is 0.981 at every topology. FR-Spec compares at 0.97 on one GPU and 0.94 on two.

```bash
cd "$REPO_ROOT"
export TARGET_MODEL=/path/to/RadixArk-Qwen3.8-Flash-Next-NVFP4
"$REPO_ROOT/configs/pennyroyal/serve-flash-next.sh"
```

| Setting | Flash-Next value |
|---|---|
| Target | ModelOpt NVFP4 weights and activations on selected Linear modules |
| Other tensors | BF16 excluded/unquantized tensors and recurrent state |
| Target/native-MTP KV | FP8 E4M3 |
| Speculation and context | Native NEXTN, width fixed by concurrency (block 8 at C1, block 4 at C2+; the same pinned policy as the FR-Spec recipe); 524,288-token YaRN context |
| State and host cache | 24 Mamba slots; RecoverSSM `none`; 32 GB HiCache; NIXL POSIX |
| Linear attention | Explicit FlashInfer GDN decode/prefill, FP16-accumulate MMA mode |

The online-FP8 and PLE-placement options also apply to this recipe.

## Launch Flash-Next with DFlash2

This deprecated recipe pairs the Flash-Next NVFP4 target and the bundled FR-Spec map with the separate
`incoai/Qwen3.8-Flash-Next-DFlash2` draft — its own download, next to the
target:

```bash
hf download incoai/Qwen3.8-Flash-Next-DFlash2 \
  --local-dir /path/to/incoai-Qwen3.8-Flash-Next-DFlash2
```

The FR-Spec map and the width-routing policy are already in this repository
(`configs/pennyroyal/frspec/flash-next-64k.pt` and
`configs/pennyroyal/adaptive-dflash2.json`), so the container path needs no extra
files beyond the launch scripts. The profile now uses FlashInfer for target
linear-attention verification (`--linear-attn-verify-backend flashinfer`);
both the native recipe and the container startup files select it
automatically.

```bash
cd "$REPO_ROOT"
export TARGET_MODEL=/path/to/RadixArk-Qwen3.8-Flash-Next-NVFP4
export DRAFT_MODEL=/path/to/incoai-Qwen3.8-Flash-Next-DFlash2
"$REPO_ROOT/configs/pennyroyal/serve-flash-next-dflash2.sh"
```

| Setting | Flash-Next/DFlash2 value |
|---|---|
| Target | ModelOpt NVFP4 weights and activations on selected Linear modules |
| Target output head | Rowwise FP8 E4M3 with one FP32 scale per channel (the online-FP8 conversion the target's own logits path uses; the draft reuses it) |
| Draft weights | BF16, unquantized (`--speculative-draft-model-quantization unquant`) |
| Speculation | DFLASH at steps 5 / 6 draft tokens, adaptive with the bundled fixed-width policy `configs/pennyroyal/adaptive-dflash2.json`: block 6 for a single running request, block 4 for every batch of two or more; the FR-Spec map `configs/pennyroyal/frspec/flash-next-64k.pt` (65,536 rows) |
| CUDA graphs | Prefill CUDA graphs disabled (`--disable-prefill-cuda-graph`); decode buckets stay on the runtime's own spec-decode list, so the single-request width keeps its bucket and the wider concurrent batches keep theirs |
| Target features | Completed layers 5, 15, 25, 35 and 45, averaged over the four hyper-connection streams (5 x 2,560 into the draft's `fc`) |
| Draft context | 2,048-token trained window; 524,288-position extension from this draft's own `rope_theta` 10000 and 262,144-token base |
| Target verification | FlashInfer linear-attention verify (`--linear-attn-verify-backend flashinfer`, fixed in the recipe; no operator toggle) |
| State and host cache | 36 Mamba slots for 6 requests; RecoverSSM `none`; 32 GB HiCache; NIXL POSIX |

Flash-Next with DFlash2 was experimental in 3.1 and deprecated in 3.2. Its
separate draft cache adds to the target's host memory budget.
[Legacy settings](CONFIGURATION.md#legacy-profiles)

## CPU, model-GPU, or secondary-GPU media preprocessing

The recipes default to `SGLANG_MM_PREPROCESS_DEVICE=cpu` with the PIL backend.
This keeps JPEG decoding and preprocessing off the model GPU. No second GPU is
required. For direct `sglang serve` use, the image-processor backend alone does
not select the preprocessing device.

To use the model GPU for JPEG decoding, resize, normalization, and patch
assembly:

```bash
export CUDA_VISIBLE_DEVICES=0
export SGLANG_MM_PREPROCESS_DEVICE=cuda:0
```

This spends some serving headroom. With v2.5.0 online FP8 and only the RTX PRO
6000 visible, `cuda:0` retained the 824,384-token pool and passed ten selected
media scenarios: ordinary and large JPEGs, ten images, two concurrent ten-image
requests, static MP4 frames, and three image-history turns around 208K context.
The lowest sampled free GPU memory was 1,897 MiB. Image dimensions and
concurrency change the requirement. Test headroom before combining model-GPU
preprocessing with a larger `MAX_TOTAL_TOKENS` value.

To use a second CUDA GPU for preprocessing:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export SGLANG_MM_PREPROCESS_DEVICE=cuda:1
```

Either CUDA choice selects the Torchvision backend. Indices refer to the
visible list: `cuda:0` is the model GPU and `cuda:1` is the second visible GPU.
With `cuda:1`, the model and vision encoder remain on `cuda:0` at TP1. Features
pass through host memory using the default CPU transport; this option does not
provide cross-device CUDA IPC/VMM or split the model. GPU UUIDs provide stable
device selection in `CUDA_VISIBLE_DEVICES`.

Direct `sglang serve` use also needs the matching
`--image-processor-backend pil` or `torchvision`. Without the environment
option, upstream automatic device selection applies. Invalid devices and a
CUDA selection paired with a PIL-only backend fail at startup. Restart the
server after changing the option.

Supported Qwen video-frame tensor preprocessing can use the selected GPU.
Video decoding, sampling, and initial frame preparation remain on CPU. The two
profiles do not support audio input. GPU JPEG decoding retains the CPU fallback
for unsupported image formats; an out-of-memory error still fails the request.

Every tokenizer worker preprocesses the same image again by default. Two
settings share that work instead: a private directory, and the MiB budget it may
use.

```bash
export PENNY_MM_PREPROCESS_CACHE_DIR=/dev/shm/pennyroyal-mm
export PENNY_MM_PREPROCESS_CACHE_SIZE_MB=3072
```

Both are unset, so the launch is what it was. A budget on its own stays the
existing per-worker cache (`0` turns that cache off), and a directory needs a
positive budget with it. The budget is one global bound across the workers, not
one each, and the directory records it, so a changed budget means a fresh
directory. Artifacts use the directory's backing filesystem: host RAM on tmpfs
or disk space on a disk-backed directory. Nothing is deleted when you stop using
it. The same pair is a setting in
every container startup file and in the configurator's advanced section; see
[Configuration](CONFIGURATION.md#shared-image-preprocessing-cache).

CPU mode uses host RAM and CPU time. A secondary GPU uses auxiliary VRAM and
adds transfers. Peak usage depends on dimensions, image count, and concurrency.
Backend pixel differences select a distinct persistence identity; older cache
directories remain intact.

## Optional host and launcher controls

The launchers default `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 4. Set explicit
values to retain a deliberate host-thread configuration:

```bash
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
```

`PENNY_BUILD_JOBS` controls the separate four-job build/JIT budget; NVCC uses
one thread by default. Existing per-tool overrides take precedence. These
settings affect compilation, not inference concurrency.

The launchers set `NUMPY_MADVISE_HUGEPAGE=0` to avoid observed huge-page
compaction stalls during CPU image-array allocation. It changes NumPy
allocations in the launched processes; system huge-page policy, GPU pools, and
cache contents are untouched. Set `NUMPY_MADVISE_HUGEPAGE=1` before startup to
restore NumPy's huge-page requests. NumPy reads the setting at import, so a
change requires a server restart. A host-wide `always` policy can still supply
huge pages.

Both Flash-Next recipes export `FLASHINFER_GDN_FP16_ACCUM_MMA=1`, the accepted
FP16-accumulate MMA mode of the patched FlashInfer SM12x delta-rule prefill
kernels ([BUILD.md](BUILD.md#flashinfer-sm120-source-integration)). Export
`FLASHINFER_GDN_FP16_ACCUM_MMA=0` before startup to opt out; in a container
setup, saving or exporting that value reaches the generated launch the same way
the other forwarded knobs do. FlashInfer's own default is off, the 27B/DFlash2
recipe never sets it, and no other profile's numerics change. The recipes export
it before the server starts, so changing it requires a restart, and the resolved
mode is part of the NIXL cache identity.

For Pennyroyal's thinking-enabled agentic use, the launcher defaults to medium
reasoning effort. Chat Completions `reasoning_effort` takes precedence over
that default. With Froggeric v22.5, `high`, `xhigh`, and `max` select the same
xhigh instruction, which can change answer length relative to medium.
Responses API precedence is unchanged.

To change the launcher default itself (PR#18), export
`PENNY_REASONING_EFFORT=none|minimal|low|medium|high|xhigh|max` before
starting a recipe; unset or empty keeps the default medium. The recipes
build `--default-chat-template-kwargs` from that single value, the server
never reads the variable, and an invalid tier stops the launch.

For TP2, set `TP_SIZE=2` and expose both inference GPUs. `TP_SIZE` does not grant GPU access. Pass `--gpu 0,1` to the container launcher or set `device_ids: ["0", "1"]` in the Compose device reservation. A dedicated media GPU requires a third visible device. [Container guide](docker/pennyroyal/README.md) · [TP2 tracking](https://github.com/jpezzulli/sglang-rtxpro6000/issues/161)

<!-- Compatibility anchors for earlier versions of this guide. -->
<a id="run-qwen38-with-sglang-on-one-rtx-pro-6000-blackwell"></a>
