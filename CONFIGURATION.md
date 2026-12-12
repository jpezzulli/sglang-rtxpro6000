# Penny Royal configuration reference

This reference covers the launch settings for Penny Royal 3.2, their defaults, and how changing them affects a restart or the conversation cache.

The two primary setup routes are the [native build](BUILD.md) with the recipes
in `configs/pennyroyal` (guide: [RUN.md](RUN.md)) and the
[prebuilt container](docker/pennyroyal/README.md) with host `run.sh` plus host
startup files. The [beta configurator](CONFIGURE.md) is a separate optional
helper that writes the same ordinary files.

## Where settings live

| Route | File | Holds |
|---|---|---|
| Native | `~/.config/pennyroyal/pennyroyal.env` (or any `--config` path) | Saved `KEY=value` settings for `./run-penny`; plain lines read as data, never shell-sourced |
| Native | Your shell environment | Any variable below that you did not save; unset means the recipe decides |
| Native | `configs/pennyroyal/serve-*.sh` | The qualified recipes themselves — authoritative for inference flags |
| Container | `run.sh` | Image tag, GPU ids, port, mount roots, UID/GID, selected startup file, `--no-nixl` |
| Container | `config/start-*.sh` | Model paths and every recipe knob, exported before the launch line |
| Container | `config/nixl-*.toml` | NIXL cleaner watermarks and storage settings |
| Compose | `.env` next to `compose.yaml` | The legacy manual-Compose path; forwarded values are listed under each key |
| Configurator | Saved native/container settings | A subset of the keys below; every save writes new timestamped files and leaves your older files untouched |

Precedence, native and container alike: a key **saved** in your configuration
file wins over an inherited environment variable; `--config PATH` wins over
`PENNYROYAL_CONFIG`, which wins over the default location. A key you never set
keeps the recipe's qualified default. Nothing is rewritten behind your back.
`./run-penny --check` validates settings and paths without loading a model,
and `--show-config` prints a saved file's resolved values.

## Profile defaults

Select the profile with `PENNYROYAL_PROFILE`. Values marked *pinned* are fixed
in that recipe's launch line; a saved override for them does not reach the
server.

|  | `next` (default) | `next-plain` | `next-dflash2` (deprecated) | `27b` (deprecated) |
| --- | --- | --- | --- | --- |
| Target | Flash-Next NVFP4 | Flash-Next NVFP4 | RadixArk Flash-Next NVFP4 | Qwen3.8-27B FP8 |
| Draft | none (in-checkpoint NEXTN head) | none | `incoai/Qwen3.8-Flash-Next-DFlash2`, BF16 unquantized | `incoai/Qwen3.8-27B-DFlash2` |
| Speculation | NEXTN MTP + FR-Spec; width fixed by concurrency: block **8** at one running request, **4** at two or more | NEXTN MTP only | DFLASH; FR-Spec 65,536-ID map; width routed: block **6** at one running request, **4** at two or more; accepted draft tokens verified by FlashInfer's SM120 kernel | DFLASH, fixed block 8 |
| `--mem-fraction-static` | 0.97 at TP1, 0.94 at TP2 | 0.981 | 0.95 | 0.92 (pinned) |
| Requests / Mamba slots | 4 / 24 | 4 / 24 | 6 / 36 | 4 / 24 (pinned) |
| Context | 524,288 (pinned) | 524,288 (pinned) | 524,288 (pinned) | 524,288 (pinned) |
| Draft window | — | — | 2,048 (pinned) | 2,048 (pinned) |
| KV pool | automatic | automatic | sized automatically; `MAX_TOTAL_TOKENS` optional | automatic |
| HiCache default | 32 decimal GB | 32 decimal GB | 32 decimal GB | 96 decimal GB |
| NIXL config | `nixl-posix-frspec.toml` | `nixl-posix.toml` | `nixl-posix.toml` | `nixl-posix.toml` |
| TP | 1 default; 2 accepted | 1 default; 2 accepted | 1 default; 2 accepted | 1 (pinned) |
| PLE placement | `ram` or `nvme` | `ram` or `nvme` | `ram` or `nvme` | `ram` only |

The supported Flash-Next recipes use the native NEXTN head. `next` restricts proposals to the FR-Spec vocabulary, while `next-plain` uses the full head. Both accept `min_p` sampling. See the [backend guide](BACKENDS.md) for target and draft kernel selection and the [build guide](BUILD.md#operator-tuning) for kernel overrides.

### Legacy profiles

`27b` and `next-dflash2` are deprecated in 3.2. Setup preserves their saved IDs and launch files. Their serving evidence belongs to earlier releases. Both need a separate draft checkpoint and additional draft host RAM. [Memory budgets](#capacity-and-memory) · [3.1.3 qualification](RELEASE_NOTES_3.1.3.md)

<a id="speculation-width-policy"></a>

## Speculation width policy

Use `PENNY_MTP_POLICY` on `next` and `next-plain`. The launcher selects
the bundled policy file and sets the matching maximum width.

| `PENNY_MTP_POLICY` | What it does |
|---|---|
| unset or `tiered` (the qualified default) | Block **8** at one running request, block **4** at two or more. Fixed by concurrency, so the width is identical between boots. |
| `adaptive` | The v3.0.2 policy: at one running request the width may move between block **4** and **8** with acceptance, under that policy's existing hold; block **4** at two or more. |
| `fixed-w4` | Block **4** at every concurrency, one request or many. |

- **`./configure-penny` asks for it** in the advanced section of the native-MTP
  profiles, shows it in `--check` and `--show-config` with the file and width it
  selects, and saves it like any other setting. A container save writes your
  answer into its startup script's settings block, on the line
  `PENNY_MTP_POLICY=`, beside the capacity and PLE settings. Change the policy by
  answering again or editing that one line; setup offers nothing for
  `next-dflash2` or `27b`, which route their own widths and read nothing from
  this setting, so a value left for them changes nothing.
- **The shell form works while the setting is unsaved**, which is the ordinary
  precedence and not a special case: with no `PENNY_MTP_POLICY` in the saved file,
  the value in the environment is what launches.

  ```bash
  PENNY_MTP_POLICY=fixed-w4 ./run-penny            # nothing saved: the shell decides
  PENNY_MTP_POLICY=adaptive ./run-penny --profile next-plain
  PENNY_MTP_POLICY=tiered   docker compose -f docker/pennyroyal/compose.yaml up
  ```

  Once a setup has saved a choice, that choice wins, the same way a saved
  `PENNY_PLE_BACKEND` or capacity number wins: `./run-penny` and `./run.sh` then
  launch what is saved, and a launch folder carries the choice in its own startup
  script rather than in the caller's environment. Compose is the exception among
  the container routes because it has no startup script to carry it:
  `compose.yaml` passes the variable through, so the `.env` line or the inline
  value decides there.
- **It applies at the next start** and each policy keeps its own persistent cache
  namespace; switching neither deletes old cache data nor reuses another
  policy's. An invalid value stops the launch instead of being guessed.

## Models, paths and identity

| Setting | Default | Notes |
|---|---|---|
| `TARGET_MODEL` | required | Target checkpoint directory (native: absolute or relative to `REPO_ROOT`; container: the path inside `/models`). |
| `DRAFT_MODEL` | required for `27b` and `next-dflash2` | Separate DFlash2 draft checkpoint. It is a distinct download from the target; the native-MTP profiles need no draft. |
| `SERVED_MODEL_NAME` | unset — `pennyroyal` | Optional serving alias: the model name the OpenAI endpoints report on the maintained Flash-Next NEXTN profiles, requested in issue #169 (@partizanna). The value is one quoted `--served-model-name` argument — never eval'd or split — and unset or empty keeps the qualified `pennyroyal`; the legacy DFlash2 and 27B recipes pin it. Routes: native — prefix or export it before `./run-penny`, which inherits the launch environment; shipped `run.sh` — export it and the template forwards a nonempty value as one `-e` pair (a generated `run.sh` copies that shipped line); Compose — name it in `.env`, which `compose.yaml` forwards; direct `docker run` — pass `-e SERVED_MODEL_NAME=...`. Choose a name with no leading dash and no colon: SGLang parses the value as one CLI argument and reserves the leading-dash and `name:version` forms for options and LoRA adapters. **FILE caveat:** the disk tier keys every persisted entry by the served name with `/` folded to `-`, inside the unchanged namespace directory: a different *normalized* name reads a cold set within the same topology and storage root (`team/model` and `team-model` are one key), and switching back finds the old entries again while retention keeps them. |
| `PENNYROYAL_PROFILE` | `next` | New setups default to the maintained native-MTP Flash-Next profile with FR-Spec (`next-plain` is the same without the map). As of 3.2 the two native-MTP Flash-Next profiles are the only maintained paths; `next-dflash2` and `27b` are **deprecated** but keep their existing recipes and stay selectable, and saved profile choices are always preserved (see [legacy profiles](#legacy-profiles)). |
| `REPO_ROOT` / `VENV_PATH` | native: your checkout and its `.venv` | Recipes use `$REPO_ROOT/.venv/bin/sglang` and its Python. |
| `SGLANG_EXE` / `PYTHON` | derived | Overrides for an environment outside the checkout. |
| `CACHE_BASE` | native `~/.cache/pennyroyal`; container `/cache` mount | Writable root for compiler, runtime and [startup caches](#startup-caching). See the WSL2 note below. |
| `NIXL_STORAGE_BASE` | native `~/.local/share/pennyroyal/nixl`; container `/nixl` mount | Persistent NIXL root; required only while `NIXL=on`. |

<a id="capacity-and-memory"></a>

## Capacity and memory

| Setting | Default | Notes |
|---|---|---|
| `PENNY_HICACHE_SIZE_GB` | 32 (Next profiles) / 96 (`27b`) | Host-RAM HiCache tier in **decimal GB** (`size × 1e9` bytes), a positive integer ≥ 1. Blank keeps the profile default. Sizing below the default leaves less reused state; it does not disable HiCache or NIXL and does not touch the GPU pool. |
| `MAX_TOTAL_TOKENS` | unset — automatic | The KV pool is sized from the memory SGLang profiles at boot, inside the recipe's static memory fraction; there is no preset token cap any more. A saved value is a deliberate positive cap aligned to the recipe's page size (64); SGLang clamps it to what the machine fits and reports the resolved pool. |
| `MAX_RUNNING_REQUESTS` | per-profile table above | Admitted requests. Pinned to 4 on `27b`. |
| `MAX_MAMBA_CACHE_SIZE` | per-profile table above | Recurrent-state slots; pinned to 24 on `27b`. The documented six-request Flash-Next shape is 6 / 36. |
| `SGLANG_HICACHE_NIXL_MAX_CACHE_GB` | 0 (no cap) | Soft byte budget for the NIXL FILE cache, in GiB. This is a cleanup target (cleanup aims for 90% of the budget), not a hard quota, and it covers the active namespace only. **0 means uncapped, not disabled** — disabling is `NIXL=off`. Only meaningful while the disk tier is mounted. |
| `NIXL` | `on` | Disk tier. `off` keeps the GPU radix cache and the RAM HiCache tier and deletes nothing; the NIXL root, config and storage arguments simply are not used. In the container, the choice must agree with `run.sh` (`--no-nixl` skips the `/nixl` mount). [Startup caching](#startup-caching) under `CACHE_BASE` is separate and stays on with `NIXL=off`. |
| `PENNY_PLE_BACKEND` | `ram` | Flash-Next PLE table placement: RAM residency or an `nvme` snapshot streamed from SSD ([NVME-PLE.md](NVME-PLE.md)). Independent of `NIXL`; combining NVMe PLE with `NIXL=off` needs `run.sh --nvme-ple` for the io_uring permission. |
| `PENNY_PLE_NVME_MODEL` | none | Prepared NVMe PLE snapshot directory. Meaningless for `27b`. |

**The DFlash2 draft's host cache is extra to the target's HiCache tier.** On the
DFlash2 profiles the draft keeps its own host-side state in addition to the
`PENNY_HICACHE_SIZE_GB` pool, so that number is not the whole host-memory bill:
in our measured 32 GB Flash-Next setup the draft cache added about 22 GB,
roughly 54 GB of caches before the PLE table and the rest of the process, and
one contributor reported a 48 GB target budget plus a further 32.9 GB of draft
cache with the host swapping. On 27B the recorded launch allocated 79.45 GB of
target KV plus 16.63 GB of Mamba state - the 96 GB target/Mamba budget - and a
further 24.83 GB of draft sliding-window cache, about 120.91 GB of caches
before other process memory. The actual amount scales with the target's logical
slots and the draft's geometry, so size host RAM from what the boot reports
rather than from the HiCache setting alone. These are measurements from the earlier releases that qualified those recipes.

## GPUs, TP and media

| Setting | Default | Notes |
|---|---|---|
| `GPU` (native saved settings) / `NVIDIA_GPU` (Compose `.env`) / `--gpu` in `run.sh` | `0` | The inference GPU (index or UUID). Exported as `CUDA_VISIBLE_DEVICES` natively; Compose reserves exactly that device. |
| `TP_SIZE` | 1 | Number of inference GPUs. For two, set `TP_SIZE=2` and expose both cards. The legacy `27b` profile requires one. [Two-GPU setup](#two-gpu-setup) |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` at TP1, `expandable_segments:False` above TP1 | On `next` and `next-plain`, an explicit nonempty value overrides the topology default. [Allocator settings](#cuda-memory-allocation) |
| `SGLANG_MM_PREPROCESS_DEVICE` | `cpu` | Media preprocessing: `cpu` (PIL, keeps JPEG work off the model GPU), or `cuda:N` for the model GPU (`N=0`) or a second GPU (`N≥1`, Torchvision backend). CUDA choices spend serving headroom; image dimensions and concurrency set the requirement. Backend pixel differences select a new persistence identity; older cache directories remain. |
| `PENNY_MM_PREPROCESS_CACHE_DIR` | unset — off | Private directory the tokenizer workers share for image preprocessing artifacts. Unset or blank is no shared cache and nothing is created; inside a container the path is the container's own (`/cache/<name>` or `/dev/shm/<name>`). Requires a positive `PENNY_MM_PREPROCESS_CACHE_SIZE_MB`. See [Shared image preprocessing cache](#shared-image-preprocessing-cache). |
| `PENNY_MM_PREPROCESS_CACHE_SIZE_MB` | unset — the runtime's own default | Budget for that cache in **MiB** (`1 MiB = 1024×1024` bytes) — not the decimal GB of the RAM tier or the GiB of the NIXL disk budget. On its own it sizes the existing per-worker cache, and `0` there turns that cache off. A directory needs a positive value. |
| `NCCL_P2P_DISABLE` | unset | Container/Compose escape hatch for P2P/ACS isolation on some two-card hosts; empty leaves NCCL defaults untouched. |

### Two-GPU setup

For two-way tensor parallelism (TP2), set `TP_SIZE=2` and expose both GPUs.
Use `./run.sh --gpu 0,1` or set the Compose reservation to
`device_ids: ["0", "1"]`. The launcher checks that enough GPUs are visible.
A dedicated image preprocessing GPU must be outside that pair.

On TP2, FR-Spec uses the model’s default scales and a 0.94 static memory
fraction. Plain NEXTN uses CUTLASS and 0.981. See the
[profile defaults](#profile-defaults) and [community reports](COMMUNITY-RESULTS.md#flash-next-on-two-gpus).
The 3.2.2 checks covered TP2 setup on CPU and serving on one GPU.

### CUDA memory allocation

The [two-GPU startup report](https://github.com/jpezzulli/sglang-rtxpro6000/issues/161)
traced a CUDA graph capture failure to a memory-sharing path that could
not export expandable segments. Penny disables them by default above TP1.
An unset or empty override keeps the topology default. An explicit value,
including a compound setting, passes through unchanged.

On one GPU, @lordfist reported a WSL2 workaround in
[issue #177](https://github.com/jpezzulli/sglang-rtxpro6000/issues/177).
We checked that the setting reaches the process. The WSL2 result comes
from the reporter. Choose the route you use.

- Native launches accept `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False ./run-penny`.
- For `./run.sh`, export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`
  first. Update both `run.sh` and the mounted startup file. A direct
  `docker run` can pass the variable with `-e`.
- For Compose, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` in
  `.env` and pair the updated Compose file with its matching image.

This controls PyTorch’s GPU allocator. `SGLANG_HICACHE_TORCH_PINNED_ALLOC`
controls the pinned HiCache pool in host RAM.

<a id="shared-image-preprocessing-cache"></a>

### Shared image preprocessing cache

Image preprocessing runs once per tokenizer worker: the same picture in a long
agent history is decoded, resized and normalised again in every worker. Point
both settings at one private directory and a budget, and compatible workers on
one host reuse the same artifact instead. It is opt-in on every launch path, and
nothing about the default launch changes:

```bash
export PENNY_MM_PREPROCESS_CACHE_DIR=/dev/shm/pennyroyal-mm
export PENNY_MM_PREPROCESS_CACHE_SIZE_MB=3072
./run-penny
```

- **Two settings, one feature, four recipes and four startup files.** The native
  recipes read the exported pair; the container startup files state the same pair
  in their own settings block, which is where `./configure-penny --container`
  writes your answer; `compose.yaml` forwards it for the operators who run an
  image profile. A relative directory, or a directory with no positive budget,
  stops the launch with the reason instead of letting the server reject it after
  the model has loaded. The startup file is yours and keeps its settings; the
  helper that turns the pair into flags comes from the image you start, so an
  older pin launches exactly the launch it always gave while both lines stay
  blank, and a cache asked for there is refused by name rather than ignored.
- **A budget on its own is not this feature.** With no directory it sizes the
  cache each worker already keeps, exactly as before, and `0` there turns that
  cache off. The directory is what makes it shared.
- **The budget is one global bound**, not one per worker, and it is retained
  bytes, not a process RSS limit or a tmpfs quota. The directory records it in
  its own index, so a later launch that asks for a different number is refused:
  changing the budget means pointing at a fresh directory. Nothing is deleted
  for you, and an LRU-evicted artifact is simply recomputed on the next request.
- **Artifacts use the directory's backing filesystem**: host RAM on tmpfs, or disk
  space on a disk-backed directory. This is separate from the
  `PENNY_HICACHE_SIZE_GB` RAM tier and the `SGLANG_HICACHE_NIXL_MAX_CACHE_GB`
  disk budget. The cache is content-addressed on the exact source bytes and the
  full processor configuration, so a different backend or preprocessing device
  cannot be served out of it.
- **`./configure-penny` asks for both** in the advanced section, shows what the
  launch will do in `--check` and `--show-config`, and answers `none` on a rerun
  write the explicit blank that switches the feature back off.

## Speculation and precision escape hatches

| Setting | Default | Notes |
|---|---|---|
| `SGLANG_SM120_ONLINE_MXFP8` | unset (automatic) | Eligible Flash-Next SM120 launches select the accepted rowwise-FP8 path themselves. `false` pins the original checkpoint precision; `true` forces the conversion. A saved private compatibility override, not everyday tuning — see [FP8.md](FP8.md). |
| `FLASHINFER_GDN_FP16_ACCUM_MMA` | `1` on the Next recipes | FP16-accumulate MMA mode of the patched FlashInfer SM12x delta-rule prefill kernels; `0` runs the kernels as released. The resolved mode is part of the NIXL namespace, so the two modes use separate persistent roots and nothing is deleted. The `27b` recipe never sets it (Triton GDN). |
| `--speculative-adaptive-config` | bundled per-profile policy file | Fixed routing policy: `configs/pennyroyal/adaptive-next.json` on `next` and `next-plain` (block 8 at BS1, block 4 at BS2+) and `configs/pennyroyal/adaptive-dflash2.json` on `next-dflash2` (block 6 at BS1, block 4 at BS2+). A DFLASH tier with two candidates is refused, not averaged. On the native-MTP profiles the file is not hand-picked: `PENNY_MTP_POLICY` below selects it together with the launch width, and the file you get is hashed into the NIXL namespace as cache identity. |
| `PENNY_MTP_POLICY` | `tiered` | The one width-policy setting of the native-MTP profiles: `tiered`, `adaptive` (the v3.0.2 policy) or `fixed-w4`; unset keeps `tiered`, and a value in the environment is honoured while the setting is unsaved. See [Speculation width policy](#speculation-width-policy) for what each one routes and where a container launch reads it. Not a setting of `next-dflash2` or `27b`, which route their own widths and read nothing from it. |
| `SPECULATIVE_NUM_DRAFT_TOKENS` | removed | The 3.0-era block-width knob is gone on `next-dflash2`: the routing policy owns the width. `27b` keeps its own fixed block 8 in the recipe. |

## Reasoning and request behaviour

| Setting | Default | Notes |
|---|---|---|
| `PENNY_REASONING_EFFORT` | `medium` | Launcher default for the chat-template reasoning tier; accepts `none|minimal|low|medium|high|xhigh|max`, and an invalid tier stops the launch. A request's own `reasoning_effort` still takes precedence; with the bundled Froggeric v22.5 template, `high`, `xhigh` and `max` select the same xhigh instruction. |
| `SGLANG_FORWARD_UNKNOWN_TOOLS` | `true` | Forwards a tool call whose name is absent from the request's tool definitions to the client's executor so the model can correct it. Set `false` to opt out. Markdown fences stay text; forwarding never executes anything by itself. |
| Froggeric chat template | bundled, pinned | The template hash, preprocessing device and backend are NIXL namespace fields: changing representation selects a fresh cache identity and leaves older namespaces intact on disk. |

## Host and build controls

| Setting | Default | Notes |
|---|---|---|
| `SGLANG_HICACHE_TORCH_PINNED_ALLOC` | `false` | WSL2 workaround: allocate the HiCache host pool as pinned memory to survive WSL2's CUDA host-pointer aliasing. Leave off on native Linux. In a saved config it beats a shell export; in Compose set it in `.env`. |
| `PENNY_BUILD_JOBS` | 4 | Build/JIT job budget (`MAX_JOBS`, CMake, Cargo, FlashInfer ninja, Inductor threads). Affects compilation and first-start warmup only. |
| `NIXL_PREFIX` | unset | Adds `$NIXL_PREFIX/lib64` to `LD_LIBRARY_PATH` for non-system NIXL installs. |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | 4 | Host thread caps for the launched process; set larger to retain a deliberate configuration. |
| `NUMPY_MADVISE_HUGEPAGE` | `0` | Avoids observed huge-page compaction stalls during CPU image-array allocation; `1` restores NumPy's default. Read at import, so changing it needs a restart. System huge-page policy and GPU pools are untouched. |

<a id="startup-caching"></a>

### Startup caching

On one GPU, FR-Spec automatically saves two kinds of startup data. Keep the
same writable `$CACHE_BASE/sglang` directory across native restarts. In Docker,
keep the same writable `/cache` mount. The files live under `/cache/sglang`.

| Directory | What Penny reuses | Space on the tested Flash-Next checkpoint |
|---|---|---:|
| `bulk_plan` | The plan for placing expert weights in GPU memory | 16 MiB |
| `packed_scales` | Validated packed expert scales for 48 layers | 3.88 GiB |

The first start builds these files. Later starts validate them and rebuild
missing or invalid entries. The model’s default FP8 expert scales skip
`packed_scales`.

The same one-GPU FR-Spec launch also loads the expert weights in bulk, and it
starts reading the RAM PLE table while the target weights load. Bulk placement
reads checkpoint bytes through the system page cache when the host's free-RAM
guard reports room, and with direct I/O on a host that cannot afford the pages.
If a filesystem rejects direct I/O at open, the loader logs the switch once and
continues bulk placement with aligned buffered reads. A plan declined before
placement leaves the launch on the ordinary loader path. These loader defaults
have no public settings.

NIXL uses separate writable storage for reusable prefix state. Turning it off
leaves both startup caches active. If you use `run.sh --no-nixl`, also set
`NIXL=off` in the mounted startup file.

### Flash-Next FR-Spec settings

| Setting | Default | Notes |
|---|---|---|
| `PENNY_MOE_RUNNER_BACKEND` | `flashinfer_sm12x_nvfp4_penny` at TP1, `flashinfer_sm12x_nvfp4` at FR-Spec TP2 | The unset default packs FP8 expert scales losslessly at startup on the single-GPU FR-Spec launch, freeing GPU memory for the KV pool. Select `flashinfer_sm12x_nvfp4` at TP1 to use the model’s default FP8 expert scales. TP2 already uses them. Use `flashinfer_cutlass` for the TP2 control. The first start creates packed scales. Later starts can [reuse them](#startup-caching). Packed scales refuse CPU offload, the CUDA IPC weight cache, and weight updates on the running server. TP2 refuses the packed selector. Changing the selector requires a restart and preserves the prefix-cache format. |
| `TOKENIZERS_PARALLELISM` | `true` | Enables the tokenizer's parallel path for eligible long text prompts. Set `false` to use serial tokenization, then restart. |

Both settings can be exported for a native launch, saved through the container configurator, or set in the Compose `.env`.

### Container routing settings

| Setting | Default | Notes |
|---|---|---|
| `PENNYROYAL_IMAGE` / `--image` | `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.2` | Use matching launch files. You can pin the release image by digest. An explicit image pin survives setup saves. Update that pin when upgrading. In a hand-edited `run.sh`, keep the `IMAGE=` assignment. In saved setup settings or Compose’s `.env`, removing the pin follows the launcher default. The shared image cache requires 3.1.6 or newer. |
| `PENNYROYAL_PORT` / `--port` | 8001 | Published API port. |
| `PENNYROYAL_USER` / `--user`, `USER_ID`/`GROUP_ID` | `1000:1000` | Numeric identity that must own the writable cache mounts. |
| `PENNYROYAL_STARTUP` / `--startup` | `config/start-flash-next-frspec.sh` | Selected host startup file; the whole directory is mounted read-only at `/config`. |
| `PENNYROYAL_NIXL_CONFIG` / `--nixl-config` | empty | Overrides the TOML the startup file names; omit to keep the one your startup script selects. |

Container saved setup settings pass these recipe keys into the container
environment when you set them: `SGLANG_HICACHE_NIXL_MAX_CACHE_GB`,
`SGLANG_HICACHE_TORCH_PINNED_ALLOC`, `SGLANG_SM120_ONLINE_MXFP8`,
`SGLANG_FORWARD_UNKNOWN_TOOLS`, `PENNY_PLE_NVME_MODEL`, `MAX_TOTAL_TOKENS`,
`PENNY_REASONING_EFFORT`, `NCCL_P2P_DISABLE`,
`FLASHINFER_GDN_FP16_ACCUM_MMA`, `PENNY_MOE_RUNNER_BACKEND`,
`TOKENIZERS_PARALLELISM`, and the four wide verification overrides. The
disk-tier-only key is dropped entirely
from a launch generated with `NIXL=off`.

The native-MTP width policy travels the same route: a generated or shipped
startup script names it as `PENNY_MTP_POLICY=<choice>` in its settings block,
which is the one place a container launch reads it, and `compose.yaml` forwards
it as an environment passthrough for operators who run the image profile directly
instead of a startup script.

## Interactions worth knowing

- **Automatic KV pool sizing and the memory fraction.** The pool fits inside
  the recipe's `--mem-fraction-static`; the Flash-Next DFlash2 profile holds
  `.95` deliberately for image-workload headroom, the FR-Spec recipe holds its
  separately measured `.97` at TP1 and the field-reported `.94` at TP2, and
  `next-plain` holds its own `.981`. Do not raise one to pay for the other.
- **NIXL off, two places.** `NIXL=off` in the startup file and `--no-nixl` in
  `run.sh` are separate choices that must agree, or the container mounts a
  root nothing uses (or the startup script wants a mount that isn't there).
- **Sidecar GPU and TP.** A preprocessing `cuda:N` index is not a TP card.
  With TP2 and a sidecar, expose three GPUs and keep the sidecar index outside
  the tensor-parallel pair.
- **WSL2 and cache mounts.** Pinned allocation plus writable cache directories
  owned by the running UID/GID; the container path keeps using the numeric
  identity.
- **Width policy.** New setups use `next` and `tiered`. Select `adaptive` or `fixed-w4` with `PENNY_MTP_POLICY`. [Speculation width](#speculation-width-policy)

## Restarts and cache effects

- **Every setting here is startup-time.** Change it, restart the server; the
  recipes and entrypoint read the environment once, and NumPy/FlashInfer read
  theirs at import.
- **The NIXL namespace is content-addressed.** Model identity, chat-template
  hash, media backend/device, precision representation and GDN accumulate mode
  are namespace fields. Any of them changing selects a fresh persistent root;
  old namespaces are left on disk, nothing is deleted, and the previous cache
  stays ordinary reclaimable storage.
- **A fresh namespace costs you one cold prefill** per prefix, not your data:
  the first request after any cache-identity change recomputes; later
  requests restore normally.
- **Upgrading the image or source never re-downloads weights** and never
  clears your saved configuration files; setup saves always write new
  timestamped outputs and preserve your explicit image pins.
