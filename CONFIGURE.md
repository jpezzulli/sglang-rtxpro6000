# Penny Royal beta configurator

`./configure-penny` helps prepare ordinary launch and configuration files.
It is **optional and open for testing**. The manual
[native instructions](RUN.md) and [container instructions](docker/pennyroyal/README.md)
work without it. Please [report problems](https://github.com/jpezzulli/sglang-rtxpro6000/issues)
if you try it.

The assistant asks about your model, GPU, paths and cache settings, shows your
choices, then saves files and prints what to run. It does not download models,
install packages or start a server. Generated files work best with the matching
runtime or image.

## Before you start

Have Python 3 and a Penny Royal checkout. For native use, finish the
[installation](BUILD.md) and download your checkpoints. For container use,
prepare Docker/NVIDIA support and model/cache directories as described in the
[container guide](docker/pennyroyal/README.md).

The inference target is RTX PRO 6000 Blackwell at TP1 or TP2. A sidecar GPU
can be selected for image preprocessing when present; CPU preprocessing is
also available.

## Native setup

From the checkout:

```bash
./configure-penny
```

Review the choices and save. Each save creates a **new timestamped configuration**
and prints its check and launch commands. Run those exact commands so the
new file is selected. For example, using the path printed by setup:

```bash
./run-penny --config /path/to/the-new-file.env --check
./run-penny --config /path/to/the-new-file.env
```

The check validates settings and paths without loading a model. Create missing
folders or correct the named setting, then run it again. You can inspect a
saved configuration with `./run-penny --config /path/to/file.env --show-config`.

## Container setup

```bash
./configure-penny --container
```

The default container image is `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.2`. The image question sits in the advanced section as **which container image to start** (`PENNYROYAL_IMAGE`). Paste the full image reference from the container guide there to select the exact build before saving. [Container guide](docker/pennyroyal/README.md#start-and-verify)

Saving creates a **new timestamped folder** containing the host `run.sh`,
startup/configuration files, and the saved settings. Use the printed command
to launch that folder. It uses ordinary Docker, not a generated Compose setup.

Host model paths and container model paths differ: if `/srv/models` is mounted
at `/models`, `/srv/models/MyCheckpoint` is `/models/MyCheckpoint` inside the
container. The configurator asks for the appropriate paths.

## Changing an existing configuration

```bash
./configure-penny --config /path/to/saved.env
```

For a container configuration, include `--container`. The selected file supplies
starting values. Saving writes a new timestamped output; it does not overwrite,
rename or back up the old one. Choose the new printed launch command, or rename
and manage the files yourself. Restart the server to apply changed settings.

## What the settings mean

- **Profile.** Choose `next` for Flash-Next with FR-Spec (the default) or `next-plain` for full-vocabulary NEXTN. The wizard also preserves previously saved [legacy profiles](CONFIGURATION.md#legacy-profiles).
- **GPUs.** For two RTX PRO 6000 inference GPUs, enter `0,1` at the GPU prompt
  and select `TP_SIZE=2` in advanced settings. List each device once. Native
  setups also accept a list of distinct GPU UUIDs. An image-processing sidecar
  needs its own entry if it runs outside the model ranks. For example, reserve
  `0,1,2` for two model ranks and a sidecar on `cuda:2`.
- **Expert scales.** One-GPU FR-Spec packs expert scales by default. Two-GPU
  FR-Spec uses the model’s default FP8 expert scales. If a saved or exported
  `PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4_penny` prevents a two-GPU
  launch, clear it and regenerate the folder. The plain NEXTN recipe uses CUTLASS.
- **Checking a container setup.** `--check` reads the device selection, rank
  count and scale selector from the generated launch files. If the launcher
  leaves the selector unset, it takes the value from your shell. If you change
  the profile in your settings, regenerate the folder before launching it.
  Saving checks the proposed settings and writes a new folder, leaving the old
  one available. Device checks run offline. Confirm physical GPU IDs with
  `nvidia-smi -L`.
- **HiCache:** RAM prefix-cache size in decimal GB. Profile defaults are 32 GB
  for Flash-Next and 96 GB for 27B. On either DFlash2 profile the draft keeps
  its own host cache on top of that figure, so the saved number is not the whole
  RAM bill.
- **KV pool:** automatic on every profile — leave `MAX_TOTAL_TOKENS` blank and
  the engine sizes the shared pool from the memory it profiles. A deliberate
  cap is preserved and reaches the server on all four profiles; it must be
  positive and aligned to the recipe's page size (64).
- **NIXL:** optional disk-cache tier, on by default. Disabling it preserves GPU
  and RAM caching.
- **NIXL disk budget:** GiB. Zero means unlimited disk budget, **not disabled**.
- **MTP width policy (`PENNY_MTP_POLICY`, the native-MTP profiles):** how wide
  the draft blocks are by concurrency — `tiered` (the qualified default: block 8
  at one running request, block 4 at two or more), `adaptive` (the v3.0.2 policy,
  which may move between the two at one request) or `fixed-w4` (block 4 at every
  concurrency). It is asked in the advanced section, it is saved like any other
  setting, and one value picks both the bundled policy file and the launch width
  that carries it. A container save writes your answer into the startup script's
  settings block as `PENNY_MTP_POLICY=<choice>`, so the generated launch carries
  its own policy with it. Nothing exported and nothing saved leaves the recipe's
  qualified default in charge. The DFlash2 profiles have no such question: they
  route their own widths and read nothing from this setting, so a value saved for
  them changes nothing.
- **PLE:** Flash-Next table placement in RAM or a prepared NVMe snapshot,
  independent of whether NIXL is on.
- **Shared image preprocessing cache (`PENNY_MM_PREPROCESS_CACHE_DIR` and
  `PENNY_MM_PREPROCESS_CACHE_SIZE_MB`):** an opt-in directory the tokenizer
  workers share, plus its MiB budget. Both questions are in the advanced section
  and both default to off: pressing Enter on a fresh setup saves nothing and the
  launch is what it always was. On a rerun Enter keeps a saved answer, so `none`
  is the answer that switches it back off. A budget alone stays the existing
  per-worker cache; a directory needs a positive budget, and it keeps the budget
  it was made with, so a changed number needs a fresh directory. A container save
  writes the pair into the startup script's settings block, the same way it writes
  the width policy.
- **Other settings:** model paths, ports, context/request capacity, reasoning,
  and the existing WSL2 host-memory workaround.

For the full explanations, use [CONFIGURATION.md](CONFIGURATION.md),
[RUN.md](RUN.md), [FP8.md](FP8.md) and [NVME-PLE.md](NVME-PLE.md). Accepted
kernel selection is automatic; users do not need a menu of internal
optimization flags.

<a id="update-the-setup-files"></a>

## Updating the setup files

The [standalone 3.2.1 configurator update](https://github.com/jpezzulli/sglang-rtxpro6000/tree/a7ba2e33bace9b2426781a744eb59a25637ebf3e) adds the two-GPU preflight and works with the 3.2.1 runtime and image. For other runtime versions, use their matching setup files.
Keep the configuration you currently use, generate a new one with the new
checkout, and use its printed command when you are ready to switch.

A saved container setting that names an image explicitly (`PENNYROYAL_IMAGE=`)
survives every later save: setup keeps your choice rather than moving you to a
new release. Verify the pin against the container guide for your release before
saving. A launch works best with the startup files and image from the same
release. The mounted FR-Spec startup script skips the optional startup helper an
older image does not carry, so an untouched launch keeps working there, and a
feature you request explicitly, such as the shared image preprocessing cache, can
fail on an image that predates it. Before regenerating with a new checkout, point
the pin at the image you will run: generated startup files belong to the release
they were generated with and are untested against other images. Staying on an
older image is fine: keep using that release's setup
files for it. Either way a save writes a fresh folder, and the files you already
have stay as they were.

<!-- Compatibility anchors for earlier versions of this guide. -->
<a id="configure-pennyroyal-with-configure-penny"></a>
<a id="container-configure-check-then-run-what-setup-printed"></a>
<a id="native-configure-check-then-launch"></a>
<a id="saved-settings-changes-and-restarts"></a>
<a id="separate-saved-configurations"></a>
<a id="two-cache-sizes-two-different-units"></a>
<a id="what-it-asks-you"></a>
