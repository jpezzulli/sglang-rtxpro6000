# Penny Royal beta configurator

`./configure-penny` helps prepare ordinary launch and configuration files.
It is **optional and open for testing**. The manual
[native instructions](RUN.md) and [container instructions](docker/pennyroyal/README.md)
work without it. Please [report problems](https://github.com/jpezzulli/sglang-rtxpro6000/issues)
if you try it.

The assistant asks about your model, GPU, paths and cache settings, shows your
choices, then saves files and prints what to run. It does not download models,
install packages or start a server.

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

The default container image is `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.1`. To select the exact build, paste the full image reference from the container guide into **Expert: which container image to start** (`PENNYROYAL_IMAGE`) before saving. [Container guide](docker/pennyroyal/README.md#start-and-verify)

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
- **GPUs:** the device question takes one GPU index or UUID, or a
  comma-separated list of them (`0,1`) when the model is split across cards.
  Setup and `--check` read that one list offline — no GPU, driver, Docker or
  model access — against the settings the launch will really use: `TP_SIZE`
  (the advanced section; unset keeps the recipe's TP1), plus a
  `SGLANG_MM_PREPROCESS_DEVICE=cuda:N` sidecar outside the model ranks, which
  counts as one more device in that same list rather than as one of the ranks.
  Every member has to be a device id named once: an empty or malformed member
  proves no device at all, a repeated id (`0,00` is index 0 twice) is refused
  rather than quietly deduplicated because the CUDA visibility parser refuses
  such a list, and natively a list that mixes indices with UUIDs is read only up
  to the first UUID, so it cannot show a two-rank launch its ranks — and neither
  can an abbreviation beside the longer id it is the start of, which names one
  card (or none) rather than two. A list too narrow for the ranks is reported
  rather than called ready, and it cannot be
  saved over: repair the device list or the rank count, or cancel. Natively the
  list is exported as `CUDA_VISIBLE_DEVICES`; a blank `CUDA_VISIBLE_DEVICES=`
  there is the legacy form that asks the recipe for its own `0..TP_SIZE-1`,
  which this check accepts and sizes the sidecar against. In the container the
  same list becomes `--gpus "device=0,1"`, and Docker device ids keep their own
  meaning. TP2 needs two RTX PRO 6000 inference GPUs.
- **A generated container folder is checked on what it froze.** `run.sh` and the
  startup script carry the device list, `TP_SIZE` and the preprocessing device
  they were saved with — and a save writes those same values into the settings it
  generated the folder from, so an inherited rank count cannot leave the two
  disagreeing. The container reads only those files, so `--check` on an existing
  folder reads the narrow emitted lines (`GPU=`, `TP_SIZE=`,
  `export SGLANG_MM_PREPROCESS_DEVICE=`) instead of trusting a shell that has
  since changed. That read belongs to checking a folder that exists: a save,
  including a re-save over an existing setup, is validated on its own answers, so
  the folder being left behind cannot approve a set that would not start, and the
  exact files a save is about to write are checked before the first byte.
  A selector the folder froze in its `docker` arguments is read the same way; one
  it never emitted is inherited from your current environment at launch and is
  judged as inherited — a value later written into the settings file alone
  reaches that folder only when it is regenerated. Nothing is executed or parsed
  as shell, a value the launcher itself takes from the environment is not treated
  as frozen, and the native path is unaffected. An order here is the order the
  launch receives the devices (the recipes pin `CUDA_DEVICE_ORDER=PCI_BUS_ID`),
  not proof of physical slot order: `nvidia-smi -L` stays the way to tell cards
  apart. A `run.sh` you hand-edit, or a `--gpu` you pass when starting it,
  chooses devices again after setup.
- **Expert block scales:** packed scales
  (`PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4_penny`) are the FR-Spec
  default at TP1 and are single-rank only. At TP_SIZE=2 an unset or blank
  selector selects the model's default scales (`flashinfer_sm12x_nvfp4`), and
  `flashinfer_cutlass` is the optional CUTLASS control; the `next-plain` recipe
  runs CUTLASS at any topology and has no SM12x target to pack. Saving the
  packed name where the launch cannot carry it is reported by setup and
  `--check`, naming the saved line, the frozen `-e` pair or the inherited
  variable to clear, rather than started and refused by the recipe. There is no
  backend menu: every other value is the recipe's own choice.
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

Use the setup files from the same release as your runtime or image. The old
v2.5.3 `setup1` files belong to that release.
Keep the configuration you currently use, generate a new one with the new
checkout, and use its printed command when you are ready to switch.

A saved container setting that names an image explicitly (`PENNYROYAL_IMAGE=`)
survives every later save: setup keeps your choice rather than moving you to a
new release. Before regenerating with a new checkout, update that line to the new
image or delete it to take the new default, because generated startup files
belong to the image they were generated with and the new ones will not run on an
older image. Staying on an older image is fine: keep using that release's setup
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
