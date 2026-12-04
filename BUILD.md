# Build SGLang for NVIDIA RTX PRO 6000 Blackwell (SM120)

These instructions build and install Penny Royal for Qwen3.8 Flash-Next and
Qwen3.8-27B/DFlash2 on RTX PRO 6000 Blackwell, TP1 or TP2. Choose [Fresh install](#fresh-install) for a new environment or
[Update an existing install](#update-an-existing-install) for a working setup.
Both install the same source for every profile; as of 3.2 the maintained target
is Qwen3.8 Flash-Next with native NEXTN MTP, and the deprecated 27B and DFlash2
profiles still build and launch from the same wheel.

For a prebuilt environment, use the
[Penny Royal container guide](docker/pennyroyal/README.md). Its GitHub
Actions-built image includes the toolchain and NIXL POSIX plugin; models and
writable caches remain in host directories. The rest of this page covers the
native installation.

The GPU build scope is RTX Blackwell for inference, with Ampere and Ada
Lovelace retained for optional sidecar image preprocessing. CPU preprocessing
is also available.

## Prerequisites

Use Linux with an RTX PRO 6000 Blackwell (SM120), a working NVIDIA driver,
Git, `uv`, CUDA 13.3, GCC/G++ 15, Rust and Ninja. The FlashInfer packaging step
below runs Ninja from the build environment, so the bootstrap line of the fresh
sequence installs it. These instructions install SGLang,
not the driver or operating-system toolchain. The
[tested versions](#qualified-environment) are listed below.

The launch recipes require substantial host RAM and disk space; see
[host memory and first start](RUN.md#host-memory-and-first-start).
HiCache/NIXL also requires the separate [NIXL POSIX installation](#nixl-posix).

## Fresh install

Run this sequence in Bash. It creates a new checkout and Python environment,
installs the build tools, then installs SGLang and its dependencies once:

```bash
# Substitute the tag of the release you are installing; the tag that carries
# this packaging is chosen when that release is published, so it is not named
# here. The release's own notes give it.
RELEASE_REF='<release-tag>'

git clone --branch "$RELEASE_REF" --single-branch \
  https://github.com/jpezzulli/sglang-rtxpro6000.git pennyroyal
cd pennyroyal

uv python install 3.12.13
uv venv --python 3.12.13 .venv
source .venv/bin/activate
uv pip install pip "setuptools>=61.0" "setuptools-rust>=1.10" \
  "setuptools-scm>=8.0" wheel build ninja

source scripts/pennyroyal/build-env.sh

uv pip install --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ \
  --no-build-isolation -e python

# The `-e python` step above resolves FastSafetensors, the accepted loader the
# Flash-Next launchers select: it is declared for the supported platform (Linux
# x86_64) in python/pyproject.toml, so there is no separate install step.

.venv/bin/python scripts/pennyroyal/flashinfer/install.py
```

Any release at or after the FlashInfer SM120 packaging carries the step below;
older tags do not, and neither does the released `setup1` configuration update,
so use the release that includes this source. SGLang is installed as an editable
package from this checkout. Keep the checkout in place while using this
environment.

The last command packages the accepted FlashInfer SM120 source into the
FlashInfer installation of that same environment and compiles the fused-MoE
module from it; see
[FlashInfer SM120 source integration](#flashinfer-sm120-source-integration).
It compiles once per environment, needs the CUDA 13.3 compiler and Ninja, and
uses the shared job budget below. Users of the prebuilt image run nothing: the
image contains the module its own build compiled from these sources.

Next, complete [NIXL POSIX](#nixl-posix) if it is not already installed,
[download your checkpoints](#reference-and-measured-checkpoints), then follow
[RUN.md](RUN.md#configure-and-run) to save your settings and start the server.
The build helper uses four parallel jobs by default. Set `PENNY_BUILD_JOBS`
before sourcing it to change that; compiler paths can also be overridden.

## Update an existing install

Use this path for an existing Pennyroyal environment, such as v2.5.0. Stop any
server using the checkout first. Start with a clean checkout:
`git status --short` must be empty; save your own changes before switching tags.
Replace the path below with your checkout. The public remote is assumed to be
named `origin`.

```bash
cd /path/to/pennyroyal
RELEASE_REF='<release-tag>'   # the same release ref as above
git fetch origin tag "$RELEASE_REF"
git switch --detach "$RELEASE_REF"
source .venv/bin/activate

source scripts/pennyroyal/build-env.sh

uv pip install --no-build-isolation --no-deps -e python

# This source changes one dependency, and --no-deps will not install it for you:
# FlashInfer. The accepted source needs the pin, and the pin refuses a mismatched
# JIT cache family while importing, so align the whole family before the step.
uv pip install --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ \
  'flashinfer-python[cu13]==0.7.5.post1'
uv pip install --no-deps --index-url https://flashinfer.ai/whl/cu130 \
  'flashinfer-jit-cache==0.7.5.post1+cu130' \
  'flashinfer-jit-cache-sm120f==0.7.5.post1+cu130'

# The accepted stack loads FastSafetensors, the accepted loader (host-staged in the
# qualification; it keeps the host-RAM PLE / n-gram shards on the buffered CPU
# reader). It is declared for the supported platform in python/pyproject.toml, so
# the fresh `-e python` install above resolves it; this update path uses --no-deps,
# so add it once (Linux x86_64 only):
uv pip install 'fastsafetensors==0.5.0'

# flashinfer-cubin is no longer part of the accepted stack: the SM12x target runs
# CuTe kernels and the draft uses the SM120f provider plus the package-local AOT, so
# nothing here loads the wheel's trtllm-gen payload. It stays OPTIONAL — an
# environment that installs the pinned 0.7.5.post1 wheel is still pruned and checked
# by install.py below. A 3.1.7 environment, though, still carries the older
# flashinfer-cubin==0.7.0.post1, and install.py refuses a cubin at any version other
# than the pin rather than guessing about it, so remove the stale wheel before the
# compile. A uv-created venv has no pip module, so probe with uv itself rather than
# `python -m pip show` (which would silently skip the removal on such an env):
# `uv pip uninstall` is the direct, idempotent step and returns success when the
# wheel is already absent. It does not weaken the gate: a cubin still present at the
# wrong version still fails install.py, and a fresh install has none (this is the
# upgrade path).
uv pip uninstall --python .venv/bin/python flashinfer-cubin

# The SM12x runner is a CuTe DSL kernel, so the DSL family moves with it. Let the
# resolver bring the DSL's own dependencies (portalocker is new to the baseline
# with 4.8.0) and keep the exact pin: 4.7.x has no sm12x NVFP4 module.
uv pip install 'nvidia-cutlass-dsl[cu13]==4.8.0' 'nvidia-cudnn-frontend>=1.32,<1.33'

.venv/bin/python scripts/pennyroyal/flashinfer/install.py
```

This updates SGLang without re-resolving the existing dependencies: the release
keeps the PyTorch, `sglang-kernel` and NIXL packages of the v2.5.x dependency
base, and only the FlashInfer family moves, to the pin this source names
(`flashinfer-python[cu13]==0.7.5.post1`; the older tags here have 0.6.17). The JIT
cache family is one optional part of the block. The `flashinfer-cubin` wheel is now
optional and absent from the accepted stack entirely: the SM12x target runs CuTe
kernels and the draft uses the SM120f provider and the package-local AOT, so nothing
loads the wheel's trtllm-gen payload, but an environment that still installs the
pinned wheel is pruned and checked the same way. Uninstalling either optional part
works, and FlashInfer then compiles or downloads what it needs on first use; an
upgrade from a release that carried `flashinfer-cubin` (3.1.7 pinned 0.7.0.post1) is
why the block above removes the stale wheel before the compile, so the version gate
does not trip on a leftover the accepted stack no longer wants. FlashInfer's own import-time version check is switched off by this
runtime (`gdn_flashinfer.py` defaults `FLASHINFER_DISABLE_VERSION_CHECK=1`; left
enabled, upstream raises at import when `flashinfer-cubin` is at another version
and warns then ignores a JIT-cache shim or provider whose version differs, and the
flag turns both of those into silence), so the packaging step is what actually
resolves the family -- `install.py` refuses a
`flashinfer-python` that is not the pin, a cache family that does not match, and a
cubin wheel at another version, and `install.py --check` re-verifies all three
read-only, including the package-local SM120 module. An environment that skips the
check can still come up with a stale family partially in place. The
packaging step is safe to repeat, and rerunning it after any later FlashInfer
install or upgrade is what keeps the environment packaged rather than stock. If it
names a FlashInfer that is not the pin, or a family member that does not match,
the alignment commands above are the remedy. The step itself needs only the
`flashinfer-python` distribution and this checkout.

If you use NVMe PLE, also refresh the [isolated reader](#optional-nvme-ple-reader)
for the new source version. The prepared PLE overlay can be reused.

Restart using your existing model paths and the [launch guide](RUN.md).
The namespace helper chooses a fresh NIXL cache identity for changed source;
do not manually point it at an older namespace.

## NIXL POSIX

The native NIXL build used upstream commit
`aecbc3846d92c34c7507a58d776e1fda50ff4fba`, release mode, the supported RTX
SM86/89/120 targets, and the POSIX plugin. Fetch it separately from its
upstream repository.

Its source build requires Linux, a C++20 compiler, CMake, Meson, Ninja,
`pkg-config`, and the POSIX plugin's Linux AIO development package
(`libaio-devel` on Fedora or `libaio-dev` on Debian/Ubuntu). The pinned NIXL
source can build liburing through its Meson wrap when a system copy is absent.
The configuration below enables io_uring. Choose an install prefix writable by
the installing operator; `/opt/nvidia/nvda_nixl` was the build prefix but
normally requires administrator preparation.

```bash
cd /path/to/build-workspace
git clone https://github.com/ai-dynamo/nixl.git
cd nixl
git checkout aecbc3846d92c34c7507a58d776e1fda50ff4fba
export NIXL_PREFIX=/opt/nvidia/nvda_nixl
python -m pip install tomlkit
python -m pip install .
./contrib/tomlutil.py --wheel-name nixl-cu13 pyproject.toml
meson setup build-posix --buildtype=release \
  --prefix="$NIXL_PREFIX" --libdir=lib64 \
  -Denable_plugins=POSIX -Dnixl_cuda_arch_list=86,89,120
ninja -C build-posix -j "${PENNY_BUILD_JOBS:-4}" install
python -m pip install build-posix/src/bindings/python/nixl-meta/nixl-*-py3-none-any.whl
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Persist that library path in the account or service environment used to run
Pennyroyal when the prefix is not already covered by the system dynamic-linker
configuration. The NIXL storage root itself must be writable by that same
runtime identity and reside on a filesystem suitable for the selected
O_DIRECT/io_uring configuration.

The recorded `nixl-cu13==1.4.0` wheel SHA-256 was
`b2d618bc9593bf78120b44f9d573af8807e83716ae8c539b0f1532cc55a55ad8`.

## Reference and measured checkpoints

Weights are distributed separately. Download the reference targets and the
Flash-Next or 27B draft as needed:

```bash
hf download RadixArk/Qwen3.8-Flash-Next-NVFP4 \
  --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --local-dir /path/to/flash-next

hf download incoai/Qwen3.8-Flash-Next-DFlash2 \
  --local-dir /path/to/flash-next-draft

hf download Qwen/Qwen3.8-27B-FP8 \
  --local-dir /path/to/qwen38-27b-target

hf download incoai/Qwen3.8-27B-DFlash2 \
  --revision adde41d8fde3a75dc905a7df0bd5088d2a44b5a1 \
  --local-dir /path/to/qwen38-27b-draft
```

The 27B performance and reasoning tests used this public
alternative target:

```bash
hf download orcarouter/Qwen3.8-27B-Uncensored-FP8 \
  --revision 9228df5c6c9c509e1019f83b4e085cf643118bac \
  --local-dir /path/to/qwen38-27b-alternative-target
```

The orcarouter checkpoint is an uncensored/abliterated derivative.
Review each model card and license.

## Optional NVMe PLE reader

Skip this section when using the default RAM-backed PLE. NVMe-backed PLE needs
an additional isolated reader and a prepared local-SSD model overlay:

```bash
cd /path/to/pennyroyal
PYTHON="$PWD/.venv/bin/python" bash tools/ple_nvme/install.sh

.venv/bin/python scripts/pennyroyal/prepare_ple_nvme.py \
  --source /path/to/original-flash-next-checkpoint \
  --output /path/on/local-nvme/flash-next-ple
```

The reader installs under `.ple-nvme` by default and does not alter the main
environment. It requires Rust/Cargo and `uv`; build tools may download
dependencies. The prepared overlay requires approximately 48 GiB plus
filesystem overhead and retains links to the original immutable checkpoint.
The installer preserves existing reader directories. When upgrading from
v2.5.0, install the reader from this checkout into a new location and use it
for launch:

```bash
export PENNY_PLE_PLUGIN_DIR="$PWD/.ple-nvme-v251"
PYTHON="$PWD/.venv/bin/python" bash tools/ple_nvme/install.sh
```

The reader checks Pennyroyal's source signatures, which changed with the QSA
fix. The prepared overlay and table format are unchanged; reuse the existing
overlay when its normal integrity checks pass. Container images already
include the matching reader.

See [NVME-PLE.md](NVME-PLE.md) for overrides, launch variables, integrity
checks, upstream license/NOTICE credit and the measured memory/performance
tradeoff. Online FP8 needs no separate package; it is a runtime opt-in described
in [FP8.md](FP8.md).

## Build verification

Check the installed package identities from the activated environment:

```bash
python - <<'PY'
import importlib.metadata as m
for name in ("sglang", "torch", "flashinfer-python", "nixl-cu13"):
    print(name, m.version(name))
PY
nvcc --version
gcc-15 --version
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --check
```

The last command prints the accepted source commits, the installed SM120
module path, size and SHA-256, and the state of the optional flashinfer-cubin
payload (pruned, or absent when the wheel is not installed). It fails on a
stock FlashInfer source tree, on an unexpected FlashInfer version, on an
environment where the module was never built, and on a cubin wheel that still
carries the unsupported trtllm-gen payload the packaging step prunes; rerun
the step itself to prune it.

Then start a real profile with [RUN.md](RUN.md). Confirm the resolved backends,
KV dtypes, state pools, and CUDA graphs before measuring. `/health` verifies the
API process; RUN lists the functional startup checks. Focused source regressions
are recorded in [CHANGES.md](CHANGES.md).

## Advanced details

<a id="qualified-environment"></a>

### Build environment

| Component | Version |
|---|---|
| OS | Fedora 44, x86-64 |
| GPU | RTX PRO 6000 Blackwell Workstation Edition, 96 GB, SM120 |
| NVIDIA driver | `610.57.04` |
| Python | `3.12.13` |
| CUDA / NVCC | `13.3` / `13.3.73` |
| GCC / Rust | `15.3.1` / `1.97.1` |
| PyTorch | `2.13.0+cu130` |
| FlashInfer | `0.7.5.post1`, plus the accepted SM120 source below |
| NIXL | `1.4.0` |
| `sglang-kernel` | `0.4.6.post1` |
| FastSafetensors (accepted loader) | `0.5.0` (cp312 manylinux_2_27/_2_28, x86_64) |
| Triton / XGrammar | `3.7.1` / `0.2.1` |

These are the versions used for the release. A fresh native install can
resolve newer versions of unpinned packages. Use the release container for
the packaged environment.

The qualified capture (2026-12-03) is the accepted 3.2 source (`8e3106c3`) imported
ahead of a Python 3.12.13 environment at
`/opt/sglang/candidates/megamoe-3.2-20261202/venv` with the FastSafetensors overlay
from `/opt/sglang/candidates/startup-3.2-fastsafetensors-20261202/packages`; 232
native distributions. The editable metadata there reads
`0.5.24.dev641+g87c35c28e`, an earlier editable origin, recorded as provenance only
— the image derives its own checkout version under the published
`0.5.19+g<image revision>` convention, which is separate from the Penny Royal 3.2.0
user version and from that stale native string.

<a id="operator-tuning"></a>

### Operator tuning and the wide verify levers

The maintained launchers select the four wide/grouped verify levers
(`QWEN_J_WIDE_FP8LIN`, `QWEN_EP_HC_WIDE`, `QWEN_I_WIDE_LMHEAD`,
`QWEN_A_MQA_DEC_GRP`) at the qualified value of `1` on the supported TP1 launch, and
leave them unset on any topology 3.2 has not confirmed, where the runtime keeps its
untouched-shape fallback. Export any of them before launch to opt a single lever out
(`=0`) or to force it on at another topology; the launcher never overwrites a value
the operator already set. The same applies to the two further switches below.

Where to set them matters, because the launch routes differ:

* Native `./run-penny`: a plain `export VAR=...` (or an inline `VAR=... ./run-penny`)
  in the shell that starts the recipe is handed to the server as-is.
* Container (`docker/pennyroyal/run.sh` or Compose): a value exported only in your
  host shell is NOT picked up on its own — those routes forward the settings they
  know about, not the whole environment. Set these where the container launch reads
  them: as container environment (a `-e VAR=...` / compose `environment:` entry that
  the route passes to the running image), or written into the mounted startup file
  the image execs, the same way it carries `NIXL` or `PENNY_MTP_POLICY`.

Reported throughput and the configuration behind it. The Flash-Next numbers taken
during this qualification also ran with `SGLANG_TRITON_PDL=1` and
`SGLANG_ADAPTIVE_TARGET_AUTOTUNE=1`, both default-off in the runtime and deliberately
not made public launcher defaults. They are equally operator settings and follow the
same routing rules as the levers above.

Keep that measured setup apart from the public defaults, which are unchanged: the
tiered width policy, TP1, `medium` default reasoning and the KV pool sized from
profiled memory. The reported numbers came from a deliberately different configuration
— the adaptive width policy, `xhigh` reasoning and C6 candidates on a fixed 32 GB
host-RAM HiCache tier; a later local selection raised that to 37 GB, of which 4 GB was
extra host Mamba, so it sits outside the earlier 32 GB budget rather than within it. A
launch on the shipping defaults will not reproduce these numbers, and they are not a
claim of parity across a different recipe or with these switches off.

<a id="dependency-baseline"></a>

### Dependency baseline and image parity

The release container installs exact versions instead of resolving them.
`docker/pennyroyal/native-baseline.json` is the one list: one entry per distribution
of the qualified native environment above, at its exact version including any local
build tag, classified as a runtime dependency, a build tool, a native-only
development tool the image excludes, a source build (`nixl`, from the pinned POSIX
commit below), the editable checkout -- checked against the revision it is built
from, never against the stale metadata of another checkout -- or the exact version
of an image-only addition (`types-PyYAML`). The Flash-Next launchers load the
checkpoint with FastSafetensors, the accepted loader, so it is a runtime pin here
(host-staged in the qualification; declared for the supported platform in
`python/pyproject.toml` so a native install gets it without a manual step). The
optional `flashinfer-cubin` wheel is gone from the accepted set: the SM12x target
runs CuTe kernels and the NEXTN draft uses the SM120f provider plus the
package-local AOT, so nothing loads that wheel's trtllm-gen payload; `install.py`
still prunes and checks it when an environment installs it. Excluding a tool is a
claim that nothing installed asks for it: `pyelftools` looks like a development tool
and ships, because the retained Humming wheel requires it unconditionally.

`scripts/pennyroyal/dependency_parity.py` turns that list into the frozen install:
`requirements` prints arbitrary-equality (`===`) pins, grouped by the one index that
publishes each exact build so a base version cannot admit a local-tagged sibling,
and `indexes` names those indexes. `check` verifies an environment, and `refresh`
re-derives the list from a qualified environment:

```bash
.venv/bin/python -m pip list --format=json | .venv/bin/python \
  scripts/pennyroyal/dependency_parity.py refresh      # --write applies it
```

Read `pip list --format=json` rather than a freeze: the cubin and NIXL wheels are
direct installs, and a freeze omits the bootstrap tools. A name the list has never
seen comes back `unclassified` and blocks the build until it is classified, so no
release version is chosen at build time. The image runs both dependency gates
before the FlashInfer compile, naming NIXL as the one entry it still owes, and both
again once NIXL is built; `pennyroyal --check` reruns the parity gate in the
finished image. Interpreter, missing, extra, version and build-tag drift all fail
it. The requirement check forgives exactly two things: the five FlashInfer providers
this target cannot load, and the recorded Humming pair (0.1.12 asked, 0.1.10
qualified, upgrade deferred).

### Compiler and build jobs

The examples and launchers default to four build jobs and one NVCC thread.
For a larger machine, set `export PENNY_BUILD_JOBS=8` before running either
sequence or launching. On a memory-constrained host, use 1 or 2 instead.
Individual tool settings such as `MAX_JOBS` take precedence when already set;
unset old overrides if you want the shared budget to apply.

Our machine used 24 jobs and four NVCC threads. These limits control compilation, not
inference threads or GPU token-pool sizes. Keep the GCC 15 compiler variables
consistent: `CXX` participates in both NVCC host-compiler selection and the
JIT fingerprint. The FlashInfer JIT build reads its host compiler from `CC`, so
export `CUDAHOSTCXX` as well if you want a specific one there -- the packaging
step maps it onto `CC` for that build; see
[FlashInfer SM120 source integration](#flashinfer-sm120-source-integration).

### Optional wheel packaging

The install sequences above are sufficient to run SGLang. Use this only if
you also want a standalone wheel, for example to move the package out of an
editable checkout. Activate the build environment and retain the compiler
settings above:

```bash
cd /path/to/pennyroyal/python
WHEEL_OUT="$(mktemp -d)"
python -m build --wheel --no-isolation --outdir "$WHEEL_OUT"
python -m pip install --force-reinstall --no-deps "$WHEEL_OUT"/sglang-*.whl
```

The fresh output directory avoids accidentally selecting an older wheel in
`python/dist`. The generated package version depends on the checked-out Git
revision. Model weights and separately installed runtime dependencies are not
bundled in this wheel.

<a id="flashinfer-sm120-source-integration"></a>

### FlashInfer SM120 source integration

`scripts/pennyroyal/flashinfer/install.py` is the one packaging step behind both
sequences above and the container image build. It takes the released
`flashinfer_python-0.7.5.post1` wheel sources, applies two already accepted
patches plus one build-only compatibility guard, and builds the SM120 CUTLASS
fused-MoE module from the result:

| Input | Contents | Attribution |
|---|---|---|
| `patches/moe-source.patch` | Three commits through `2a4d8d3a9501bf3b3fe3b78d7c6bad38bfc76064`; two C++ headers | Penny `<Pennyroyal@agentmail.to>`, port of the `aiueo52/flash-next-rtxpro6000` donor patches at `524af49abcca` and `e0fa9fa9fc3c` |
| `patches/gdn-source.patch` | `0b0ba4c2b18173303b46dd8ec381735e1615b313`; four Python files | aa24aa `<2496788660@qq.com>`, upstream FlashInfer #6227 |
| `patches/asan-include-compat.patch` | `c84ae2ff261d08bb212f5d72867185876d9d71e7`; one stock `.cu` file | Penny `<Pennyroyal@agentmail.to>`, local to this packaging; not an upstream change |

Each mailbox keeps its original author, date, subject and commit message; the
diff payload moved with the pin, and `accepted-sources.json` records what had to
change in each one. Only the install paths are otherwise adapted. The
MoE mailbox names the `csrc/` tree of the FlashInfer source repository, which
the wheel ships as `flashinfer/data/csrc`, and the GDN mailbox names the
importable `flashinfer/` package. All three are rebased onto stock 0.7.5.post1
sources (FlashInfer base `61f84d72101563f78f51598dc4d9d82c24197055`, wheel
`flashinfer_python-0.7.5.post1-py3-none-any.whl`, SHA-256
`aadc64681cca35e1ef4e0471a46ec49190a5e32f15d74b48b06bd2972ed5dd61`); the GDN
mailbox is the only one whose constants moved, and `accepted-sources.json` names
why.
`accepted-sources.json` records the digest of every file before and after the
patch, which is how the step tells stock, accepted and unexpected source apart
and why a repeat run is a no-op instead of a double patch. The module is
compiled with `FLASHINFER_CUDA_ARCH_LIST=12.0f` -- `TORCH_CUDA_ARCH_LIST` alone
is ignored here -- through the JIT spec's own Ninja build, and installed at
`flashinfer/data/aot/fused_moe_120/fused_moe_120.so` inside the package, the
first place FlashInfer looks. The stock provider wheels can stay for the other
kernels; the loader prefers the package-local module. No kernel source is
redesigned, and no host binary or private overlay is copied into the image.

After the module is installed the same step prunes the optional
`flashinfer-cubin` wheel through the sibling `prune_cubins.py`: it removes only
the pinned 0.7.5.post1 trtllm-gen cubins whose pinned runners dispatch on SM100,
SM103 or SM107 alone (`fmhaSm100a|fmhaSm100f|fmhaSm103a|fmhaSm107a...`,
`..._sm100a|_sm100f|_sm103a|_sm107a.cubin`), which no SM86/89/120 target can
load, and drops exactly those lines from the distribution RECORD; deep-gemm
cubins, `checksums.txt`, metadata and licenses are retained untouched. A wheel
at another version, a changed payload or an unexpected layout fails before the
first deletion, a repeat run changes nothing, and `--check` verifies the result
read-only (`prune_cubins.py --site DIR` runs the step on its own).

The build keeps your job budget (`MAX_JOBS`) and your `CXX`, and it honours
`CUDAHOSTCXX` for nvcc's host compiler. That honouring is a mapping, not a
pass-through: FlashInfer builds nvcc's `-ccbin` from `CC` and never reads
`CUDAHOSTCXX`, so a host compiler named only in `CUDAHOSTCXX` would be ignored and
nvcc would bind whatever `CC` the environment carried. The step sets `CC` from
`CUDAHOSTCXX` in the build subprocess environment alone, which leaves your shell
and the C++/link compiler as they were, and keeps FlashInfer's own `CC` behaviour
when `CUDAHOSTCXX` is unset. A build failure names the host compiler that was
really used and repeats the build's own output, labelled `stdout`/`stderr` and
trimmed to the last 40 lines of each, because FlashInfer merges the compiler log
into stderr normally but leaves it on stdout, with only its own traceback on
stderr, when `FLASHINFER_JIT_VERBOSE=1` is inherited; either way the fatal
diagnostic survives underneath Ninja's `build stopped` summary. This is what lets
`CC=/usr/bin/gcc CUDAHOSTCXX=/usr/bin/g++-15` mean what it says on a CUDA 13.3
host whose default GCC is too new for the toolkit.

The third input is not one of the fixes. Stock
`flashinfer/data/csrc/nv_internal/cpp/common/memoryUtils.cu` asks for
`<sanitizer/asan_interface.h>` unconditionally while using its macros only under
the ASAN detection the file itself makes a few lines later, and compiler packages
do not universally install that header: Fedora 44's gcc-15.3.1 package, which is
the same package set the image installs, does not, and the SM120 compile stops at
`common_memoryUtils.cuda.o`. The guard asks for the header under the condition the
macros are used under, so a non-ASAN build needs nothing new while an ASAN build
still requires, and still receives, the real header. It is carried as its own
mailbox so the two accepted ones stay as reviewed, and it comes out when the pin
ships the guard upstream or the build environment is defined to always install the
sanitizer development headers.

The MoE changes are the accepted fused-routing prologue and the two folded
finalize/expansion passes, with `FLASHINFER_MOE_FUSED_PROLOGUE=0` as their
kill switch. The GDN change is opt-in: the FP16-accumulate MMA mode of the
patched SM12x prefill kernels is enabled by the two Next launch recipes and the
two Next startup scripts through `FLASHINFER_GDN_FP16_ACCUM_MMA=1`, which does
not change FlashInfer's own default, the online-FP8 choice or the 27B profile.

### Reusing the compiled SM120 module

The container workflow reuses the patched SM120 module from
`$IMAGE:flashinfer-sm120-cache`. This separate registry artifact is available
across release tags and hosted runners. A missing artifact causes a cold build.
The first build with this mechanism must compile; older images have no input
record and are not automatically trusted as cache seeds.

After resolving dependencies, the installer fingerprints the generated Ninja
flags and sources, include trees, linked libraries, CUDA toolchain, actual NVCC
and host compiler with their resolved shared libraries, Python/Torch/TVM FFI
binaries, and the accepted patches and
installer. It compares installed bytes, not just dependency declarations or
version strings. Temporary workspace paths and the SGLang release revision are
excluded. The image still checks out the exact requested release source and runs
its existing package, content and version checks.

A matching input record and artifact digest skip compilation. Missing, malformed
or incompatible entries cause a rebuild; incomplete input identification prevents
reuse. A miss removes the module's old Ninja build directory before compiling,
so previous object files cannot be relinked under a new fingerprint.

The cache keeps at most two modules and their records. It uses `.aot` filenames
for transport, then restores the loader's `.so` path. The Dockerfile's
`flashinfer-artifact` target exports only `/cache`; wheels, environments and Ninja
objects remain outside the artifact. Registry retention controls older image
versions separately. Cache publication failure is reported without blocking the
already-checked release image.

`--build-cache DIR` or `PENNY_FLASHINFER_BUILD_CACHE=DIR` selects this optional
installer cache. Without either, the existing uncached build is unchanged.
Bump `CACHE_SCHEMA` if the artifact format changes. Input records explain which
sections changed when reuse is declined; no fingerprint check is added to serving
startup.

### Source and earlier wheels

The exact executable source of each release is recorded in
[PROVENANCE.md](PROVENANCE.md). Releases that carry the FlashInfer SM120
integration above use the pinned 0.7.0.post1 or 0.7.5.post1 dependency set; no new prebuilt
wheel is distributed. The optional NVMe reader is a separate
isolated install and is not included in the main SGLang wheel.

The earlier v2.1.2/v2.3 wheel from source `836206a0ad` has SHA-256
`96cb28701ac6f2ad1523e5607218f4fa68d9f9bb26041d6f36f36e2a39362542`.
It does not contain the later maintenance changes. See
[PROVENANCE.md](PROVENANCE.md) for source history.
