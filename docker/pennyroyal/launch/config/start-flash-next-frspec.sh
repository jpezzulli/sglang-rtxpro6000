#!/usr/bin/env bash
# Pennyroyal Flash-Next with FR-Spec and the NIXL FILE tier (the default
# profile of the released image): startup settings for the prebuilt container.
#
# This is an ordinary SGLang startup script. Edit your settings below, then
# start it: ./run.sh (this file is the launcher's default). The launcher mounts
# this directory read-only at /config and the image's existing entrypoint runs
# 'exec bash /config/<this file>'.
#
# Nothing here is copied out of the image: the SGLang runtime and virtualenv,
# the shared launcher helpers, the pinned chat template, the pinned FR-Spec
# token map and the NIXL POSIX build all stay inside it and are reached through
# REPO_ROOT (the image's /opt/pennyroyal).
#
# The launch flags, namespace fields and pinned assets below are the ones the
# qualified configs/pennyroyal/serve-flash-next-frspec.sh recipe uses; keep
# them in step if you change one, and review the watermarks in
# nixl-posix-frspec.toml for your own filesystem.
set -euo pipefail

# --- Your settings ----------------------------------------------------------
# Quote a value that contains a space.
# Container paths: this directory's host counterpart is mounted at /models.
TARGET_MODEL="/models/RadixArk-Qwen3.8-Flash-Next-NVFP4"
# Host-RAM HiCache tier in decimal GB (SGLang sizes the pool at GB * 1e9).
HICACHE_SIZE_GB=32
# TP1 is the qualified topology; TP_SIZE=2 also needs run.sh --gpu 0,1. On TP2 the
# two-rank execution stack the 3.2.0-tp2-test image measured is the default from
# this release on: the SM12x NVFP4 target runner, all four wide verify levers
# (QWEN_J_WIDE_FP8LIN, QWEN_EP_HC_WIDE, QWEN_I_WIDE_LMHEAD, QWEN_A_MQA_DEC_GRP) and
# the 0.94 static memory fraction that launch was measured at, where the recipe's
# 0.97 ran the second cold prefill out of memory. All three belong to this file and
# the image it runs on: keep an older copy of this file, or run it inside an image
# pinned before 3.2.1, and the launch stays the one you already had. Export
# PENNY_MOE_RUNNER_BACKEND here or in the container environment to select
# flashinfer_cutlass or flashinfer_sm12x_nvfp4 explicitly. Set a lever to 0 to
# turn it off. The fraction the helper selects is on the launch line below,
# yours to change. HC MIX2 runs there over its 17..64 verify rows only. The two-card
# reports are community evidence, not a Penny qualification.
TP_SIZE=1
# RAM keeps the original checkpoint and PLE path; nvme needs the prepared
# snapshot plus run.sh --nvme-ple (see tools/ple_nvme/README.md).
PENNY_PLE_BACKEND=ram
# cpu keeps vision work off the model GPU; cuda:N needs that extra device.
export SGLANG_MM_PREPROCESS_DEVICE=cpu
# Optional shared image preprocessing cache (off by default): one private
# directory the tokenizer workers share, and the MiB budget it may use. Both
# blank keeps today's launch; a budget alone is the existing per-worker cache
# (0 turns it off) and a directory needs a positive budget. /cache/<name> and
# /dev/shm/<name> are the two places this container can already write, and a
# directory keeps the budget its index recorded: change the budget, point at a
# fresh directory. This line decides, the same way the lines around it decide
# capacity and the width policy: edit it here, or save the answer with
# ./configure-penny --container, which writes it into this file.
PENNY_MM_PREPROCESS_CACHE_DIR=
PENNY_MM_PREPROCESS_CACHE_SIZE_MB=
# Disk tier: on (the qualified default) adds the NIXL FILE backend under
# /nixl. off keeps the GPU radix cache and the host-RAM HiCache tier above and
# drops only the disk tier: no NIXL root, config, namespace derivation or
# storage-backend argument, and no data removal. run.sh decides separately
# whether /nixl is mounted; the two choices have to agree.
NIXL=on
# Flash-Next request/state capacity. Blank leaves the pair to the image's
# topology resolution: the FR-Spec single-GPU default is 7 requests and 36
# slots, every other topology stays 4/24, and an image predating the
# resolution reads the blanks as 4/24, the pair this file always shipped.
# Fill the lines in to choose your own. No KV cap is requested here: the pool
# is sized from the memory the engine profiles. To cap it, give
# MAX_TOTAL_TOKENS a positive, page-64-aligned value either below or as
# '-e MAX_TOTAL_TOKENS=...' in run.sh; a setting in this file
# wins over that argument.
MAX_RUNNING_REQUESTS=
MAX_MAMBA_CACHE_SIZE=
# Native-MTP width policy: tiered (block 8 at one running request, block 4 at
# two or more), adaptive (the v3.0.2 policy: block 4 or 8 at one request under
# the existing hold, block 4 at two or more) or fixed-w4 (block 4 at every
# concurrency). Blank leaves the choice to the same image resolution: the
# single-GPU FR-Spec launch is selected at fixed-w4, every other launch stays
# tiered, and an image predating the resolution reads the blank as tiered.
# This line decides the policy, the same way the lines around it decide
# capacity: change it here (or save it with ./configure-penny --container,
# which writes your choice into this file) and restart.
PENNY_MTP_POLICY=
# ----------------------------------------------------------------------------

export NUMPY_MADVISE_HUGEPAGE=0
# The launcher may forward the operator's saved choice; unset keeps the
# qualified default, exactly like configs/pennyroyal/serve-flash-next.sh.
export SGLANG_FORWARD_UNKNOWN_TOOLS="${SGLANG_FORWARD_UNKNOWN_TOOLS:-true}"
case "$SGLANG_MM_PREPROCESS_DEVICE" in
  cpu) IMAGE_PROCESSOR_BACKEND=pil ;;
  cuda:*) IMAGE_PROCESSOR_BACKEND=torchvision ;;
  *) echo "Choose SGLANG_MM_PREPROCESS_DEVICE=cpu or cuda:N" >&2; exit 1 ;;
esac
# Expert block scales of the SM12x NVFP4 target MoE: packed scales on TP1, the model’s default scales on TP2.
# The choice is the runner name, one selection at startup: flashinfer_sm12x_nvfp4
# keeps each Flash-Next layer's E4M3 expert block scales in their default format,
# and flashinfer_sm12x_nvfp4_penny keeps them in a 4-bit range-plus-literal container --
# tile-ordered gate and up beside a physically ordered down -- which the decode kernel
# decodes in place, so no layer holds its scales twice.
# The modular prefill chain reads uncompressed scales only where its own producers cannot stage
# the container, and every launch of the qualified TP1 policy stages it in the kernel: the
# canonical scratch the packed bytes are verified against is therefore sized and reported
# during the weight load and handed back before the KV pool is profiled. A launch that
# forces the native chain (explicit PDL, or a clamped SwiGLU) could still reach a dispatch
# that expands, and keeps that scratch resident instead.
# The representation changes; the numbers do not: a packed layer's staged scale tiles and
# expanded bytes are the incumbent bytes, so the cache namespace names nothing new.
# Startup-only: a packed launch that cannot keep one scratch consistent (TP above 1, a
# quantized draft, pdmux or batch overlap, the CUDA-IPC weight cache, CPU offload) is refused
# rather than left quietly uncompressed, and every hot weight update is refused. The
# unquantized FR-Spec draft, the DFlash2 profiles and the 27B startup file never select it.
# Unset selects the packed default at TP1; pass -e PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4
# to keep the model’s default scales there, the FR-Spec TP2 default. The name is the only
# input this choice has: the private packing flag this selector replaces is retired, read by
# neither launcher nor server. An image built before the selector has no case for
# an explicit packed request. With no selection, a pinned image keeps its own default.
# python/sglang/srt/layers/moe/moe_runner/sm12x_csf.py.

# Accepted FlashInfer GDN fix: the image's patched SM12x delta-rule prefill
# kernels run in FP16-accumulate MMA mode, the qualified default of the
# Flash-Next profiles. Exported before Python imports FlashInfer. Set it to 0
# here, or pass -e FLASHINFER_GDN_FP16_ACCUM_MMA=0, to opt out; FlashInfer's own
# default stays off and the 27B startup file never sets it.
export FLASHINFER_GDN_FP16_ACCUM_MMA="${FLASHINFER_GDN_FP16_ACCUM_MMA:-1}"

# The mode changes the GDN computation, so it is cache identity: the resolved
# value (not the raw string) goes into the NIXL namespace fields below, and
# anything but the literal 1 is the released FP32-accumulate representation.
GDN_FP16_ACCUM_MMA=off
if [[ "$FLASHINFER_GDN_FP16_ACCUM_MMA" == 1 ]]; then GDN_FP16_ACCUM_MMA=on; fi

CONFIG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-/opt/pennyroyal}"
IMAGE_CONFIGS="$REPO_ROOT/configs/pennyroyal"
SGLANG_EXE="${SGLANG_EXE:-$REPO_ROOT/.venv/bin/sglang}"
PYTHON="${PYTHON:-$(dirname "$SGLANG_EXE")/python}"
# /cache and /nixl are the container mount points run.sh publishes.
CACHE_BASE="${CACHE_BASE:?Set CACHE_BASE to the durable compiler-cache root}"
case "$NIXL" in
  on|off) ;;
  *) echo "NIXL must be on or off; got '$NIXL'" >&2; exit 1 ;;
esac
required_executables=("$SGLANG_EXE" "$PYTHON")
writable_dirs=("$CACHE_BASE")
# Disk tier off needs no NIXL root, no NIXL config and no namespace
# helper: the settings block above stays the only source of truth.
if [[ "$NIXL" == on ]]; then
  NIXL_STORAGE_BASE="${NIXL_STORAGE_BASE:?Set NIXL_STORAGE_BASE to the FILE cache root}"
  NIXL_CONFIG="${NIXL_CONFIG:-$CONFIG_DIR/nixl-posix-frspec.toml}"
  NAMESPACE_HELPER="$REPO_ROOT/scripts/pennyroyal/derive_namespace.py"
  required_executables+=("$NAMESPACE_HELPER")
  writable_dirs+=("$NIXL_STORAGE_BASE")
fi

# The image resolves the blank capacity and width settings above, before the
# shared capacity file and the policy selector read them: single-GPU FR-Spec
# takes its own pair and width, every other call keeps the fallbacks those
# files state, an image predating the helper falls back from blank to 4/24
# tiered, and values stated in this file are honored as by anything else. The
# topology is validated here, ahead of every file whose answer it decides.
if [[ ! "$TP_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "TP_SIZE must be a positive integer" >&2
  exit 1
fi
source "$IMAGE_CONFIGS/qfn-execution.sh"
if declare -F pennyroyal_frspec_tp1_defaults > /dev/null; then
  pennyroyal_frspec_tp1_defaults "$TP_SIZE"
fi
source "$IMAGE_CONFIGS/chat-template.sh"
source "$IMAGE_CONFIGS/request-capacity.sh"
source "$IMAGE_CONFIGS/reasoning-effort.sh"
# The image preprocessing cache is the one 3.1.6 setting block a container can ask
# for and not get: an image pinned to an older release carries no helper file, and
# with nothing asked for the launch has to stay the launch that image always gave.
# Anything asked for is refused by name rather than quietly ignored.
PENNY_MM_PREPROCESS_CACHE_ARGS=()
if [[ -n "${PENNY_MM_PREPROCESS_CACHE_DIR:-}${PENNY_MM_PREPROCESS_CACHE_SIZE_MB:-}" ]]; then
  if [[ ! -r "$IMAGE_CONFIGS/mm-preprocess-cache.sh" ]]; then
    echo "the image preprocessing cache settings need $IMAGE_CONFIGS/mm-preprocess-cache.sh, which this image does not carry; launch without PENNY_MM_PREPROCESS_CACHE_DIR and PENNY_MM_PREPROCESS_CACHE_SIZE_MB, or use the v3.1.6 image" >&2
    exit 1
  fi
  source "$IMAGE_CONFIGS/mm-preprocess-cache.sh"
  pennyroyal_mm_preprocess_cache_args
fi
source "$IMAGE_CONFIGS/tp-devices.sh"
# Name the release and its source before any preflight step can fail.
source "$IMAGE_CONFIGS/startup-summary.sh"
pennyroyal_version_banner

# Pin the qualified map and tokenizer: a different ID mapping changes draft
# proposals and must never silently reuse this representation's cache namespace.
TOKEN_MAP="$IMAGE_CONFIGS/frspec/flash-next-64k.pt"
# The approved Next width policy ships as an ordinary --speculative-adaptive-config
# file. PENNY_MTP_POLICY names it in the settings block above — tiered (W8 =
# steps 7 at C1, W4 = steps 3 at every batch of two or more, the selector's own
# fallback), adaptive (the v3.0.2 policy, whose C1 candidates move under the
# existing hold and backoff) or fixed-w4 (steps 3 everywhere, the image's
# single-GPU FR-Spec default for a blank line) — and the same setting
# selects the launch maximum that can carry it, because a candidate wider than
# the launch width is refused, not resized, under captured graphs. The wider
# launch states keep the BS1 decode bucket, which the default spec-decode
# capture list already keeps. Like the map and template, the policy is an image
# asset under REPO_ROOT, not a /config copy the host may edit.
source "$IMAGE_CONFIGS/mtp-policy.sh"

CONTEXT_LENGTH=524288
PAGE_SIZE=64
# Select the qualified Flash-Next execution paths (TP-aware; see the helper). This
# call site is the one the two-card report measured, so it names its profile: that
# is what claims the TP2 SM12x runner, the four wide levers and the 0.94 fraction as
# one set, and the plain NEXTN startup file beside it passes nothing and keeps the
# policy it always had. The file itself was read above, where the blank settings
# needed answering first.
pennyroyal_select_wide_verify "$TP_SIZE" frspec
# An image only carries the launch code it was built with, and the helper here is the
# image's. An image published before the expert-scale selector resolves that selection
# itself, to the topology default, and has no case for the packed name at all: mounted onto
# one (or run through the generated launch) this file would boot the model’s default scales under
# an operator who asked for packed ones, which is the same silent ignore the selector
# exists to close. So ask, once the helper has had its turn, whether this image carried the
# name it was given, and refuse a request it dropped. An ordinary launch, and one that names
# the model’s default scales, are the launch this image ran before and after.
penny_moe_runner_requested="${PENNY_MOE_RUNNER_BACKEND:-}"
pennyroyal_frspec_moe_runner "$TP_SIZE" frspec
if [[ "$penny_moe_runner_requested" == flashinfer_sm12x_nvfp4_penny &&
      "${PENNY_MOE_RUNNER_BACKEND:-}" != flashinfer_sm12x_nvfp4_penny ]]; then
  echo "This image cannot serve PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4_penny: its" >&2
  echo "launch helper selected '${PENNY_MOE_RUNNER_BACKEND:-nothing}' instead and has no case" >&2
  echo "for the name at all. Run an image built from this source -- build it, or point" >&2
  echo "PENNYROYAL_IMAGE at one and rebuild the generated launch -- and select the packed" >&2
  echo "scales there. The model’s default scales still work on either image." >&2
  exit 1
fi
# An image pinned to an older release carries no fraction selector in its helper.
# The pair above then resolves on that image's own topology policy -- which it does,
# ignoring the profile name it has never seen -- and this line keeps the fraction
# this launch has always carried rather than failing on a function name that image
# never had: a startup file is read by whichever image the operator pointed at.
if declare -F pennyroyal_frspec_mem_fraction > /dev/null; then
  pennyroyal_frspec_mem_fraction "$TP_SIZE"
else
  export PENNY_MEM_FRACTION_STATIC=0.97
fi
# The tested internal group and its two extra arguments belong to the one
# eligible launch -- TP1 with the packed runner and the fixed W4 width, as just
# resolved -- and to nothing else. An image predating the helper exports
# nothing and appends nothing, and values exported ahead of this file survive.
PENNY_FRSPEC_TESTED_ARGS=()
if declare -F pennyroyal_frspec_tested_settings > /dev/null; then
  pennyroyal_frspec_tested_settings "$TP_SIZE"
fi
COMPUTE_DTYPE=bfloat16
KV_DTYPE=fp8_e4m3
MAMBA_SSM_DTYPE=bfloat16
MAMBA_CONV_DTYPE=bfloat16
MAMBA_TRACK_INTERVAL=64
PREFILL_CHUNK_SIZE=4096
if [[ ! "$HICACHE_SIZE_GB" =~ ^[1-9][0-9]*$ ]]; then
  echo "HICACHE_SIZE_GB must be a positive integer number of GB, got '$HICACHE_SIZE_GB'" >&2
  exit 1
fi
for path in "${required_executables[@]}"; do
  [[ -x "$path" ]] || { echo "Required executable missing: $path" >&2; exit 1; }
done
if [[ "$NIXL" == on ]]; then
  [[ -r "$NIXL_CONFIG" ]] || { echo "NIXL config missing: $NIXL_CONFIG" >&2; exit 1; }
fi
[[ -f "$TARGET_MODEL/config.json" && -f "$TARGET_MODEL/model.safetensors.index.json" ]] || {
  echo "Incomplete target checkpoint: $TARGET_MODEL" >&2
  exit 1
}
[[ -f "$TARGET_MODEL/tokenizer.json" ]] || {
  echo "Target tokenizer missing: $TARGET_MODEL/tokenizer.json" >&2
  exit 1
}
[[ -f "$TOKEN_MAP" ]] || { echo "FR-Spec map missing: $TOKEN_MAP" >&2; exit 1; }
# The image entrypoint checks these for its built-in profiles; the exec path
# leaves the roots this script actually uses to the script itself.
for directory in "${writable_dirs[@]}"; do
  if [[ ! -d "$directory" || ! -w "$directory" ]]; then
    echo "Mount a writable directory at $directory for container UID $(id -u)." >&2
    exit 1
  fi
done
mkdir -p "$CACHE_BASE"/{huggingface,torch,torchinductor,triton,cuda,flashinfer,sglang/jit}
if [[ "$NIXL" == on ]]; then
  mkdir -p "$NIXL_STORAGE_BASE"
fi

# Docker/NVIDIA select the permitted host GPUs. The exec entrypoint hands the
# launch to this script, so keep every granted device visible here instead of
# narrowing to the model's own ranks: an optional cuda:N media processor needs
# a device outside 0..TP_SIZE-1, and the TP guard below reads the same view.
# An explicit CUDA_VISIBLE_DEVICES still wins.
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_VISIBLE_DEVICES="$("$PYTHON" -c 'import torch; print(",".join(map(str, range(torch.cuda.device_count()))))')"
  [[ -n "$CUDA_VISIBLE_DEVICES" ]] || {
    echo 'No NVIDIA GPU is visible. Check the host Container Toolkit and GPU selection.' >&2
    exit 1
  }
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
export CC="${CC:-/usr/bin/gcc-15}" CXX="${CXX:-/usr/bin/g++-15}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-$CXX}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6 8.9 12.0+PTX}"
export PENNY_BUILD_JOBS="${PENNY_BUILD_JOBS:-4}"
export MAX_JOBS="${MAX_JOBS:-$PENNY_BUILD_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$PENNY_BUILD_JOBS}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$PENNY_BUILD_JOBS}"
export FLASHINFER_NINJA_JOBS="${FLASHINFER_NINJA_JOBS:-$PENNY_BUILD_JOBS}" FLASHINFER_NVCC_THREADS="${FLASHINFER_NVCC_THREADS:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-$PENNY_BUILD_JOBS}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export HF_HOME="$CACHE_BASE/huggingface" XDG_CACHE_HOME="$CACHE_BASE"
export TORCH_HOME="$CACHE_BASE/torch" TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/torchinductor"
export TRITON_CACHE_DIR="$CACHE_BASE/triton" CUDA_CACHE_PATH="$CACHE_BASE/cuda"
export FLASHINFER_WORKSPACE_BASE="$CACHE_BASE/flashinfer"
export SGLANG_CACHE_DIR="$CACHE_BASE/sglang" SGLANG_JIT_CACHE_DIR="$CACHE_BASE/sglang/jit"
# TileLang's compiled kernels belong with the other durable caches: a container
# UID with no passwd entry gets HOME=/, so TileLang's ~ default lands on an
# unwritable /.tilelang and the import aborts (#65). An explicit value wins.
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$CACHE_BASE/tilelang}"
mkdir -p "$TILELANG_CACHE_DIR"
# A PYTORCH_CUDA_ALLOC_CONF the launch environment already carries always
# decides (it outranks PYTORCH_ALLOC_CONF for CUDA), at any TP: a host that
# must run expandable segments off (issue #177) can pass the value verbatim,
# compound settings included, and a direct `docker run -e` reaches the startup
# process the same way. A container launcher that must not leak the variable to
# other profiles carries it here under PENNYROYAL_LAUNCH_CUDA_ALLOC_CONF, which
# only these Flash-Next NEXTN recipes read; a direct export still outranks it.
# Absent either, the default is per-topology: above TP1 the reported legacy IPC
# graph registration cannot export expandable-segments memory (#161), so the
# multi-GPU launch turns them off; the TP1 qualified default turns them on.
: "${PYTORCH_CUDA_ALLOC_CONF:=${PENNYROYAL_LAUNCH_CUDA_ALLOC_CONF:-}}"
if (( TP_SIZE > 1 )); then
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
else
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi
export SGLANG_NUMA_BIND_V2=false SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_MAMBA_CONV_DTYPE="$MAMBA_CONV_DTYPE"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# Long text prompts can use the tokenizers Rayon pool on the FR-Spec path.
# An explicit false keeps serial tokenization.
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"

# TP selects a topology, it never grants GPUs: refuse to launch when the
# requested ranks (plus a dedicated cuda:N preprocessor) exceed what is
# visible, instead of letting NCCL fail or the request be ignored.
pennyroyal_check_tp_devices "$TP_SIZE" "$SGLANG_MM_PREPROCESS_DEVICE"

# NVMe preflight imports Torch, Triton, FlashInfer and SGLang. Activate their
# durable cache locations before selecting the optional backend.
source "$IMAGE_CONFIGS/ple-backend.sh"
# The qualified TP1 fast-startup defaults (bulk expert placement in page-cache
# mode, the early RAM-PLE read, the packed-scale warm start under $CACHE_BASE)
# are the image helper's selection, so this file and the recipe it mirrors
# cannot drift, and every default yields to an exported value -- an explicitly
# empty cache directory included, which is the warm start's own opt-out. An
# image published before the selection carries no function to call and no
# reader for these names, so this ask, like the fraction selector's, leaves
# such an image the launch it has always given.
if declare -F pennyroyal_frspec_qualified_load > /dev/null; then
  pennyroyal_frspec_qualified_load "$TP_SIZE" "$PENNY_PLE_BACKEND"
fi
# No KV-token preset: unset or blank MAX_TOTAL_TOKENS (including the empty
# value Compose forwards) leaves the pool to the sizing SGLang profiles from
# the free memory, within the static memory fraction the launch line sets. A
# deliberate -e MAX_TOTAL_TOKENS=<page-aligned value> stays opt-in and is still
# validated; the qualified 824,384 tokens were the cap that boot asked for, and
# an uncapped FR-Spec pool has not been measured.
configure_max_total_tokens

TARGET_OVERRIDES='{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'
printf 'Pennyroyal profile: Flash-Next FR-Spec\n  runtime: %s\n  target: %s\n  token map: %s\n  cache root: %s\n  NIXL root: %s\n' \
  "$SGLANG_EXE" "$TARGET_MODEL" "$TOKEN_MAP" "$CACHE_BASE" "${NIXL_STORAGE_BASE:-off}"
echo "Verifying the pinned FR-Spec map and tokenizer..."
read -r TOKEN_MAP_SHA _ < <(sha256sum "$TOKEN_MAP")
[[ "$TOKEN_MAP_SHA" == becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25 ]] || {
  echo "FR-Spec map does not match the bundled checksum" >&2; exit 1;
}
read -r TOKENIZER_SHA _ < <(sha256sum "$TARGET_MODEL/tokenizer.json")
[[ "$TOKENIZER_SHA" == 0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3 ]] || {
  echo "Target tokenizer differs from the qualified FR-Spec tokenizer" >&2; exit 1;
}
SGLANG_REV="$(git -C "$REPO_ROOT" rev-parse --short=10 HEAD)"
PENNY_IDENTITY_PROBE="$("$PYTHON" -c 'import sys; import torch; from sglang.srt.utils import resolve_mm_preprocess_device; resolve_mm_preprocess_device(); from sglang.kernels.ops.gemm.sm120_online_fp8 import launch_precision; print(torch.__version__); print(launch_precision(sys.argv[1]))' "$TARGET_MODEL")"
TORCH_VERSION="$(printf '%s\n' "$PENNY_IDENTITY_PROBE" | sed -n 1p)"
# The namespace must name the EFFECTIVE precision, resolved before derivation
# through the same eligibility logic the runtime applies: automatic and
# explicit-on share the rowwise_fp8 identity (the legacy "true" named the old
# mixed-MXFP8 caches), while off and auto-off keep the untouched-weight
# identity. A probe that cannot answer falls back to the saved explicit choice.
ONLINE_FP8_PRECISION="$(printf '%s\n' "$PENNY_IDENTITY_PROBE" | sed -n 2p)"
case "$ONLINE_FP8_PRECISION" in
  rowwise_fp8|false) ;;
  *) if [[ "${SGLANG_SM120_ONLINE_MXFP8:-}" == true ]]; then ONLINE_FP8_PRECISION=rowwise_fp8; else ONLINE_FP8_PRECISION=false; fi ;;
esac
echo "Media preprocessing: $SGLANG_MM_PREPROCESS_DEVICE ($IMAGE_PROCESSOR_BACKEND); model GPU: cuda:0"
if [[ "$NIXL" == on ]]; then
  echo "Deriving NIXL namespace; checkpoint identity hashing may take time..."
  NIXL_STORAGE="$("$NAMESPACE_HELPER" \
    --base-root "$NIXL_STORAGE_BASE" \
    --slug "qwen3_8_flash_next_frspec_524k_nextn_${SGLANG_REV}" \
    --git-repo "$REPO_ROOT" \
    --model "target=$TARGET_MODEL" \
    --field "chat_template_sha256=$CHAT_TEMPLATE_SHA" \
    --field "image_processor_backend=$IMAGE_PROCESSOR_BACKEND" \
    --field "mm_preprocess_device=$SGLANG_MM_PREPROCESS_DEVICE" \
    --field "draft_token_map_sha256=$TOKEN_MAP_SHA" \
    --field "online_mxfp8=$ONLINE_FP8_PRECISION" \
    --field "context_length=$CONTEXT_LENGTH" \
    --field "tp_size=$TP_SIZE" \
    --field "page_size=$PAGE_SIZE" \
    --field "compute_dtype=$COMPUTE_DTYPE" \
    --field "target_kv_dtype=$KV_DTYPE" \
    --field "speculative_algorithm=NEXTN" \
    --field "speculative_num_steps=$PENNY_MTP_SPEC_STEPS" \
    --field "speculative_eagle_topk=1" \
    --field "speculative_num_draft_tokens=$PENNY_MTP_DRAFT_TOKENS" \
    --field "speculative_adaptive=true" \
    --field "speculative_adaptive_policy_sha256=$ADAPTIVE_SHA" \
    --field "speculative_draft_quantization=unquant" \
    --field "gdn_mtp_cache_mode=none" \
    --field "gdn_fp16_accum_mma=$GDN_FP16_ACCUM_MMA" \
    --field "hicache_io_backend=kernel" \
    --field "hicache_mem_layout=page_first" \
    --field "mamba_ssm_dtype=$MAMBA_SSM_DTYPE" \
    --field "mamba_conv_dtype=$MAMBA_CONV_DTYPE" \
    --field "max_mamba_cache_size=$MAX_MAMBA_CACHE_SIZE" \
    --field "max_running_requests=$MAX_RUNNING_REQUESTS" \
    --field "mamba_radix_cache_strategy=extra_buffer" \
    --field "mamba_track_interval=$MAMBA_TRACK_INTERVAL" \
    --field "linear_attn_decode_backend=flashinfer" \
    --field "linear_attn_prefill_backend=flashinfer" \
    --field "ple_offload_embedding=$PLE_OFFLOAD_EMBEDDING" \
    "${PLE_NAMESPACE_ARGS[@]}" \
    --field "qsa_compressed_hicache=true" \
    --field "chunked_prefill_size=$PREFILL_CHUNK_SIZE" \
    --field "target_model_overrides=$TARGET_OVERRIDES" \
    --field "torch_version=$TORCH_VERSION" \
    --field "cuda_arch=12.0")"
  export SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR="$NIXL_STORAGE"
  echo "NIXL FILE namespace: $NIXL_STORAGE"
else
  echo "NIXL disk tier: off; GPU radix cache and host-RAM HiCache only"
fi

# With the disk tier off only these three storage-backend arguments
# disappear; the GPU radix cache and the host-RAM tier above them stay.
HICACHE_STORAGE_ARGS=()
if [[ "$NIXL" == on ]]; then
  HICACHE_STORAGE_ARGS=(--hicache-storage-backend nixl \
    --hicache-storage-prefetch-policy timeout \
    --hicache-storage-backend-extra-config "@$NIXL_CONFIG")
fi

launch_args=(serve \
  --model-path "$TARGET_MODEL" \
  # The accepted loader: FastSafetensors (host-staged in the qualified run) reads
  # the host-RAM PLE / n-gram shards with the buffered CPU reader and the
  # header-selected NEXTN shards separately. Same flag the qualified
  # configs/pennyroyal/serve-flash-next-frspec.sh recipe passes, no host wrapper.
  --load-format fastsafetensors \
  --served-model-name "${SERVED_MODEL_NAME:-pennyroyal}" \
  --host 0.0.0.0 --port 8001 --tp "$TP_SIZE" \
  --dtype "$COMPUTE_DTYPE" --quantization modelopt_fp4 --kv-cache-dtype "$KV_DTYPE" \
  --mem-fraction-static "$PENNY_MEM_FRACTION_STATIC" \
  "${TOKEN_CAP_ARGS[@]}" --warmups=structured_output \
  --context-length "$CONTEXT_LENGTH" --json-model-override-args "$TARGET_OVERRIDES" \
  --page-size "$PAGE_SIZE" --max-running-requests "$MAX_RUNNING_REQUESTS" --sleep-on-idle \
  --chunked-prefill-size "$PREFILL_CHUNK_SIZE" \
  --mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype "$MAMBA_SSM_DTYPE" \
  --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" --gdn-mtp-cache-mode none \
  --linear-attn-decode-backend flashinfer --linear-attn-prefill-backend flashinfer \
  # The target MoE runner comes from the helper above, chosen once from TP_SIZE the
  # way the qualified configs/pennyroyal/serve-flash-next-frspec.sh recipe does: the
  # SM12x NVFP4 CuTe-DSL kernel at TP1 and at TP2, the incumbent CUTLASS kernel
  # above TP2 or when explicitly selected at TP2. The static fraction comes
  # from the same helper: 0.94 on the two-rank launch, 0.9733 as the candidate
  # default on the single device and 0.97 on every wider topology. The
  # unquantized NEXTN draft keeps flashinfer_cutlass through the runtime's own
  # default.
  --moe-runner-backend "$PENNY_MOE_RUNNER_BACKEND" \
  --mamba-track-interval "$MAMBA_TRACK_INTERVAL" \
  --enable-hierarchical-cache --hicache-size "$HICACHE_SIZE_GB" --hicache-host-memory-mode cache \
  --hicache-write-policy write_through --hicache-io-backend kernel \
  --hicache-mem-layout page_first "${HICACHE_STORAGE_ARGS[@]}" \
  "${PLE_ARGS[@]}" --trust-remote-code \
  --chat-template "$CHAT_TEMPLATE" --image-processor-backend "$IMAGE_PROCESSOR_BACKEND" \
  "${PENNY_MM_PREPROCESS_CACHE_ARGS[@]}" \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  # The thinking-filter and cache-report arguments of the tested selection only.
  "${PENNY_FRSPEC_TESTED_ARGS[@]}" \
  --enable-request-time-stats-logging --enable-metrics \
  --default-chat-template-kwargs "$DEFAULT_CHAT_TEMPLATE_KWARGS" \
  --speculative-algorithm NEXTN --speculative-num-steps "$PENNY_MTP_SPEC_STEPS" \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens "$PENNY_MTP_DRAFT_TOKENS" \
  --speculative-adaptive --speculative-adaptive-config "$ADAPTIVE_CONFIG" \
  --speculative-draft-model-quantization unquant \
  --speculative-token-map "$TOKEN_MAP" --watchdog-timeout 1800)
pennyroyal_startup_summary "${launch_args[@]}"
exec "$SGLANG_EXE" "${launch_args[@]}"
