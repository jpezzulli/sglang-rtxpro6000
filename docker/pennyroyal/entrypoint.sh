#!/usr/bin/env bash
set -euo pipefail
# REPO_ROOT stays /opt/pennyroyal in the image; honouring a preloaded value is
# what lets the CPU handoff test exercise this exec path against a stand-in
# image root instead of a copy of these six lines.
export REPO_ROOT="${REPO_ROOT:-/opt/pennyroyal}"
export SGLANG_EXE="$REPO_ROOT/.venv/bin/sglang"
export PYTHON="$REPO_ROOT/.venv/bin/python"
export PYTHONPATH="$REPO_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export CACHE_BASE="${CACHE_BASE:-/cache}"
export NIXL_STORAGE_BASE="${NIXL_STORAGE_BASE:-/nixl}"
export PENNY_PLE_PLUGIN_DIR="$REPO_ROOT/.ple-nvme"

# Compose forwards optional knobs with empty defaults; an empty passthrough
# must behave exactly like an unset variable (qualified defaults, untouched
# NCCL env), so normalize them away before the recipes read them.
for optional in PENNY_REASONING_EFFORT TP_SIZE NCCL_P2P_DISABLE PENNY_MTP_POLICY \
    PENNY_MM_PREPROCESS_CACHE_DIR PENNY_MM_PREPROCESS_CACHE_SIZE_MB SERVED_MODEL_NAME \
    PENNY_MOE_RUNNER_BACKEND QWEN_J_WIDE_FP8LIN QWEN_EP_HC_WIDE QWEN_I_WIDE_LMHEAD \
    QWEN_A_MQA_DEC_GRP; do
  if [[ -z ${!optional:-} ]]; then unset "$optional"; fi
done

# TileLang keeps its compiled kernels under $HOME unless told otherwise, and
# runc gives a UID with no passwd entry HOME=/, so its default lands on an
# unwritable /.tilelang and the import aborts (#65). Route it onto the durable
# mount before any route dispatches, so an exec'd startup script inherits the
# same answer as a built-in profile; CACHE_BASE defaults to /cache above, so the
# untouched image still keeps its kernels on the /cache mount. Nothing bakes a
# value into the image: an explicit operator path must always be the operator's,
# and a baked default could not be told apart from one.
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$CACHE_BASE/tilelang}"

# Set before dispatch so SGLang imports prometheus_client against it: the
# per-worker *.db metrics files then land on the /dev/shm both launchers already
# provision instead of host-backed /tmp, in one fresh private directory holding
# only this server's metrics. A failed mktemp leaves the variable unset so
# SGLang's ordinary temp-directory fallback serves; an explicit operator path is
# kept verbatim.
if [[ -z ${PROMETHEUS_MULTIPROC_DIR:-} ]]; then
  unset PROMETHEUS_MULTIPROC_DIR
  if metrics_dir=$(mktemp -d /dev/shm/sglang-metrics.XXXXXX 2>/dev/null); then
    export PROMETHEUS_MULTIPROC_DIR="$metrics_dir"
  fi
fi

profile="${1:-next}"
if (( $# )); then shift; fi
case "$profile" in
  --help|-h)
    printf '%s\n' \
      'Pennyroyal container' \
      '  next          Flash-Next NVFP4 + FR-Spec/native NEXTN MTP (default)' \
      '  next-plain    Flash-Next NVFP4 + native NEXTN MTP without FR-Spec' \
      '  next-dflash2  Flash-Next NVFP4 + DFlash2 (DFLASH, FR-Spec, routed widths) (deprecated)' \
      '  27b           Qwen3.8-27B FP8 + DFlash2 (deprecated)' \
      '  --check       Check installed packages and POSIX plugin without a GPU' \
      '  exec CMD      Run an explicit utility command inside the image' \
      'The native-MTP Flash-Next profiles (next, next-plain) are the only ones' \
      'maintained as of 3.2; next is the default. 27B and both DFlash2 profiles' \
      'are deprecated but still selectable, and a saved selection keeps working.' \
      'Set TARGET_MODEL; the DFlash2 profiles also need DRAFT_MODEL. Mount model' \
      'directories read-only and writable /cache and /nixl directories. See the' \
      'container guide.'
    exit 0 ;;
  --check) exec "$PYTHON" "$REPO_ROOT/docker/pennyroyal/check_install.py" ;;
  exec)
    (( $# )) || { echo 'exec requires a command' >&2; exit 2; }
    exec "$@" ;;
  next-dflash2) recipe=serve-flash-next-dflash2.sh ;;
  next) recipe=serve-flash-next-frspec.sh ;;
  next-plain) recipe=serve-flash-next.sh ;;
  27b) recipe=serve-qwen38-27b-dflash2.sh ;;
  *) echo "Unknown profile: $profile (use --help)" >&2; exit 2 ;;
esac
# One argument is not a recipe setting: `--moe-scale-selector` is the marker a launcher
# adds when it was handed an explicit expert-scale selector, so the image is asked to
# prove it can carry one instead of resolving the topology default over the request. An
# image published before the selector has no case for it and fails above, on the rule it
# already had for arguments it does not take; an image that has it is checked here against
# its own helper, so the promise is about behaviour and not about a version string.
moe_scale_selector_required=""
for argument in "$@"; do
  case "$argument" in
    --moe-scale-selector)
      if [[ -n "$moe_scale_selector_required" ]]; then
        echo '--moe-scale-selector given twice' >&2; exit 2
      fi
      moe_scale_selector_required=1 ;;
    *)
      echo "Unexpected argument: $argument (recipes take settings from the environment;" >&2
      echo ' see --help).' >&2; exit 2 ;;
  esac
done
if [[ -n "$moe_scale_selector_required" ]]; then
  grep -q 'flashinfer_sm12x_nvfp4_penny' "$REPO_ROOT/configs/pennyroyal/qfn-execution.sh" 2>/dev/null || {
    echo 'This image was asked to carry an MoE expert-scale selector and cannot: its' >&2
    echo 'launch helper does not read PENNY_MOE_RUNNER_BACKEND, so it would resolve the' >&2
    echo 'runner from the topology alone. Run an image built from a source that carries' >&2
    echo 'the selector, or unset PENNY_MOE_RUNNER_BACKEND to accept that default.' >&2
    exit 1
  }
fi
for directory in "$CACHE_BASE" "$NIXL_STORAGE_BASE"; do
  if [[ ! -d "$directory" || ! -w "$directory" ]]; then
    echo "Mount a writable directory at $directory for container UID $(id -u)." >&2
    exit 1
  fi
done
# The kernels directory is part of the durable mount, so it is prepared once the
# roots above have been checked writable (a missing mount keeps its own error).
mkdir -p "$TILELANG_CACHE_DIR"
# Docker/NVIDIA select the permitted host GPUs. Preserve all of those logical
# devices so an optional cuda:1 media processor is not hidden by the recipes'
# native single-GPU default. An explicit CUDA_VISIBLE_DEVICES still wins.
# The FR-Spec profile is the one route that does not pay a separate interpreter
# for that answer: its recipe already names every device the launch needs (a
# logical device per model rank, plus a dedicated media device outside them) and
# its launcher counts the grant through the same torch view the server gets,
# before it reads a weight. A container that was granted no GPU at all is
# reported there.
if [[ -z ${CUDA_VISIBLE_DEVICES:-} && "$profile" != next ]]; then
  CUDA_VISIBLE_DEVICES="$("$PYTHON" -c 'import torch; print(",".join(map(str, range(torch.cuda.device_count()))))')"
  [[ -n "$CUDA_VISIBLE_DEVICES" ]] || {
    echo 'No NVIDIA GPU is visible. Check the host Container Toolkit and GPU selection.' >&2
    exit 1
  }
  export CUDA_VISIBLE_DEVICES
fi
exec bash "$REPO_ROOT/configs/pennyroyal/$recipe"
