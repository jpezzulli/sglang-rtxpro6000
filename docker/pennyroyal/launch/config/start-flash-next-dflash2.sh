#!/usr/bin/env bash
# Flash-Next NVFP4 + Qwen3.8-Flash-Next-DFlash2 with the NIXL FILE tier:
# startup settings for the prebuilt container image.
#
# This is an ordinary SGLang startup script. Edit your settings below, then
# start it: ../run.sh --startup config/start-flash-next-dflash2.sh. The launcher
# mounts this directory read-only at /config and the image's existing
# entrypoint runs 'exec bash /config/start-flash-next-dflash2.sh'.
#
# Nothing here is copied out of the image: the SGLang runtime and virtualenv,
# the shared launcher helpers, the pinned chat template and the NIXL POSIX
# build all stay inside it and are reached through REPO_ROOT.
#
# The launch flags, namespace fields and pinned assets below are the ones the
# qualified configs/pennyroyal/serve-flash-next-dflash2.sh recipe uses; keep them
# in step if you change one, and change the NIXL watermarks in nixl-posix.toml.
set -euo pipefail

# --- Your settings ----------------------------------------------------------
# Quote a value that contains a space.
# Container paths: this directory's host counterpart is mounted at /models.
TARGET_MODEL="/models/RadixArk-Qwen3.8-Flash-Next-NVFP4"
DRAFT_MODEL="/models/incoai-Qwen3.8-Flash-Next-DFlash2"
# Host-RAM HiCache tier in decimal GB (SGLang sizes the pool at GB * 1e9).
HICACHE_SIZE_GB=32
# TP1 is the qualified default. TP2 is expected to work; it has not been tested
# on two-GPU hardware. TP_SIZE=2 also needs run.sh --gpu 0,1.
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
# Flash-Next request/state capacity for a block draft: the qualified pair is 6
# requests/36 slots (the NEXTN recipes use 4/24).
MAX_RUNNING_REQUESTS=6
MAX_MAMBA_CACHE_SIZE=36
# Verification width is routed, not chosen: the bundled fixed-width policy gives
# block 6 to a single-request decode batch and block 4 to every batch of two or
# more, so the draft's conv layout follows one routed maximum (block 6) that the
# launch always asks for. There is no operator width knob on this profile.
# ---------------------------------------------------------------------------

export NUMPY_MADVISE_HUGEPAGE=0
# The launcher may forward the operator's saved choice; unset keeps the
# qualified default, exactly like configs/pennyroyal/serve-flash-next-dflash2.sh.
export SGLANG_FORWARD_UNKNOWN_TOOLS="${SGLANG_FORWARD_UNKNOWN_TOOLS:-true}"
case "$SGLANG_MM_PREPROCESS_DEVICE" in
  cpu) IMAGE_PROCESSOR_BACKEND=pil ;;
  cuda:*) IMAGE_PROCESSOR_BACKEND=torchvision ;;
  *) echo "Choose SGLANG_MM_PREPROCESS_DEVICE=cpu or cuda:N" >&2; exit 1 ;;
esac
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
  NIXL_CONFIG="${NIXL_CONFIG:-$CONFIG_DIR/nixl-posix.toml}"
  NAMESPACE_HELPER="$REPO_ROOT/scripts/pennyroyal/derive_namespace.py"
  required_executables+=("$NAMESPACE_HELPER")
  writable_dirs+=("$NIXL_STORAGE_BASE")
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

CONTEXT_LENGTH=524288
PAGE_SIZE=64
if [[ ! "$TP_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "TP_SIZE must be a positive integer" >&2
  exit 1
fi
COMPUTE_DTYPE=bfloat16
KV_DTYPE=fp8_e4m3
DRAFT_KV_DTYPE=fp8_e4m3
MAMBA_SSM_DTYPE=bfloat16
MAMBA_CONV_DTYPE=bfloat16
MAMBA_TRACK_INTERVAL=64
PREFILL_CHUNK_SIZE=4096
LINEAR_ATTN_VERIFY_BACKEND=flashinfer
SPECULATIVE_ALGORITHM=DFLASH
# Width routing policy (block 6 at one request, block 4 at two or more) and the
# qualified FR-Spec 64K token map are image/repo assets, read from $IMAGE_CONFIGS.
# The launch carries the widest routed width; a routed width above it is refused,
# not resized, under captured graphs, and no --speculative-dflash-block-size is
# passed, so the checkpoint's own block-size field never conflicts. Decode graph
# buckets stay on the runtime's own spec-decode list: forcing a narrower list
# here would strip the graphs the wider concurrency tiers run on. Prefill graphs
# are disabled, and neither asset gets a checksum gate: its hash is namespace
# identity, so a swapped file selects a new namespace instead.
SPEC_STEPS=5
DRAFT_TOKENS=6
TOKEN_MAP="$IMAGE_CONFIGS/frspec/flash-next-64k.pt"
ADAPTIVE_CONFIG="$IMAGE_CONFIGS/adaptive-dflash2.json"
# From the DFlash2 checkpoint itself: its trained sliding window, its mask token
# id and the completed target layers its fc was trained on. Written down rather
# than probed, like the 27B startup file; a draft that does not match them is
# refused by the runtime, not silently drafted from the wrong features.
DRAFT_WINDOW_SIZE=2048
DRAFT_MASK_TOKEN_ID=248077
DFLASH_TARGET_LAYER_IDS=5,15,25,35,45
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
[[ -f "$DRAFT_MODEL/config.json" ]] || {
  echo "Incomplete draft checkpoint: $DRAFT_MODEL" >&2
  exit 1
}
[[ -f "$TOKEN_MAP" ]] || { echo "FR-Spec map missing: $TOKEN_MAP" >&2; exit 1; }
[[ -f "$ADAPTIVE_CONFIG" ]] || { echo "Width-routing policy missing: $ADAPTIVE_CONFIG" >&2; exit 1; }
read -r TOKEN_MAP_SHA _ < <(sha256sum "$TOKEN_MAP")
read -r ADAPTIVE_SHA _ < <(sha256sum "$ADAPTIVE_CONFIG")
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
# Above TP1 the reported legacy IPC graph registration cannot export
# expandable-segments memory (#161), so the multi-GPU launch defaults them off;
# an allocator setting the script already carries still decides, and it
# outranks PYTORCH_ALLOC_CONF for CUDA.
if (( TP_SIZE > 1 )); then
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
else
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
export SGLANG_NUMA_BIND_V2=false SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_MAMBA_CONV_DTYPE="$MAMBA_CONV_DTYPE"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
# The startup summary would otherwise report every DFLASH launch as the 27B one.
export PENNYROYAL_PROFILE_LABEL="Flash-Next NVFP4 + DFlash2 (DFLASH, FR-Spec, routed widths) (deprecated)"

# TP selects a topology, it never grants GPUs: refuse to launch when the
# requested ranks (plus a dedicated cuda:N preprocessor) exceed what is
# visible, instead of letting NCCL fail or the request be ignored.
pennyroyal_check_tp_devices "$TP_SIZE" "$SGLANG_MM_PREPROCESS_DEVICE"

# NVMe preflight imports Torch, Triton, FlashInfer and SGLang. Activate their
# durable cache locations before selecting the optional backend.
source "$IMAGE_CONFIGS/ple-backend.sh"
# No KV-token preset: unset or blank MAX_TOTAL_TOKENS leaves the pool to the
# sizing SGLang profiles from the free memory, within the static memory fraction
# below. A deliberately exported cap stays opt-in and is still validated.
configure_max_total_tokens

# The target keeps the qualified Flash-Next long-context extension, unchanged by
# the draft; the draft's own extension below is scaled from its own RoPE base.
TARGET_OVERRIDES='{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'
# rope_theta 10000 and the 262144-token base belong to this draft (the 27B draft
# uses 1e7). Addressing 524K positions is not the same as being qualified at
# that depth: the sliding window bounds the draft's own attention, and
# long-context acceptance still has to be measured on this target.
DRAFT_OVERRIDES='{"max_position_embeddings":524288,"rope_parameters":{"rope_type":"yarn","rope_theta":10000,"factor":2.0,"original_max_position_embeddings":262144}}'
SGLANG_REV="$(git -C "$REPO_ROOT" rev-parse --short=10 HEAD)"
PENNY_IDENTITY_PROBE="$("$PYTHON" -c 'import sys; import torch; from sglang.srt.utils import resolve_mm_preprocess_device; resolve_mm_preprocess_device(); from sglang.kernels.ops.gemm.sm120_online_fp8 import launch_precision; print(torch.__version__); print(launch_precision(sys.argv[1]))' "$TARGET_MODEL")"
TORCH_VERSION="$(printf '%s\n' "$PENNY_IDENTITY_PROBE" | sed -n 1p)"
# The namespace must name the EFFECTIVE precision, resolved before derivation
# through the same eligibility logic the runtime applies: automatic and
# explicit-on share the rowwise_fp8 identity (the legacy "true" named the old
# mixed-MXFP8 caches), while off and auto-off keep the untouched-weight
# identity. A probe that cannot answer falls back to the saved explicit choice.
# Here that is more than a performance note: the DFlash2 candidate projection is
# the rowwise-FP8 head, so a launch without the conversion is a different
# runtime, not a slower one.
ONLINE_FP8_PRECISION="$(printf '%s\n' "$PENNY_IDENTITY_PROBE" | sed -n 2p)"
case "$ONLINE_FP8_PRECISION" in
  rowwise_fp8|false) ;;
  *) if [[ "${SGLANG_SM120_ONLINE_MXFP8:-}" == true ]]; then ONLINE_FP8_PRECISION=rowwise_fp8; else ONLINE_FP8_PRECISION=false; fi ;;
esac
echo "Media preprocessing: $SGLANG_MM_PREPROCESS_DEVICE ($IMAGE_PROCESSOR_BACKEND); model GPU: cuda:0"
printf 'Pennyroyal profile: Flash-Next NVFP4 + DFlash2 / FR-Spec (routed block 6 at C1, block 4 at C2+) (deprecated)\n  runtime: %s\n  target: %s\n  draft: %s\n  token map: %s\n  width policy: %s\n  cache root: %s\n  NIXL root: %s\n' \
  "$SGLANG_EXE" "$TARGET_MODEL" "$DRAFT_MODEL" "$TOKEN_MAP" "$ADAPTIVE_CONFIG" "$CACHE_BASE" "${NIXL_STORAGE_BASE:-off}"
if [[ "$NIXL" == on ]]; then
  echo "Deriving NIXL namespace; checkpoint identity hashing may take time..."
  NIXL_STORAGE="$("$NAMESPACE_HELPER" \
    --base-root "$NIXL_STORAGE_BASE" \
    --slug "qwen3_8_flash_next_frspec_524k_dflash2_${SGLANG_REV}" \
    --git-repo "$REPO_ROOT" \
    --model "target=$TARGET_MODEL" \
    --model "draft=$DRAFT_MODEL" \
    --field "chat_template_sha256=$CHAT_TEMPLATE_SHA" \
    --field "online_mxfp8=$ONLINE_FP8_PRECISION" \
    --field "image_processor_backend=$IMAGE_PROCESSOR_BACKEND" \
    --field "mm_preprocess_device=$SGLANG_MM_PREPROCESS_DEVICE" \
    --field "context_length=$CONTEXT_LENGTH" \
    --field "tp_size=$TP_SIZE" \
    --field "page_size=$PAGE_SIZE" \
    --field "compute_dtype=$COMPUTE_DTYPE" \
    --field "target_kv_dtype=$KV_DTYPE" \
    --field "draft_kv_dtype=$DRAFT_KV_DTYPE" \
    --field "speculative_algorithm=$SPECULATIVE_ALGORITHM" \
    --field "speculative_num_steps=$SPEC_STEPS" \
    --field "speculative_num_draft_tokens=$DRAFT_TOKENS" \
    --field "speculative_eagle_topk=1" \
    --field "speculative_adaptive=true" \
    --field "speculative_adaptive_policy_sha256=$ADAPTIVE_SHA" \
    --field "draft_token_map_sha256=$TOKEN_MAP_SHA" \
    --field "prefill_cuda_graph=disabled" \
    --field "dflash_target_layer_ids=$DFLASH_TARGET_LAYER_IDS" \
    --field "dflash_mask_token_id=$DRAFT_MASK_TOKEN_ID" \
    --field "draft_window_size=$DRAFT_WINDOW_SIZE" \
    --field "draft_quantization=unquant" \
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
    --field "linear_attn_verify_backend=$LINEAR_ATTN_VERIFY_BACKEND" \
    --field "ple_offload_embedding=$PLE_OFFLOAD_EMBEDDING" \
    "${PLE_NAMESPACE_ARGS[@]}" \
    --field "qsa_compressed_hicache=true" \
    --field "chunked_prefill_size=$PREFILL_CHUNK_SIZE" \
    --field "target_model_overrides=$TARGET_OVERRIDES" \
    --field "draft_model_overrides=$DRAFT_OVERRIDES" \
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
  --warmups=structured_output \
  --model-path "$TARGET_MODEL" \
  --load-format safetensors \
  --served-model-name pennyroyal \
  --host 0.0.0.0 --port 8001 --tp "$TP_SIZE" \
  --dtype "$COMPUTE_DTYPE" --quantization modelopt_fp4 --kv-cache-dtype "$KV_DTYPE" \
  --mem-fraction-static 0.95 \
  "${TOKEN_CAP_ARGS[@]}" \
  --context-length "$CONTEXT_LENGTH" --json-model-override-args "$TARGET_OVERRIDES" \
  --page-size "$PAGE_SIZE" --max-running-requests "$MAX_RUNNING_REQUESTS" --sleep-on-idle \
  --chunked-prefill-size "$PREFILL_CHUNK_SIZE" \
  --mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype "$MAMBA_SSM_DTYPE" \
  --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" --gdn-mtp-cache-mode none \
  --linear-attn-decode-backend flashinfer --linear-attn-prefill-backend flashinfer \
  --linear-attn-verify-backend "$LINEAR_ATTN_VERIFY_BACKEND" \
  --mamba-track-interval "$MAMBA_TRACK_INTERVAL" \
  --enable-hierarchical-cache --hicache-size "$HICACHE_SIZE_GB" --hicache-host-memory-mode cache \
  --hicache-write-policy write_through --hicache-io-backend kernel \
  --hicache-mem-layout page_first "${HICACHE_STORAGE_ARGS[@]}" \
  "${PLE_ARGS[@]}" --trust-remote-code \
  --chat-template "$CHAT_TEMPLATE" --image-processor-backend "$IMAGE_PROCESSOR_BACKEND" \
  "${PENNY_MM_PREPROCESS_CACHE_ARGS[@]}" \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --enable-request-time-stats-logging --enable-metrics \
  --default-chat-template-kwargs "$DEFAULT_CHAT_TEMPLATE_KWARGS" \
  --speculative-algorithm "$SPECULATIVE_ALGORITHM" \
  --speculative-num-steps "$SPEC_STEPS" \
  --speculative-adaptive --speculative-adaptive-config "$ADAPTIVE_CONFIG" \
  --speculative-token-map "$TOKEN_MAP" \
  --disable-prefill-cuda-graph \
  --speculative-draft-model-path "$DRAFT_MODEL" \
  --speculative-draft-load-format safetensors \
  --speculative-draft-model-quantization unquant \
  --speculative-draft-model-override-args "$DRAFT_OVERRIDES" \
  --speculative-num-draft-tokens "$DRAFT_TOKENS" \
  --speculative-draft-window-size "$DRAFT_WINDOW_SIZE" \
  --speculative-draft-kv-cache-dtype "$DRAFT_KV_DTYPE" \
  --watchdog-timeout 1800)
pennyroyal_startup_summary "${launch_args[@]}"
exec "$SGLANG_EXE" "${launch_args[@]}"
