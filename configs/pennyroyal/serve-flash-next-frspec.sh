#!/usr/bin/env bash
# Flash-Next FR-Spec with 524K context and HiCache/NIXL.
#
# Disk tier: on (the qualified default) adds the NIXL FILE backend under
# $NIXL_STORAGE_BASE. off keeps the GPU radix cache and the host-RAM HiCache
# tier and drops only the disk tier: no NIXL root, config, namespace
# derivation or storage-backend arguments.
NIXL="${NIXL:-on}"
case "$NIXL" in
  on|off) ;;
  *) echo "NIXL must be on or off; got '$NIXL'" >&2; exit 1 ;;
esac
# Source credit: https://github.com/gabrielolympie/sglang-flashnext-sm120
set -euo pipefail
# Avoid synchronous RAM compaction for transient NumPy image arrays.
# Operators can opt back into NumPy huge-page advice; this is not a kernel policy.
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"
export SGLANG_MM_PREPROCESS_DEVICE="${SGLANG_MM_PREPROCESS_DEVICE:-cpu}"
export SGLANG_FORWARD_UNKNOWN_TOOLS="${SGLANG_FORWARD_UNKNOWN_TOOLS:-true}"
case "$SGLANG_MM_PREPROCESS_DEVICE" in
  cpu) IMAGE_PROCESSOR_BACKEND=pil ;;
  cuda:*) IMAGE_PROCESSOR_BACKEND=torchvision ;;
  *) echo "Choose SGLANG_MM_PREPROCESS_DEVICE=cpu or cuda:N" >&2; exit 1 ;;
esac
# Expert block scales of the SM12x NVFP4 target MoE: packed scales on TP1, the model’s default scales on TP2.
# The choice is the runner name, one selection at startup:
# --moe-runner-backend flashinfer_sm12x_nvfp4 keeps each Flash-Next layer's E4M3 block
# scales in their default format, and --moe-runner-backend
# flashinfer_sm12x_nvfp4_penny keeps them in a 4-bit range-plus-literal container --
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
# Startup-only, and a packed launch that cannot keep one scratch consistent (TP above 1, a
# quantized draft, pdmux or batch overlap, the CUDA-IPC weight cache, CPU offload) is
# refused rather than left quietly uncompressed; every hot weight update is refused too.
# The unquantized FR-Spec draft and every other profile are unaffected. See
# python/sglang/srt/layers/moe/moe_runner/sm12x_csf.py.
# The helper below resolves the selector, so the recipe and its mounted copy cannot drift.
# Export PENNY_MOE_RUNNER_BACKEND before the helper below runs to choose by name; unset or
# empty at TP1 selects the packed default, naming flashinfer_sm12x_nvfp4 keeps the model’s default
# scales there, and an image built before the selector has no case for the packed name, and
# the check below reports when the image cannot honor an explicit request for packed scales.

# Accepted FlashInfer GDN fix: run the patched SM12x delta-rule prefill kernels
# in FP16-accumulate MMA mode. This is the qualified default of the Flash-Next
# profiles, exported before Python imports FlashInfer. Change it to 0 (or export
# 0 before launch) to opt out; FlashInfer's own default stays off and the
# 27B/DFlash2 recipe never sets it.
export FLASHINFER_GDN_FP16_ACCUM_MMA="${FLASHINFER_GDN_FP16_ACCUM_MMA:-1}"

# The mode changes the GDN computation, so it is cache identity: the resolved
# value (not the raw string) goes into the NIXL namespace fields below, and
# anything but the literal 1 is the released FP32-accumulate representation.
GDN_FP16_ACCUM_MMA=off
if [[ "$FLASHINFER_GDN_FP16_ACCUM_MMA" == 1 ]]; then GDN_FP16_ACCUM_MMA=on; fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the Flash-Next checkpoint}"
CACHE_BASE="${CACHE_BASE:?Set CACHE_BASE to the durable compiler-cache root}"
if [[ "$NIXL" == on ]]; then
  NIXL_STORAGE_BASE="${NIXL_STORAGE_BASE:?Set NIXL_STORAGE_BASE to the FILE cache root}"
  NIXL_CONFIG="${NIXL_CONFIG:-$SCRIPT_DIR/nixl-posix-frspec.toml}"
fi
FRSPEC_LAUNCHER="$REPO_ROOT/scripts/pennyroyal/frspec_launch.py"
# Host-RAM HiCache tier: --hicache-size counts decimal GB (SGLang sizes the
# host pool at size * 1e9 bytes), not GiB. An unset PENNY_HICACHE_SIZE_GB keeps
# this recipe's qualified default; a chosen value must be a positive integer.
HICACHE_SIZE_GB="${PENNY_HICACHE_SIZE_GB:-32}"
if [[ ! "$HICACHE_SIZE_GB" =~ ^[1-9][0-9]*$ ]]; then
  echo "PENNY_HICACHE_SIZE_GB must be a positive integer number of GB, got '$HICACHE_SIZE_GB'" >&2
  exit 1
fi
# TP1 is the qualified default; TP_SIZE=2 opts into the two-GPU experimental
# (not yet hardware-qualified) path: the NIXL namespace hashes tp_size, so
# the two topologies can never share one cache root, and the FR-Spec
# hot-vocab head is assembled across TP shards at startup (see
# python/sglang/srt/speculative/hot_vocab.py). The topology is read and
# validated here, ahead of every file whose answer it decides.
TP_SIZE="${TP_SIZE:-1}"
if [[ ! "$TP_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "TP_SIZE must be a positive integer" >&2
  exit 1
fi
# Sourced here, before the capacity file and the policy selector, so the
# single-device defaults exist when those files read the environment; the
# call sites beside the launch line below are unchanged.
source "$SCRIPT_DIR/qfn-execution.sh"
pennyroyal_frspec_tp1_defaults "$TP_SIZE"
source "$SCRIPT_DIR/chat-template.sh"
source "$SCRIPT_DIR/request-capacity.sh"
source "$SCRIPT_DIR/reasoning-effort.sh"
source "$SCRIPT_DIR/mm-preprocess-cache.sh"
pennyroyal_mm_preprocess_cache_args
source "$SCRIPT_DIR/tp-devices.sh"
# Name the release and its source before any preflight step can fail.
source "$SCRIPT_DIR/startup-summary.sh"
pennyroyal_version_banner

# The supported FR-Spec map, shipped with the recipe: a different ID mapping
# changes the draft proposals, so the launcher hashes the file it boots with and
# names that digest in the cache namespace rather than refusing a boot against a
# digest this file would have to keep current.
TOKEN_MAP="$SCRIPT_DIR/frspec/flash-next-64k.pt"
# The approved Next width policy ships as an ordinary --speculative-adaptive-config
# file. PENNY_MTP_POLICY selects which policy that is — tiered (W8 = steps 7 at
# C1, W4 = steps 3 at every batch of two or more, the selector's own fallback),
# adaptive (the v3.0.2 policy, whose C1 candidates move under the existing hold
# and backoff) or fixed-w4 (steps 3 everywhere, this launch's single-device
# default when nobody chooses) — and the same setting selects the launch
# maximum that can carry it, because a candidate wider than the launch width is
# refused, not resized, under captured graphs. The wider launch states keep the
# BS1 decode bucket, which the default spec-decode capture list already keeps.
# Everything is a runtime asset, so it is read from the repository, never
# copied to a host directory.
source "$SCRIPT_DIR/mtp-policy.sh"

CONTEXT_LENGTH=524288
PAGE_SIZE=64
# Select the qualified Flash-Next execution paths (TP-aware; see the helper). This
# call site is the one the two-card report measured, so it names its profile: that
# is what claims the TP2 SM12x runner, the four wide levers and the 0.94 fraction as
# one set, and the plain NEXTN wrapper beside it passes nothing and keeps the policy
# it always had.
pennyroyal_select_wide_verify "$TP_SIZE" frspec
# An image only carries the launch code it was built with, and the helper here is the
# image's. An image published before the expert-scale selector resolves that selection
# itself, to the topology default, and has no case for the packed name at all: mounted onto
# one (or run through the generated launch, or through the image's own profile) this file
# would boot the model’s default scales under an operator who asked for packed ones, which is the
# same silent ignore the selector exists to close. So ask, once the helper has had its turn,
# whether this image carried the name it was given, and refuse a request it dropped. An
# ordinary launch, and one that names the model’s default scales, are the launch this image ran
# before and after.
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
pennyroyal_frspec_mem_fraction "$TP_SIZE"
# The tested internal group and the two extra arguments of the one eligible
# selection (TP1, packed runner, fixed W4), decided after the selectors and
# before the namespace fields and the launch line are built. Every other
# selection exports nothing here and appends nothing below.
pennyroyal_frspec_tested_settings "$TP_SIZE"
COMPUTE_DTYPE=bfloat16
KV_DTYPE=fp8_e4m3
MAMBA_SSM_DTYPE=bfloat16
MAMBA_CONV_DTYPE=bfloat16
MAMBA_TRACK_INTERVAL=64
PREFILL_CHUNK_SIZE=4096
[[ -x "$PYTHON" ]] || { echo "Required executable missing: $PYTHON" >&2; exit 1; }
[[ -r "$FRSPEC_LAUNCHER" ]] || { echo "FR-Spec launcher missing: $FRSPEC_LAUNCHER" >&2; exit 1; }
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
mkdir -p "$CACHE_BASE"/{huggingface,torch,torchinductor,triton,cuda,flashinfer,sglang/jit}
if [[ "$NIXL" == on ]]; then
  mkdir -p "$NIXL_STORAGE_BASE"
fi

# Default to as many consecutive GPUs as the launch needs: one scheduler
# process per model rank, plus a dedicated media device outside the model
# range when one is asked for. An explicit CUDA_VISIBLE_DEVICES still wins,
# and the launcher below counts the grant through the same torch view the
# server gets and refuses a launch that came up short.
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  required_devices="$(pennyroyal_required_devices "$TP_SIZE" "$SGLANG_MM_PREPROCESS_DEVICE")"
  CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((required_devices - 1)))"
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

# TP selects a topology, it never grants GPUs: the requested ranks (plus a
# dedicated cuda:N preprocessor) are counted against what is visible inside the
# launcher below, in the process that then serves the model, so the launch pays
# no separate interpreter for the device view. It runs before the launcher reads
# a single weight.

# NVMe preflight imports Torch, Triton, FlashInfer and SGLang. Activate their
# durable cache locations before selecting the optional backend.
source "$SCRIPT_DIR/ple-backend.sh"
# The qualified TP1 fast-startup defaults (bulk expert placement in page-cache
# mode, the early RAM-PLE read, the packed-scale warm start under $CACHE_BASE)
# are one shared selection, called after the PLE backend and the runner so the
# FR-Spec entry points cannot drift; every default yields to an exported value.
pennyroyal_frspec_qualified_load "$TP_SIZE" "$PENNY_PLE_BACKEND"
# No KV-token preset: unset or blank MAX_TOTAL_TOKENS leaves the pool to the
# sizing SGLang profiles from the free memory, within the static memory fraction
# below. A deliberately exported cap stays opt-in and is still validated, and
# the 824,384 tokens in the v2.3-v3.0.2 records were the cap those boots asked
# for; an uncapped FR-Spec pool has not been measured.
configure_max_total_tokens

TARGET_OVERRIDES='{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'
printf 'Pennyroyal profile: Flash-Next FR-Spec\n  runtime: %s\n  target: %s\n  token map: %s\n  cache root: %s\n  NIXL root: %s\n' \
  "$PYTHON $FRSPEC_LAUNCHER" "$TARGET_MODEL" "$TOKEN_MAP" "$CACHE_BASE" "${NIXL_STORAGE_BASE:-none}"
# The bundled map is the supported map, so this file does not compare it to a
# digest of its own: the launcher hashes the file it is handed and names that
# digest in the namespace, which turns a different map into a different cache
# root rather than a refused boot, and the running server is what validates the
# token IDs. The effective online-FP8 precision and the Torch version the
# namespace names come from the same import the server pays for, so the launcher
# resolves those as it starts and the summary says where the answer lives.
SGLANG_REV="$(git -C "$REPO_ROOT" rev-parse --short=10 HEAD)"
ONLINE_FP8_PRECISION=launcher
echo "Media preprocessing: $SGLANG_MM_PREPROCESS_DEVICE ($IMAGE_PROCESSOR_BACKEND); model GPU: cuda:0"
HICACHE_STORAGE_ARGS=()
LAUNCHER_ARGS=(--tp-size "$TP_SIZE")
if [[ "$NIXL" != on ]]; then
  echo "NIXL disk tier: off; GPU radix cache and host-RAM HiCache only"
else
  echo "Deriving the NIXL namespace in the launcher; identity hashing may take time..."
  # Automatic and explicit-on precision choices share the rowwise_fp8 identity
  # (the legacy "true" named the old mixed-MXFP8 caches) and off and auto-off
  # keep the untouched-weight identity; the launcher resolves that through the
  # runtime's own eligibility logic and adds it, the map digest and the Torch
  # version to the fields below, so one representation names one cache root.
  LAUNCHER_ARGS+=(
    --base-root "$NIXL_STORAGE_BASE"
    --slug "qwen3_8_flash_next_frspec_524k_nextn_${SGLANG_REV}"
    --git-repo "$REPO_ROOT"
    --token-map "$TOKEN_MAP"
    --model "target=$TARGET_MODEL"
    --field "chat_template_sha256=$CHAT_TEMPLATE_SHA"
    --field "image_processor_backend=$IMAGE_PROCESSOR_BACKEND"
    --field "mm_preprocess_device=$SGLANG_MM_PREPROCESS_DEVICE"
    --field "context_length=$CONTEXT_LENGTH"
    --field "tp_size=$TP_SIZE"
    --field "page_size=$PAGE_SIZE"
    --field "compute_dtype=$COMPUTE_DTYPE"
    --field "target_kv_dtype=$KV_DTYPE"
    --field "speculative_algorithm=NEXTN"
    --field "speculative_num_steps=$PENNY_MTP_SPEC_STEPS"
    --field "speculative_eagle_topk=1"
    --field "speculative_num_draft_tokens=$PENNY_MTP_DRAFT_TOKENS"
    --field "speculative_adaptive=true"
    --field "speculative_adaptive_policy_sha256=$ADAPTIVE_SHA"
    --field "speculative_draft_quantization=unquant"
    --field "gdn_mtp_cache_mode=none"
    --field "gdn_fp16_accum_mma=$GDN_FP16_ACCUM_MMA"
    --field "hicache_io_backend=kernel"
    --field "hicache_mem_layout=page_first"
    --field "mamba_ssm_dtype=$MAMBA_SSM_DTYPE"
    --field "mamba_conv_dtype=$MAMBA_CONV_DTYPE"
    --field "max_mamba_cache_size=$MAX_MAMBA_CACHE_SIZE"
    --field "max_running_requests=$MAX_RUNNING_REQUESTS"
    --field "mamba_radix_cache_strategy=extra_buffer"
    --field "mamba_track_interval=$MAMBA_TRACK_INTERVAL"
    --field "linear_attn_decode_backend=flashinfer"
    --field "linear_attn_prefill_backend=flashinfer"
    --field "ple_offload_embedding=$PLE_OFFLOAD_EMBEDDING"
    "${PLE_NAMESPACE_ARGS[@]}"
    --field "qsa_compressed_hicache=true"
    --field "chunked_prefill_size=$PREFILL_CHUNK_SIZE"
    --field "target_model_overrides=$TARGET_OVERRIDES"
    --field "cuda_arch=12.0"
  )
  # With the disk tier off only these three storage-backend arguments
  # disappear; the GPU radix cache and the host-RAM tier above them stay.
  HICACHE_STORAGE_ARGS=(--hicache-storage-backend nixl \
    --hicache-storage-prefetch-policy timeout \
    --hicache-storage-backend-extra-config "@$NIXL_CONFIG")
fi

launch_args=(serve \
  --model-path "$TARGET_MODEL" \
  # The qualified native server loads the checkpoint with FastSafetensors (the
  # accepted loader): the host-staged qualification reads the host-RAM PLE /
  # n-gram shards with the buffered CPU reader and the header-selected NEXTN
  # shards separately. Selecting it here means a distinct install on the supported
  # platform gets the accepted loader with no host-specific wrapper appending it.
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
  # The target MoE runner is chosen once from TP_SIZE by the helper above: the
  # SM12x NVFP4 CuTe-DSL kernel on the single qualified device and on the two-rank
  # launch the field report covers, and the incumbent CUTLASS kernel above TP2 or
  # when explicitly selected at TP2. The static fraction
  # comes from the same helper: 0.94 on the two-rank launch, the recipe's 0.9733
  # candidate default on the single device and 0.97 on every wider topology. The unquantized
  # NEXTN draft keeps flashinfer_cutlass through
  # the runtime's own default. Exactly one --moe-runner-backend reaches the server.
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
# One interpreter from here: the launcher counts the granted devices, prepares
# the namespace the fields above select, exports the path its worker ranks will
# inherit, and calls the ordinary SGLang CLI with this same launch line.
exec "$PYTHON" "$FRSPEC_LAUNCHER" "${LAUNCHER_ARGS[@]}" -- "${launch_args[@]}"
