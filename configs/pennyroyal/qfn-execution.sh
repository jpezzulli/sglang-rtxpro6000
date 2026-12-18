# Qualified Flash-Next (QFN) execution-path selection: source it before the launch.
#
# The accepted 3.2 stack ran on a single RTX PRO 6000 (TP1). These are the three
# tensor-parallel-dependent choices the maintained launchers must make so a
# distinct install on the supported platform reproduces them without a
# host-specific wrapper, and so a topology with no measurement of its own keeps a
# supported fallback rather than a default taken from a narrower launch. The
# single-GPU FR-Spec launch adds two choices of its own below, at
# pennyroyal_frspec_tp1_defaults and pennyroyal_frspec_tested_settings. One
# further choice, topology-independent, is exported when the file is read: see the
# bottom of this file.
#
# Wide W8A16/HC/FP8-head and grouped-QSA verify paths (levers J, E', I, A0): the
# runtime reads each at dispatch, before it imports the kernels and before any
# tensor exists, so they are exported ahead of the launch rather than left to a
# host shell profile. TP1 has the 3.2.0 qualification and TP2 the two-card field
# report on #215, but that report is one recipe's launch at one fraction, so the
# two-rank default is claimed by the call site that carries it: the FR-Spec
# launchers pass their profile name and get the levers, the SM12x runner and the
# 0.94 fraction together. Any other caller -- the plain NEXTN wrapper, and a
# mounted startup file kept from before the promotion while the image under it
# moves -- calls this with the topology alone and gets the policy that call has
# carried since 3.2. The second argument is internal to these launchers: an
# unknown value opts out, never in. An operator's own exported value always wins,
# in either direction, at any topology: each lever is independent and the runtime
# reads all four on any topology. HC MIX2 needed a runtime exception rather than a
# launcher change, because its wide launcher runs on TP2 over its 17..64 rows only,
# and only on the plain two-rank launch of a non-deterministic run (see
# hc_norm_mix2_supported). The names are not NIXL namespace fields, so the derived
# cache identity is unchanged.
pennyroyal_select_wide_verify() {
  local tp_size="${1:-1}"
  local profile="${2:-}"
  local measured=no
  case "$tp_size" in
    1) measured=yes ;;
    2)
      if [[ "$profile" == frspec ]]; then
        measured=yes
      fi
      ;;
  esac
  if [[ "$measured" == yes ]]; then
    export QWEN_J_WIDE_FP8LIN="${QWEN_J_WIDE_FP8LIN:-1}"
    export QWEN_EP_HC_WIDE="${QWEN_EP_HC_WIDE:-1}"
    export QWEN_I_WIDE_LMHEAD="${QWEN_I_WIDE_LMHEAD:-1}"
    export QWEN_A_MQA_DEC_GRP="${QWEN_A_MQA_DEC_GRP:-1}"
  fi
}

# Packed SM12x scales default on the single-GPU FR-Spec launch; the model’s default scales
# default the FR-Spec TP2 profile exercised by the community, because the packed
# layout and scratch are built for unsharded experts and stay refused above TP1.
# An explicit flashinfer_sm12x_nvfp4 selects the model’s default scales at TP1 too, and an
# explicit CUTLASS control remains available on TP2.
pennyroyal_frspec_moe_runner() {
  local tp_size="${1:-1}"
  local profile="${2:-}"
  local requested="${PENNY_MOE_RUNNER_BACKEND:-}"
  if [[ "$requested" == flashinfer_sm12x_nvfp4_penny && "$tp_size" != 1 ]]; then
    echo "PENNY_MOE_RUNNER_BACKEND=$requested needs TP_SIZE=1 for packed expert scales. Use flashinfer_sm12x_nvfp4 or flashinfer_cutlass for TP2." >&2
    return 1
  fi
  case "$tp_size" in
    1) PENNY_MOE_RUNNER_BACKEND="${requested:-flashinfer_sm12x_nvfp4_penny}" ;;
    2)
      local default=flashinfer_cutlass
      if [[ "$profile" == frspec ]]; then
        default=flashinfer_sm12x_nvfp4
      fi
      case "$requested" in
        "") PENNY_MOE_RUNNER_BACKEND="$default" ;;
        flashinfer_cutlass | flashinfer_sm12x_nvfp4)
          PENNY_MOE_RUNNER_BACKEND="$requested"
          ;;
        *)
          echo "TP_SIZE=2 takes PENNY_MOE_RUNNER_BACKEND unset (this launch selects $default), flashinfer_cutlass, or flashinfer_sm12x_nvfp4; got '$requested', refusing to launch." >&2
          return 1
          ;;
      esac
      ;;
    *) PENNY_MOE_RUNNER_BACKEND=flashinfer_cutlass ;;
  esac
  export PENNY_MOE_RUNNER_BACKEND
}

# The qualified TP1 FR-Spec launch defaults the fast startup it was qualified
# on; every other call is its own launch unchanged. Only TP1: TP2 and above get
# none, and the plain NEXTN launcher never calls this. Bulk expert placement
# ships in its page-cache mode -- the runtime's support matrix, RAM guard and
# one-decline-line fallback stay its own -- and the early PLE read only for the
# RAM table, because the NVMe overlay owns those bytes. The early read covers
# the rows a direct fill writes, so a launch that enabled
# SGLANG_PLE_DIRECT_FILL on its own keeps that route: no early read is named
# over it (the truthy set is the runtime's), and an explicit early-read value is
# still the operator's, which is how both are chosen together. The packed-scale
# warm start belongs to the packed runner alone and lands beside the bulk-plan
# directory the loader already uses, both under CACHE_BASE and so independent of
# the NIXL disk tier. Every name is a default and never a decision: each
# expansion is unset-only, because a blank bulk, page-cache or early-read value
# has always disabled that path and a blank cache directory is the warm start's
# own opt-out, so any exported value, in any spelling, reaches the server
# untouched.
pennyroyal_frspec_qualified_load() {
  local tp_size="${1:-1}"
  local ple_backend="${2:-ram}"
  case "$tp_size" in
    1) ;;
    *) return 0 ;;
  esac
  export SGLANG_MOE_BULK_LOAD="${SGLANG_MOE_BULK_LOAD-1}"
  export SGLANG_MOE_BULK_PAGE_CACHE="${SGLANG_MOE_BULK_PAGE_CACHE-1}"
  if [[ "$ple_backend" == ram ]]; then
    # The same truthy set, and the same strip, as the direct reader's _enabled:
    # the answer must not depend on which side of the import asks.
    local direct_fill="${SGLANG_PLE_DIRECT_FILL-}"
    direct_fill="${direct_fill#"${direct_fill%%[![:space:]]*}"}"
    direct_fill="${direct_fill%"${direct_fill##*[![:space:]]}"}"
    case "${direct_fill,,}" in
      1 | true | on | yes) ;;
      *) export SGLANG_PLE_EARLY_READ="${SGLANG_PLE_EARLY_READ-1}" ;;
    esac
  fi
  if [[ "${PENNY_MOE_RUNNER_BACKEND:-}" == flashinfer_sm12x_nvfp4_penny ]]; then
    export SGLANG_SM12X_PACKED_SCALE_CACHE="${SGLANG_SM12X_PACKED_SCALE_CACHE-${CACHE_BASE:?Set CACHE_BASE to the durable compiler-cache root}/sglang/packed_scales}"
  fi
}

# The static memory fraction of the FR-Spec launch line, which only that recipe
# selects: 0.9682 is the single-GPU (TP1) default this candidate qualified on, and
# 0.97 stays the answer on every wider launch. A nonempty second argument is the
# caller's own and still wins at any topology except the two-rank launch, and a
# blank one falls back to the topology default exactly as an omitted one does. The
# two-rank launch is the exception the field report named: at 0.97 the second
# cold 24K prefill died on the rank that had less headroom, and the same launch
# completed the whole bench at 0.94 with gigabytes to spare (#215), because the
# promoted defaults above make the SM12x kernel and the wide verify paths resident
# on both ranks; it holds at 0.94 even when that argument is passed. tp_size is
# already hashed into the namespace and the pool is boot-time sizing rather than
# persisted representation, so the change needs no cache identity change; the value
# lands on the launch line of whichever copy you run, exactly as it did before, and
# the server still refuses a value it cannot use. The plain NEXTN recipe is not a
# caller and keeps its own measured 0.981.
pennyroyal_frspec_mem_fraction() {
  local tp_size="${1:-1}"
  local profile_fraction="${2:-}"
  if [[ -z "$profile_fraction" ]]; then
    case "$tp_size" in
      1) profile_fraction=0.9682 ;;
      2) profile_fraction=0.94 ;;
      *) profile_fraction=0.97 ;;
    esac
  elif [[ "$tp_size" == 2 ]]; then
    profile_fraction=0.94
  fi
  export PENNY_MEM_FRACTION_STATIC="$profile_fraction"
}

# The single-GPU FR-Spec capacity and width defaults: seven requests, thirty-six
# recurrent-state slots and the fixed W4 policy. Call this before sourcing
# request-capacity.sh and mtp-policy.sh; those files keep their own fallbacks
# for every other call and read unset and blank as 'not chosen', exactly as
# this function does -- an exported or settings-block value is never replaced.
# Every topology other than TP1 is untouched: the two-rank launch stays the
# tiered 4/24 launch its field report measured, and the blanks an older image
# cannot resolve fall back to 4/24 tiered on its own helpers.
pennyroyal_frspec_tp1_defaults() {
  local tp_size="${1:-1}"
  case "$tp_size" in
    1) ;;
    *) return 0 ;;
  esac
  MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-7}"
  MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-36}"
  PENNY_MTP_POLICY="${PENNY_MTP_POLICY:-fixed-w4}"
}

# The tested internal group of the one launch this release is selected on:
# TP1 with the packed SM12x runner and the fixed W4 policy, read from the
# resolved values. Tiered or adaptive width, the default-scales runner and any
# wider topology export none of the group and add no arguments. Each name is
# defaulted only when unset or blank, so an explicit developer value -- the
# sampler directory included -- reaches the runtime untouched; the sampler
# default names the shipped resolution, not a path. --enable-strict-thinking
# (which influences token filtering) and --enable-cache-report travel as one
# array the entry points append to the launch line. None of these names is a
# NIXL namespace field, and the helper runs before any argument, hash or cache
# identity is derived.
pennyroyal_frspec_tested_settings() {
  local tp_size="${1:-1}"
  PENNY_FRSPEC_TESTED_ARGS=()
  if [[ "$tp_size" == 1 && "${PENNY_MTP_POLICY:-}" == fixed-w4 &&
        "${PENNY_MOE_RUNNER_BACKEND:-}" == flashinfer_sm12x_nvfp4_penny ]]; then
    export SGLANG_PENNY_M16_BOTH="${SGLANG_PENNY_M16_BOTH:-1}"
    export SGLANG_PENNY_GDN_BA_C1="${SGLANG_PENNY_GDN_BA_C1:-1}"
    export SGLANG_PENNY_GDN_BA_C2="${SGLANG_PENNY_GDN_BA_C2:-1}"
    export SGLANG_PENNY_QSA_DIRECT="${SGLANG_PENNY_QSA_DIRECT:-1}"
    export SGLANG_QSA_META_PAGE_PARALLEL="${SGLANG_QSA_META_PAGE_PARALLEL:-1}"
    export SGLANG_PENNY_SHARE_MOE_4096="${SGLANG_PENNY_SHARE_MOE_4096:-1}"
    export SGLANG_PENNY_EARLY_DRAFT_SHARE="${SGLANG_PENNY_EARLY_DRAFT_SHARE:-1}"
    export SGLANG_TRITON_PDL="${SGLANG_TRITON_PDL:-1}"
    export SGLANG_ADAPTIVE_TARGET_AUTOTUNE="${SGLANG_ADAPTIVE_TARGET_AUTOTUNE:-1}"
    export SGLANG_PENNY_W4_SAMPLER_DIR="${SGLANG_PENNY_W4_SAMPLER_DIR:-package}"
    PENNY_FRSPEC_TESTED_ARGS=(--enable-strict-thinking --enable-cache-report)
  fi
}

# The serving path these recipes require, exported when this file is read rather
# than by a caller: it is sourced only by the four maintained Flash-Next NEXTN
# launch paths, so the native recipes, the image's own profiles and a mounted or
# generated startup file all take the Rust server, the Rust tree core and the
# rendered-token reuse from one place. Assigned, never defaulted -- an ambient
# value would be the fallback to the old HTTP server or the Python tree that these
# launches do not offer -- and no image is asked what it carries, so an image
# pinned before these lines keeps its own helper and its own launch. 'never' keeps
# a missing extension a startup failure rather than a Cargo question. The last line
# is the one name that could still outrank this choice: an inherited
# SGLANG_EXPERIMENTAL_CPP_RADIX_TREE=1 is read before the unified tree is consulted
# at all, and the C++ tree raises on the host cache every one of these launches
# asks for, so it is pinned off rather than trusted to arrive unset.
export SGLANG_RUST_SERVER=1
export SGLANG_RUST_BUILD_MODE=never
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust
export SGLANG_PENNY_RUST_TOKEN_REUSE=1
export SGLANG_EXPERIMENTAL_CPP_RADIX_TREE=0
