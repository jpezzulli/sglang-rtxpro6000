# Qualified Flash-Next (QFN) execution-path selection: source it before the launch.
#
# The accepted 3.2 stack ran on a single RTX PRO 6000 (TP1). These are the three
# tensor-parallel-dependent choices the maintained launchers must make so a
# distinct install on the supported platform reproduces them without a
# host-specific wrapper, and so a topology with no measurement of its own keeps a
# supported fallback rather than a default taken from a narrower launch.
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

# The static memory fraction of the FR-Spec launch line, which only that recipe
# selects: 0.97 is the value it has carried since the retained-MTP configuration
# update and stays the answer on the single qualified device and everywhere wider.
# The two-rank launch is the exception the field report named: at 0.97 the second
# cold 24K prefill died on the rank that had less headroom, and the same launch
# completed the whole bench at 0.94 with gigabytes to spare (#215), because the
# promoted defaults above make the SM12x kernel and the wide verify paths resident
# on both ranks. tp_size is already hashed into the namespace and the pool is
# boot-time sizing rather than persisted representation, so the change needs no
# cache identity change; the value lands on the launch line of whichever copy you
# run, exactly as it did before, and the server still refuses a value it cannot
# use. The plain NEXTN recipe is not a caller and keeps its own measured 0.981.
pennyroyal_frspec_mem_fraction() {
  local tp_size="${1:-1}"
  local profile_fraction="${2:-0.97}"
  if [[ "$tp_size" == 2 ]]; then
    profile_fraction=0.94
  fi
  export PENNY_MEM_FRACTION_STATIC="$profile_fraction"
}
