# Qualified Flash-Next (QFN) execution-path selection: source it before the launch.
#
# The accepted 3.2 stack ran on a single RTX PRO 6000 (TP1). These are the two
# tensor-parallel-dependent choices the maintained launchers must make so a
# distinct install on the supported platform reproduces them without a
# host-specific wrapper, and so a topology 3.2 has not confirmed keeps a
# supported fallback rather than a TP1-only default.
#
# Wide W8A16/HC/FP8-head and grouped-QSA verify paths (levers J, E', I, A0): the
# runtime reads each at dispatch, before it imports the kernels and before any
# tensor exists, so they are exported ahead of the launch rather than left to a
# host shell profile. TP2 has no 3.2 serving confirmation, so the qualified
# default is applied only at TP1 and every other topology keeps the untouched-shape
# fallback the runtime already takes. An operator's own exported value always wins,
# in either direction, at any topology: each lever is independent and the runtime
# reads all four on any topology. HC MIX2 needed a runtime exception rather than a
# launcher change, because its wide launcher is offered on TP2 over its 17..64 rows
# only (see hc_norm_mix2_supported). The names are not NIXL namespace fields, so the
# derived cache identity is unchanged.
pennyroyal_select_wide_verify() {
  local tp_size="${1:-1}"
  if [[ "$tp_size" == 1 ]]; then
    export QWEN_J_WIDE_FP8LIN="${QWEN_J_WIDE_FP8LIN:-1}"
    export QWEN_EP_HC_WIDE="${QWEN_EP_HC_WIDE:-1}"
    export QWEN_I_WIDE_LMHEAD="${QWEN_I_WIDE_LMHEAD:-1}"
    export QWEN_A_MQA_DEC_GRP="${QWEN_A_MQA_DEC_GRP:-1}"
  fi
}

# The NVFP4 target MoE runner, chosen once from the topology so the recipe and its
# mounted startup copy cannot drift: the SM12x kernel on the single qualified
# device, and the incumbent CUTLASS kernel the generic auto-resolution already picks
# on SM120 wherever SM12x is not selected. SM12x admits a two-rank MoE shard, so TP2
# is the one topology that reads PENNY_MOE_RUNNER_BACKEND, and it reads only the two
# names that make an A/B leg: unset or blank and flashinfer_cutlass are the control,
# flashinfer_sm12x_nvfp4 is the candidate. A different value at TP2 stops the launch
# here instead of quietly running the control under a typo; the other topologies
# keep their own default and read nothing. The unquantized NEXTN draft keeps
# flashinfer_cutlass through the runtime's own default either way. TP2 is
# field-unverified for 3.2 serving, and so is the SM12x route on it.
pennyroyal_frspec_moe_runner() {
  local tp_size="${1:-1}"
  local requested="${PENNY_MOE_RUNNER_BACKEND:-}"
  case "$tp_size" in
    1) PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4 ;;
    2)
      case "$requested" in
        "" | flashinfer_cutlass) PENNY_MOE_RUNNER_BACKEND=flashinfer_cutlass ;;
        flashinfer_sm12x_nvfp4) ;;
        *)
          echo "TP_SIZE=2 takes PENNY_MOE_RUNNER_BACKEND unset (the CUTLASS control), flashinfer_cutlass, or flashinfer_sm12x_nvfp4 (the SM12x candidate); got '$requested', refusing to launch." >&2
          return 1
          ;;
      esac
      ;;
    *) PENNY_MOE_RUNNER_BACKEND=flashinfer_cutlass ;;
  esac
  export PENNY_MOE_RUNNER_BACKEND
}
