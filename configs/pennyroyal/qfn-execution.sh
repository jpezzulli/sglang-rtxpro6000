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
# in either direction, at any topology. The names are not NIXL namespace fields, so
# the derived cache identity is unchanged.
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
# device, and the incumbent CUTLASS kernel the generic auto-resolution already
# picks on SM120 for every larger tensor-parallel topology, because the SM12x
# runner refuses a sharded MoE (moe_tp_size != 1). The unquantized NEXTN draft
# keeps flashinfer_cutlass through the runtime's own default either way. TP2 is
# field-unverified for 3.2 serving; the fallback only prevents a launch-time
# refusal, it is not a second qualification.
#
# One setting at startup picks the expert-scale representation of that target, and
# it is the runner name itself: flashinfer_sm12x_nvfp4 keeps each layer's prepared
# FP8 block scales (the qualified 3.2 default, unchanged), and
# flashinfer_sm12x_nvfp4_penny runs the same kernels on the lossless packed
# container. Export PENNY_MOE_RUNNER_BACKEND to name either one; it is the only input this
# choice has. Above TP1 the packed name is refused rather than quietly rewritten -- one
# canonical scale scratch per process is the whole of why it is a single-device selection --
# and every other name, the family's prepared one included, reaches the server as it was
# given: which topologies these kernels can run is the layer's own geometry answer, not a
# guess this launcher makes.
pennyroyal_frspec_moe_runner() {
  local tp_size="${1:-1}"
  # The expert-scale representation has one input: the runner name itself. There is no
  # second switch to translate, to consume, or to conflict with -- the private packing
  # flag this selector replaced is retired, read by nothing in the launcher and nothing in
  # the server -- so an operator either names a representation or takes the topology's.
  local selected="${PENNY_MOE_RUNNER_BACKEND:-}"
  case "$selected" in
    "")
      # Nobody chose: the topology decides, as it did before the selector existed.
      if [[ "$tp_size" == 1 ]]; then
        PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4
      else
        PENNY_MOE_RUNNER_BACKEND=flashinfer_cutlass
      fi
      ;;
    flashinfer_sm12x_nvfp4_penny)
      if [[ "$tp_size" != 1 ]]; then
        echo "PENNY_MOE_RUNNER_BACKEND=$selected needs TP_SIZE=1: packed expert scales" \
          "keep one canonical scale scratch, and a launch across $tp_size devices would" \
          "need one per shard. Use flashinfer_sm12x_nvfp4 to keep the prepared scales, or" \
          "flashinfer_cutlass above TP1." >&2
        return 1
      fi
      PENNY_MOE_RUNNER_BACKEND="$selected"
      ;;
    *)
      # The family's prepared name, and any other kernel named by hand (the
      # same-version CUTLASS comparison, for instance): the operator's own control,
      # forwarded to the server untouched at any topology.
      PENNY_MOE_RUNNER_BACKEND="$selected"
      ;;
  esac
  export PENNY_MOE_RUNNER_BACKEND
}
