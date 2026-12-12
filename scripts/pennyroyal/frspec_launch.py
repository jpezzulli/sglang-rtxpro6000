#!/usr/bin/env python3
"""One-process FR-Spec Flash-Next startup: guard the GPU grant, derive the
NIXL FILE namespace, then serve.

The recipe used to pay two fresh interpreters before the server started -- one
to ask torch how many GPUs the launch was granted, one to derive the NIXL FILE
namespace -- and the first of those also carried the Torch version and the
effective online-FP8 precision the namespace names. This is the same work in the
one process that then calls the ordinary SGLang CLI, so the launch line after
the '--' separator reaches sglang.cli.main with no second interpreter between
the guard and the server.

The bundled FR-Spec map is the supported map: it is hashed as it is, as disk
identity, and the running server is what validates its token IDs. With the disk
tier off (no --base-root) nothing here is hashed or derived.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import derive_namespace as namespace  # noqa: E402

USAGE = (
    "usage: frspec_launch.py --tp-size N [--base-root DIR --slug SLUG --git-repo DIR"
    " --token-map PATH --model NAME=PATH --field NAME=VALUE ...] -- serve ARGS..."
)
NIXL_STORAGE_DIR_ENV = "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR"
SINGLE_VALUE_FLAGS = {
    "--tp-size": "tp_size",
    "--base-root": "base_root",
    "--slug": "slug",
    "--git-repo": "git_repo",
    "--token-map": "token_map",
}
APPEND_FLAGS = {"--model": "models", "--field": "fields"}
# The two identities the runtime itself reports for the online-FP8 path; a
# probe that cannot answer falls back to the saved explicit choice, as the
# recipe's own probe did.
KNOWN_PRECISIONS = ("rowwise_fp8", "false")


def parse_args(argv: list[str]) -> tuple[dict[str, Any], list[str]]:
    if "--" not in argv:
        raise SystemExit(f"{USAGE}\nthe server arguments go after '--'")
    at = argv.index("--")
    options: dict[str, Any] = {
        "tp_size": "",
        "base_root": "",
        "slug": "",
        "git_repo": "",
        "token_map": "",
        "models": [],
        "fields": [],
    }
    index = 0
    while index < at:
        flag = argv[index]
        name = SINGLE_VALUE_FLAGS.get(flag) or APPEND_FLAGS.get(flag)
        if name is None:
            raise SystemExit(f"{USAGE}\nunknown option: {flag}")
        if index + 1 == at:
            raise SystemExit(f"{USAGE}\n{flag} needs a value")
        value = argv[index + 1]
        if name in APPEND_FLAGS.values():
            options[name].append(value)
        elif options[name]:
            raise SystemExit(f"{USAGE}\n{flag} given twice")
        else:
            options[name] = value
        index += 2
    if not options["tp_size"].isdigit() or int(options["tp_size"]) < 1:
        raise SystemExit(
            f"TP_SIZE must be a positive integer, got '{options['tp_size']}'"
        )
    if options["base_root"]:
        for flag in ("--slug", "--git-repo", "--token-map"):
            if not options[SINGLE_VALUE_FLAGS[flag]]:
                raise SystemExit(f"{USAGE}\n{flag} is needed to derive the namespace")
        if not target_model(options):
            raise SystemExit(f"{USAGE}\n--model target=PATH is needed to derive it")
    return options, argv[at + 1 :]


def target_model(options: dict[str, Any]) -> str:
    for value in options["models"]:
        label, _, path = value.partition("=")
        if label == "target":
            return path
    return ""


def required_devices(tp_size: int, preprocess: str) -> int:
    """Model ranks, plus a dedicated media device outside the model range."""
    if preprocess.startswith("cuda:"):
        index = preprocess.split(":", 1)[1]
        if index.isdigit() and int(index) >= tp_size:
            return int(index) + 1
    return tp_size


def check_visible_devices(options: dict[str, Any]) -> None:
    """Refuse a short GPU grant here, before the checkpoint is read.

    The same torch view the server gets, so a grant narrowed by
    CUDA_VISIBLE_DEVICES and one narrowed by the container runtime are both
    counted as what this launch can actually use.
    """
    import torch

    from sglang.srt.utils import resolve_mm_preprocess_device

    tp_size = int(options["tp_size"])
    preprocess = os.environ.get("SGLANG_MM_PREPROCESS_DEVICE", "").strip().lower()
    required = required_devices(tp_size, preprocess or "cpu")
    visible = torch.cuda.device_count()
    if visible < required:
        raise SystemExit(
            f"TP_SIZE={tp_size} needs at least {required} visible CUDA device(s),"
            f" but only {visible} is visible (CUDA_VISIBLE_DEVICES="
            f"'{os.environ.get('CUDA_VISIBLE_DEVICES', '')}',"
            f" SGLANG_MM_PREPROCESS_DEVICE={preprocess or 'cpu'}).\n"
            "TP_SIZE does not grant GPU access: name every device the launch needs"
            " in CUDA_VISIBLE_DEVICES (native) or in the device reservation of"
            " docker/pennyroyal/compose.yaml / run.sh --gpu, or lower TP_SIZE."
        )
    # The runtime owns the media-device rules (an index that is not a logical
    # device, a spelling torch rejects, a CUDA choice with no CUDA); say its
    # reason rather than raising through it.
    try:
        resolve_mm_preprocess_device()
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"frspec_launch: {exc}")


def saved_choice_precision() -> str:
    value = os.environ.get("SGLANG_SM120_ONLINE_MXFP8", "")
    return "rowwise_fp8" if value == "true" else "false"


def online_fp8_precision(model_path: str) -> str:
    """The EFFECTIVE precision, from the same eligibility logic the runtime
    applies, so a direct launch and a recipe launch cannot name two caches for
    one representation."""
    try:
        from sglang.kernels.ops.gemm.sm120_online_fp8 import launch_precision
    except ImportError:
        return saved_choice_precision()
    precision = launch_precision(model_path)
    return precision if precision in KNOWN_PRECISIONS else saved_choice_precision()


def nixl_namespace(options: dict[str, Any]) -> tuple[str, str]:
    """Derive and prepare the namespace, in-process, as the helper CLI did."""
    import torch

    precision = online_fp8_precision(target_model(options))
    fields = [
        *options["fields"],
        f"draft_token_map_sha256={namespace._sha256_file(Path(options['token_map']))}",
        f"online_mxfp8={precision}",
        f"torch_version={torch.__version__}",
    ]
    identity = namespace.canonical_identity(
        namespace.parse_fields(fields),
        namespace.parse_models(options["models"]),
        namespace.git_identity(options["git_repo"]),
    )
    name, digest = namespace.namespace_name(options["slug"], identity)
    root = Path(options["base_root"]).resolve() / name
    namespace.ensure_manifest(root, identity, digest)
    return str(root), precision


def main(argv: list[str]) -> int:
    options, server_args = parse_args(argv)
    check_visible_devices(options)
    if options["base_root"]:
        root, precision = nixl_namespace(options)
        # Set here, once: the worker ranks this launch spawns inherit the
        # already selected path instead of each deriving one.
        os.environ[NIXL_STORAGE_DIR_ENV] = root
        print(f"Online FP8 precision: {precision}")
        print(f"NIXL FILE namespace: {root}", flush=True)
    sys.argv = ["sglang", *server_args]
    from sglang.cli.main import main as cli_main

    cli_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
