"""CPU-only checks for the FR-Spec launcher (one interpreter per launch).

The recipe used to start two fresh interpreters before the server: one to read
the visible CUDA device count and the effective online-FP8 precision, one to
derive the NIXL FILE namespace. scripts/pennyroyal/frspec_launch.py does both in
the process that then calls the SGLang CLI, so these checks run it against
stand-in torch/sglang modules -- no GPU, no install, no model load -- and pin
what the change must not disturb: an insufficient GPU grant stops the launch
before the checkpoint is read, equal inputs still produce the namespace path and
manifest the helper CLI produced, the server arguments cross unchanged, and a
launch with the disk tier off hashes and derives nothing. The map digest is taken
from the map the release ships, so the digest below is the one every qualified
cache root already carries.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[1] / "configs" / "pennyroyal"
SCRIPT = HERE / "frspec_launch.py"
SPEC = importlib.util.spec_from_file_location("frspec_launch", SCRIPT)
LAUNCHER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(LAUNCHER)

# The map the release ships, and the digest the recipe compared it against
# before the launcher started hashing the file it is handed.
TOKEN_MAP = CONFIGS / "frspec" / "flash-next-64k.pt"
QUALIFIED_TOKEN_MAP_SHA256 = (
    "becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25"
)
# The version the removed probe printed for the qualified install.
FAKE_TORCH_VERSION = "2.9.0+cu128"

# The fields the recipe passed to the namespace helper, as one launch of the
# qualified TP1 profile sent them -- beside the three the launcher adds itself.
RECIPE_FIELDS = [
    "chat_template_sha256=" + "0" * 64,
    "image_processor_backend=pil",
    "mm_preprocess_device=cpu",
    "context_length=524288",
    "tp_size=1",
    "page_size=64",
    "compute_dtype=bfloat16",
    "target_kv_dtype=fp8_e4m3",
    "speculative_algorithm=NEXTN",
    "speculative_num_steps=7",
    "speculative_eagle_topk=1",
    "speculative_num_draft_tokens=8",
    "speculative_adaptive=true",
    "speculative_adaptive_policy_sha256=" + "1" * 64,
    "speculative_draft_quantization=unquant",
    "gdn_mtp_cache_mode=none",
    "gdn_fp16_accum_mma=on",
    "hicache_io_backend=kernel",
    "hicache_mem_layout=page_first",
    "mamba_ssm_dtype=bfloat16",
    "mamba_conv_dtype=bfloat16",
    "max_mamba_cache_size=24",
    "max_running_requests=4",
    "mamba_radix_cache_strategy=extra_buffer",
    "mamba_track_interval=64",
    "linear_attn_decode_backend=flashinfer",
    "linear_attn_prefill_backend=flashinfer",
    "ple_offload_embedding=true",
    "qsa_compressed_hicache=true",
    "chunked_prefill_size=4096",
    'target_model_overrides={"text_config":{}}',
    "cuda_arch=12.0",
]


class Recorder:
    """What one launcher call did: its exit reason, and what the CLI received."""

    def __init__(self, error, served, argv, environ, report=""):
        self.error = error
        self.served = served
        self.argv = argv
        self.environ = environ
        self.report = report
        self.namespace = environ.get("SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR")

    def identity_fields(self):
        manifest = json.loads(
            (Path(self.namespace) / "namespace-identity.json").read_text()
        )
        return manifest["identity"]["fields"]


def stand_in_modules(device_count: int, precision: str = "false"):
    """Stand-ins for every import the launcher makes, plus the CLI's argv."""
    seen = {"called": False, "argv": None, "model asked of the probe": None}
    torch = types.ModuleType("torch")
    torch.__version__ = FAKE_TORCH_VERSION
    torch.cuda = types.SimpleNamespace(
        device_count=lambda: device_count,
        is_available=lambda: device_count > 0,
    )
    utils = types.ModuleType("sglang.srt.utils")
    utils.resolve_mm_preprocess_device = lambda: None
    fp8 = types.ModuleType("sglang.kernels.ops.gemm.sm120_online_fp8")

    def launch_precision(model_path, **_kwargs):
        seen["model asked of the probe"] = model_path
        return precision

    fp8.launch_precision = launch_precision
    cli = types.ModuleType("sglang.cli.main")

    def main():
        seen["called"] = True
        seen["argv"] = list(sys.argv)

    cli.main = main
    sglang = types.ModuleType("sglang")
    sglang.srt = types.ModuleType("sglang.srt")
    sglang.srt.utils = utils
    modules = {
        "torch": torch,
        "sglang": sglang,
        "sglang.srt": sglang.srt,
        "sglang.srt.utils": utils,
        "sglang.cli": cli,
        "sglang.cli.main": cli,
        "sglang.kernels.ops.gemm.sm120_online_fp8": fp8,
    }
    for name in ("sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.gemm"):
        modules[name] = types.ModuleType(name)
    return modules, seen


# The environment every launcher call below is run in and restored to.
BASE_ENVIRONMENT = dict(os.environ)


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        for key, value in (("user.email", "test@example.com"), ("user.name", "Test")):
            subprocess.run(
                ["git", "-C", str(self.repo), "config", key, value], check=True
            )
        (self.repo / "tracked").write_text("one")
        subprocess.run(["git", "-C", str(self.repo), "add", "tracked"], check=True)
        subprocess.run(
            ["git", "-C", str(self.repo), "commit", "-qm", "base"], check=True
        )
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()
        (self.checkpoint / "config.json").write_text('{"marker": "target"}')
        header = json.dumps(
            {"tensor": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}
        ).encode()
        (self.checkpoint / "model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header + b"\0\0"
        )
        self.nixl = self.root / "nixl"
        self.nixl.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def namespace_flags(self):
        flags = [
            "--base-root",
            str(self.nixl),
            "--slug",
            "qwen3_8_flash_next_frspec_524k_nextn_0123456789",
            "--git-repo",
            str(self.repo),
            "--token-map",
            str(TOKEN_MAP),
            "--model",
            f"target={self.checkpoint}",
        ]
        for field in RECIPE_FIELDS:
            flags += ["--field", field]
        return flags

    def serve(self, *flags, devices=1, precision="false", **env):
        """Run one launcher call against stand-in imports.

        Nothing is installed and no device exists here, so torch, the two SGLang
        helpers and the CLI itself are the stand-ins; the environment is the
        launcher's own, handed back so a caller can read what it exported.
        """
        modules, seen = stand_in_modules(devices, precision)
        saved_modules = {name: sys.modules.get(name) for name in modules}
        saved_argv = list(sys.argv)
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "SGLANG_SM120_ONLINE_MXFP8": "",
                "SGLANG_MM_PREPROCESS_DEVICE": "cpu",
                **env,
            }
        )
        sys.modules.update(modules)
        error = None
        reported = io.StringIO()
        try:
            with contextlib.redirect_stdout(reported):
                LAUNCHER.main(
                    [*flags, "--", "serve", "--model-path", str(self.checkpoint)]
                )
        except SystemExit as exit_call:
            error = str(exit_call.code)
        finally:
            launched_environment = dict(os.environ)
            os.environ.clear()
            os.environ.update(BASE_ENVIRONMENT)
            sys.argv[:] = saved_argv
            for name, module in saved_modules.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        return Recorder(
            error,
            seen["called"],
            seen["argv"],
            launched_environment,
            reported.getvalue(),
        )

    # ------------------------------------------------------------- GPU grant

    def test_a_short_gpu_grant_stops_the_launch_before_the_model(self):
        result = self.serve("--tp-size", "2", devices=1)
        self.assertIsNotNone(result.error)
        self.assertIn("TP_SIZE=2 needs at least 2 visible CUDA device(s)", result.error)
        self.assertIn("only 1 is visible", result.error)
        self.assertIn("does not grant GPU access", result.error)
        self.assertFalse(result.served, "an unusable grant must not reach the server")

    def test_a_dedicated_media_device_outside_the_model_ranks_counts(self):
        media = {"SGLANG_MM_PREPROCESS_DEVICE": "cuda:1"}
        self.assertIn(
            "TP_SIZE=1 needs at least 2 visible CUDA device(s)",
            self.serve("--tp-size", "1", devices=1, **media).error,
        )
        self.assertTrue(self.serve("--tp-size", "1", devices=2, **media).served)
        # A media device that is already a model rank asks for nothing extra.
        self.assertTrue(self.serve("--tp-size", "2", devices=2, **media).served)

    def test_no_gpu_at_all_is_refused_with_the_grant_named(self):
        result = self.serve("--tp-size", "1", devices=0)
        self.assertIn("only 0 is visible", result.error)
        self.assertIn("CUDA_VISIBLE_DEVICES", result.error)
        self.assertFalse(result.served)

    # ------------------------------------------------------------- namespace

    def test_equal_inputs_still_produce_the_helpers_namespace(self):
        # What the recipe's separate helper call derived for this same launch:
        # the shipped map's digest, the saved precision choice and the Torch
        # version its probe read, beside the same fields and the same repo.
        helper_fields = RECIPE_FIELDS + [
            "draft_token_map_sha256=" + QUALIFIED_TOKEN_MAP_SHA256,
            "online_mxfp8=false",
            f"torch_version={FAKE_TORCH_VERSION}",
        ]
        arguments = [
            sys.executable,
            str(HERE / "derive_namespace.py"),
            "--base-root",
            str(self.nixl / "by the helper"),
            "--slug",
            "qwen3_8_flash_next_frspec_524k_nextn_0123456789",
            "--git-repo",
            str(self.repo),
            "--model",
            f"target={self.checkpoint}",
        ]
        for field in helper_fields:
            arguments += ["--field", field]
        expected = Path(subprocess.check_output(arguments, text=True).strip())
        self.assertTrue((expected / "namespace-identity.json").is_file())

        result = self.serve(*self.namespace_flags(), "--tp-size", "1")
        self.assertIsNone(result.error)
        self.assertTrue(result.served)
        self.assertTrue(result.namespace.startswith(str(self.nixl)))
        self.assertEqual(expected.name, Path(result.namespace).name)
        self.assertEqual(
            json.loads((expected / "namespace-identity.json").read_text()),
            json.loads(
                (Path(result.namespace) / "namespace-identity.json").read_text()
            ),
        )

    def test_the_bundled_map_is_hashed_as_it_stands(self):
        self.assertEqual(
            hashlib.sha256(TOKEN_MAP.read_bytes()).hexdigest(),
            QUALIFIED_TOKEN_MAP_SHA256,
        )
        result = self.serve(*self.namespace_flags(), "--tp-size", "1")
        self.assertIsNone(result.error)
        fields = result.identity_fields()
        self.assertEqual(fields["draft_token_map_sha256"], QUALIFIED_TOKEN_MAP_SHA256)
        self.assertEqual(fields["cuda_arch"], "12.0")
        # The precision probe is asked about the checkpoint the launch serves.
        self.assertEqual(fields["torch_version"], FAKE_TORCH_VERSION)

    def test_the_namespace_names_the_effective_precision(self):
        # Automatic and explicit-on share the rowwise_fp8 identity; a probe that
        # cannot answer falls back to the saved explicit choice, as the recipe's
        # probe did.
        for choice, reported, expected in (
            ("", "rowwise_fp8", "rowwise_fp8"),
            ("", "false", "false"),
            ("true", "unexpected", "rowwise_fp8"),
            ("false", "unexpected", "false"),
        ):
            with self.subTest(choice=choice, reported=reported):
                result = self.serve(
                    *self.namespace_flags(),
                    "--tp-size",
                    "1",
                    precision=reported,
                    SGLANG_SM120_ONLINE_MXFP8=choice,
                )
                self.assertEqual(result.identity_fields()["online_mxfp8"], expected)

    def test_disk_tier_off_neither_hashes_nor_derives(self):
        shutil.rmtree(self.nixl)
        result = self.serve("--tp-size", "1")
        self.assertIsNone(result.error)
        self.assertTrue(result.served)
        self.assertIsNone(result.namespace)
        self.assertFalse(self.nixl.exists(), "a tier off creates no NIXL directory")

    # ------------------------------------------------------------- server args

    def test_the_server_arguments_cross_the_launcher_unchanged(self):
        result = self.serve(*self.namespace_flags(), "--tp-size", "1")
        self.assertIsNone(result.error)
        self.assertEqual(
            result.argv, ["sglang", "serve", "--model-path", str(self.checkpoint)]
        )
        # What the recipe used to print from bash before it derived anything,
        # reported by the one process that then serves.
        self.assertIn("Online FP8 precision: false", result.report)
        self.assertIn("NIXL FILE namespace: " + result.namespace, result.report)

    def test_the_arguments_are_checked_before_anything_is_served(self):
        cases = [
            (["--tp-size", "1"], "the server arguments go after '--'"),
            (["--tp-size", "0", "--", "serve"], "TP_SIZE must be a positive integer"),
            (["--", "serve"], "TP_SIZE must be a positive integer"),
            (["--bogus", "x", "--", "serve"], "unknown option"),
            (["--tp-size", "1", "--tp-size", "2", "--", "serve"], "given twice"),
            (["--tp-size", "--", "serve"], "needs a value"),
        ]
        for missing in ("--slug", "--git-repo", "--token-map"):
            flags = self.namespace_flags()
            at = flags.index(missing)
            cases.append(
                (
                    ["--tp-size", "1", *flags[:at], *flags[at + 2 :], "--", "serve"],
                    f"{missing} is needed",
                )
            )
        for arguments, reason in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(SystemExit) as refused:
                    LAUNCHER.parse_args(arguments)
                self.assertIn(reason, str(refused.exception))

    # ----------------------------------------------------------------- recipe

    def test_the_recipe_hands_the_launcher_its_device_count_and_launch_line(self):
        recipe = (CONFIGS / "serve-flash-next-frspec.sh").read_text()
        self.assertIn(
            'exec "$PYTHON" "$FRSPEC_LAUNCHER" "${LAUNCHER_ARGS[@]}" '
            '-- "${launch_args[@]}"',
            recipe,
        )
        self.assertIn('LAUNCHER_ARGS=(--tp-size "$TP_SIZE")', recipe)
        self.assertIn('--token-map "$TOKEN_MAP"', recipe)
        self.assertIn('--field "speculative_adaptive=true"', recipe)
        # No second interpreter, and no digest the recipe has to keep in step.
        for gone in (
            "PENNY_IDENTITY_PROBE",
            "derive_namespace.py",
            "pennyroyal_check_tp_devices",
            QUALIFIED_TOKEN_MAP_SHA256,
            "sha256sum",
            "$SGLANG_EXE",
        ):
            self.assertNotIn(gone, recipe)
        # The map and the tokenizer are still there for the launch to see, and
        # the default device list still covers a dedicated media device.
        self.assertIn('[[ -f "$TOKEN_MAP" ]]', recipe)
        self.assertIn('[[ -f "$TARGET_MODEL/tokenizer.json" ]]', recipe)
        self.assertIn("pennyroyal_required_devices", recipe)


if __name__ == "__main__":
    unittest.main()
